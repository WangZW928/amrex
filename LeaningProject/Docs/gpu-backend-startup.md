# AMReX GPU Backend Startup Flow

> 📐 [查看架构图](gpu-backend-startup-architecture.html)

This note traces the GPU-side startup path beginning at `amrex::Initialize()` and following the implementation in `Src/Base/AMReX_Gpu*.H` and `Src/Base/AMReX_Gpu*.cpp`, with the adjacent arena and MPI initialization that determines GPU memory behavior.

## High-level Pipeline

```text
amrex::Initialize(...)
  |
  |-- ParmParse is initialized earlier, so runtime inputs are available
  |
  |-- Machine::Initialize()
  |
  |-- #ifdef AMREX_USE_GPU
  |     Gpu::Device::Initialize(minimal, a_device_id)
  |       |
  |       |-- read stream/device runtime parameters
  |       |-- count backend-visible devices
  |       |-- choose device id
  |       |-- set CUDA/HIP device, or create SYCL device/context later
  |       |-- initialize_gpu()
  |       |       |
  |       |       |-- query device properties
  |       |       |-- create AMReX stream/queue pool
  |       |       |-- read launch-configuration overrides
  |       |       |-- compute max blocks per launch
  |       |
  |       |-- count unique devices across MPI ranks when possible
  |       |-- start backend profiler hooks
  |
  |-- ParallelDescriptor::Initialize()
  |     |
  |     |-- detect GPU-aware MPI
  |     |-- allow amrex.use_gpu_aware_mpi runtime override
  |
  |-- Arena::Initialize(minimal)
        |
        |-- create The_Arena()
        |-- create/alias The_Device_Arena()
        |-- create/alias The_Managed_Arena()
        |-- create The_Pinned_Arena()
        |-- choose The_Comms_Arena() from GPU-aware MPI result
```

The ordering matters: `Gpu::Device::Initialize()` runs before `ParallelDescriptor::Initialize()` and `Arena::Initialize()` ([Src/Base/AMReX.cpp:553](../../Src/Base/AMReX.cpp#L553), [Src/Base/AMReX.cpp:558](../../Src/Base/AMReX.cpp#L558), [Src/Base/AMReX.cpp:686](../../Src/Base/AMReX.cpp#L686), [Src/Base/AMReX.cpp:689](../../Src/Base/AMReX.cpp#L689)). GPU device properties are therefore ready before arenas size themselves, while GPU-aware MPI is detected before the communication arena is selected.

## Entry Points

`amrex::Initialize()` accepts an optional trailing `int a_device_id = -1` ([Src/Base/AMReX.H:79](../../Src/Base/AMReX.H#L79), [Src/Base/AMReX.H:86](../../Src/Base/AMReX.H#L86), [Src/Base/AMReX.H:94](../../Src/Base/AMReX.H#L94)). In GPU builds, that value is passed directly to `Gpu::Device::Initialize(initialization_by_init_minimal, a_device_id)` ([Src/Base/AMReX.cpp:555](../../Src/Base/AMReX.cpp#L555), [Src/Base/AMReX.cpp:558](../../Src/Base/AMReX.cpp#L558)).

`Init_minimal()` sets `initialization_by_init_minimal = true` and then calls the normal `Initialize()` path ([Src/Base/AMReX.cpp:1091](../../Src/Base/AMReX.cpp#L1091), [Src/Base/AMReX.cpp:1097](../../Src/Base/AMReX.cpp#L1097)). Minimal mode affects device choice and arena preallocation, but still enters the same GPU initialization function.

## `Gpu::Device::Initialize()` Deep Dive

The main implementation starts at [Src/Base/AMReX_GpuDevice.cpp:225](../../Src/Base/AMReX_GpuDevice.cpp#L225). All backend-specific work is guarded by `#ifdef AMREX_USE_GPU` ([Src/Base/AMReX_GpuDevice.cpp:228](../../Src/Base/AMReX_GpuDevice.cpp#L228)).

### Compile-time Backend Detection

AMReX does not runtime-probe CUDA vs HIP vs SYCL. The backend is selected at compile time by preprocessor defines:

- CUDA branch: `AMREX_USE_CUDA`
- HIP branch: `AMREX_USE_HIP`
- SYCL branch: `AMREX_USE_SYCL`

The common dispatch macros are defined in [Src/Base/AMReX_GpuControl.H:18](../../Src/Base/AMReX_GpuControl.H#L18) and [Src/Base/AMReX_GpuControl.H:26](../../Src/Base/AMReX_GpuControl.H#L26). Stream type aliases are also backend-specific: `hipStream_t` or `cudaStream_t` in [Src/Base/AMReX_GpuControl.H:80](../../Src/Base/AMReX_GpuControl.H#L80), and a SYCL wrapper around `sycl::queue*` in [Src/Base/AMReX_GpuTypes.H:29](../../Src/Base/AMReX_GpuTypes.H#L29).

At startup, AMReX prints the selected backend label through `AMREX_HIP_OR_CUDA_OR_SYCL` ([Src/Base/AMReX_GpuDevice.cpp:249](../../Src/Base/AMReX_GpuDevice.cpp#L249)).

### Runtime Parameters Read by Device Initialization

`Device::Initialize()` reads:

- `amrex.max_gpu_streams`, clamped to `[1, AMREX_GPU_MAX_STREAMS]` where `AMREX_GPU_MAX_STREAMS` is 8 ([Src/Base/AMReX_GpuDevice.cpp:90](../../Src/Base/AMReX_GpuDevice.cpp#L90), [Src/Base/AMReX_GpuDevice.cpp:239](../../Src/Base/AMReX_GpuDevice.cpp#L239), [Src/Base/AMReX_GpuDevice.cpp:241](../../Src/Base/AMReX_GpuDevice.cpp#L241), [Src/Base/AMReX_GpuDevice.H:21](../../Src/Base/AMReX_GpuDevice.H#L21)).
- `device.verbose` / `device.v` ([Src/Base/AMReX_GpuDevice.cpp:244](../../Src/Base/AMReX_GpuDevice.cpp#L244)).
- Later inside `initialize_gpu()`: `device.numThreads.{x,y,z}`, `device.numBlocks.{x,y,z}`, `device.graph_init`, and `device.graph_init_nodes` ([Src/Base/AMReX_GpuDevice.cpp:643](../../Src/Base/AMReX_GpuDevice.cpp#L643), [Src/Base/AMReX_GpuDevice.cpp:649](../../Src/Base/AMReX_GpuDevice.cpp#L649), [Src/Base/AMReX_GpuDevice.cpp:661](../../Src/Base/AMReX_GpuDevice.cpp#L661), [Src/Base/AMReX_GpuDevice.cpp:669](../../Src/Base/AMReX_GpuDevice.cpp#L669)).

Device selection itself is controlled by the optional `a_device_id` argument and MPI/rank heuristics in AMReX. `Device::Initialize()` does not parse a dedicated AMReX environment variable such as `AMREX_DEVICE_ID`. Backend/runtime visibility variables such as `CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES`, or SYCL/oneAPI device selectors can still control what the vendor runtime exposes before AMReX calls `cudaGetDeviceCount`, `hipGetDeviceCount`, or `sycl::platform(sycl::gpu_selector_v)`.

### Device Count

Backend-visible GPU count is obtained as follows:

- SYCL: construct `sycl::platform(sycl::gpu_selector_v)`, call `platform.get_devices()`, and use the vector size ([Src/Base/AMReX_GpuDevice.cpp:258](../../Src/Base/AMReX_GpuDevice.cpp#L258), [Src/Base/AMReX_GpuDevice.cpp:260](../../Src/Base/AMReX_GpuDevice.cpp#L260), [Src/Base/AMReX_GpuDevice.cpp:261](../../Src/Base/AMReX_GpuDevice.cpp#L261)).
- HIP: `hipGetDeviceCount(&gpu_device_count)` ([Src/Base/AMReX_GpuDevice.cpp:267](../../Src/Base/AMReX_GpuDevice.cpp#L267), [Src/Base/AMReX_GpuDevice.cpp:268](../../Src/Base/AMReX_GpuDevice.cpp#L268)).
- CUDA: `cudaGetDeviceCount(&gpu_device_count)` ([Src/Base/AMReX_GpuDevice.cpp:267](../../Src/Base/AMReX_GpuDevice.cpp#L267), [Src/Base/AMReX_GpuDevice.cpp:269](../../Src/Base/AMReX_GpuDevice.cpp#L269)).

If no GPU is visible, AMReX aborts with `"No GPU device found"` ([Src/Base/AMReX_GpuDevice.cpp:263](../../Src/Base/AMReX_GpuDevice.cpp#L263), [Src/Base/AMReX_GpuDevice.cpp:270](../../Src/Base/AMReX_GpuDevice.cpp#L270)).

### Device Selection

The device id selection logic is:

```text
if minimal:
    CUDA/HIP: use current runtime device from cudaGetDevice/hipGetDevice
    SYCL: device_id remains 0
else if a_device_id >= 0:
    use a_device_id
else if one MPI rank or one visible GPU:
    use 0
else if local ranks per node == visible GPU count:
    use MyRankInNode()
else if local ranks per processor == visible GPU count:
    use MyRankInProcessor()
else:
    use MyProc() % gpu_device_count
```

Source: [Src/Base/AMReX_GpuDevice.cpp:282](../../Src/Base/AMReX_GpuDevice.cpp#L282) through [Src/Base/AMReX_GpuDevice.cpp:301](../../Src/Base/AMReX_GpuDevice.cpp#L301).

AMReX then applies machine-specific remapping if multiple GPUs are visible and no explicit `a_device_id` was supplied:

- NERSC Perlmutter reverses the order: `device_id = gpu_device_count - device_id - 1` ([Src/Base/AMReX_GpuDevice.cpp:304](../../Src/Base/AMReX_GpuDevice.cpp#L304), [Src/Base/AMReX_GpuDevice.cpp:305](../../Src/Base/AMReX_GpuDevice.cpp#L305), [Src/Base/AMReX_GpuDevice.cpp:307](../../Src/Base/AMReX_GpuDevice.cpp#L307)).
- OLCF Frontier remaps 8 GPUs with `{4,5,2,3,6,7,0,1}` ([Src/Base/AMReX_GpuDevice.cpp:311](../../Src/Base/AMReX_GpuDevice.cpp#L311), [Src/Base/AMReX_GpuDevice.cpp:314](../../Src/Base/AMReX_GpuDevice.cpp#L314), [Src/Base/AMReX_GpuDevice.cpp:315](../../Src/Base/AMReX_GpuDevice.cpp#L315)).
- Other multi-visible-GPU cases emit a warning on the I/O rank ([Src/Base/AMReX_GpuDevice.cpp:321](../../Src/Base/AMReX_GpuDevice.cpp#L321), [Src/Base/AMReX_GpuDevice.cpp:322](../../Src/Base/AMReX_GpuDevice.cpp#L322)).

CUDA/HIP set the active device with `cudaSetDevice(device_id)` or `hipSetDevice(device_id)` unless in minimal mode ([Src/Base/AMReX_GpuDevice.cpp:328](../../Src/Base/AMReX_GpuDevice.cpp#L328), [Src/Base/AMReX_GpuDevice.cpp:330](../../Src/Base/AMReX_GpuDevice.cpp#L330), [Src/Base/AMReX_GpuDevice.cpp:331](../../Src/Base/AMReX_GpuDevice.cpp#L331)). SYCL does not call a global `setDevice`; it creates a `sycl::device` and `sycl::context` for the selected index in `initialize_gpu()` ([Src/Base/AMReX_GpuDevice.cpp:551](../../Src/Base/AMReX_GpuDevice.cpp#L551), [Src/Base/AMReX_GpuDevice.cpp:555](../../Src/Base/AMReX_GpuDevice.cpp#L555), [Src/Base/AMReX_GpuDevice.cpp:556](../../Src/Base/AMReX_GpuDevice.cpp#L556)).

### Device Properties

CUDA and HIP use native runtime property structs:

- HIP: `hipGetDeviceProperties(&device_prop, device_id)` ([Src/Base/AMReX_GpuDevice.cpp:504](../../Src/Base/AMReX_GpuDevice.cpp#L504), [Src/Base/AMReX_GpuDevice.cpp:506](../../Src/Base/AMReX_GpuDevice.cpp#L506)).
- CUDA: `cudaGetDeviceProperties(&device_prop, device_id)` ([Src/Base/AMReX_GpuDevice.cpp:522](../../Src/Base/AMReX_GpuDevice.cpp#L522), [Src/Base/AMReX_GpuDevice.cpp:523](../../Src/Base/AMReX_GpuDevice.cpp#L523)).

AMReX exposes common properties through `Gpu::Device`: total global memory, shared memory per block, multiprocessor count, max threads per multiprocessor, max threads per block/dimension, max grid size, and device name ([Src/Base/AMReX_GpuDevice.H:192](../../Src/Base/AMReX_GpuDevice.H#L192) through [Src/Base/AMReX_GpuDevice.H:199](../../Src/Base/AMReX_GpuDevice.H#L199)). CUDA also exposes compute capability major/minor ([Src/Base/AMReX_GpuDevice.H:202](../../Src/Base/AMReX_GpuDevice.H#L202)).

CUDA asserts compute capability >= 3.5 ([Src/Base/AMReX_GpuDevice.cpp:525](../../Src/Base/AMReX_GpuDevice.cpp#L525)). CUDA also sets shared-memory bank size according to `Real` precision for CUDA < 12.4 and non-minimal initialization ([Src/Base/AMReX_GpuDevice.cpp:532](../../Src/Base/AMReX_GpuDevice.cpp#L532) through [Src/Base/AMReX_GpuDevice.cpp:539](../../Src/Base/AMReX_GpuDevice.cpp#L539)).

HIP and CUDA both assert AMReX's compile-time warp size matches the device property (`device_prop.warpSize`) ([Src/Base/AMReX_GpuDevice.cpp:508](../../Src/Base/AMReX_GpuDevice.cpp#L508), [Src/Base/AMReX_GpuDevice.cpp:549](../../Src/Base/AMReX_GpuDevice.cpp#L549)).

SYCL fills AMReX's synthetic `gpuDeviceProp_t` from SYCL info queries:

- name and vendor
- global memory size
- local/shared memory size
- compute units
- max work-group size
- max work-item sizes
- max allocation size
- USM host/shared support as managed-memory flags
- max parameter size

Source: [Src/Base/AMReX_GpuDevice.cpp:563](../../Src/Base/AMReX_GpuDevice.cpp#L563) through [Src/Base/AMReX_GpuDevice.cpp:584](../../Src/Base/AMReX_GpuDevice.cpp#L584). With `device.verbose`, SYCL prints those properties and optional Intel extension properties ([Src/Base/AMReX_GpuDevice.cpp:585](../../Src/Base/AMReX_GpuDevice.cpp#L585) through [Src/Base/AMReX_GpuDevice.cpp:634](../../Src/Base/AMReX_GpuDevice.cpp#L634)). It also verifies the configured `warp_size` appears in the device subgroup sizes ([Src/Base/AMReX_GpuDevice.cpp:636](../../Src/Base/AMReX_GpuDevice.cpp#L636)).

`Gpu::Device::freeMemAvailable()` uses `hipMemGetInfo`, `cudaMemGetInfo`, or total global memory for generic SYCL, with Intel's `ext_intel_free_memory` when available ([Src/Base/AMReX_GpuDevice.cpp:1343](../../Src/Base/AMReX_GpuDevice.cpp#L1343) through [Src/Base/AMReX_GpuDevice.cpp:1359](../../Src/Base/AMReX_GpuDevice.cpp#L1359)).

### Multi-rank Device Sharing

After `initialize_gpu()`, AMReX records how many unique devices are used and how many ranks share the current rank's device ([Src/Base/AMReX_GpuDevice.cpp:341](../../Src/Base/AMReX_GpuDevice.cpp#L341)). For CUDA/HIP with UUID support, it gathers UUIDs across MPI ranks and counts unique UUID strings ([Src/Base/AMReX_GpuDevice.cpp:351](../../Src/Base/AMReX_GpuDevice.cpp#L351) through [Src/Base/AMReX_GpuDevice.cpp:377](../../Src/Base/AMReX_GpuDevice.cpp#L377)). SYCL uses Intel device UUIDs when the aspect is available ([Src/Base/AMReX_GpuDevice.cpp:379](../../Src/Base/AMReX_GpuDevice.cpp#L379) through [Src/Base/AMReX_GpuDevice.cpp:405](../../Src/Base/AMReX_GpuDevice.cpp#L405)). These values feed arena sizing through `Gpu::Device::numDevicePartners()` ([Src/Base/AMReX_Arena.cpp:412](../../Src/Base/AMReX_Arena.cpp#L412)).

## Streams and Queues

### Creation

`Device::initialize_gpu()` sizes `gpu_stream_pool` to `max_gpu_streams` ([Src/Base/AMReX_GpuDevice.cpp:499](../../Src/Base/AMReX_GpuDevice.cpp#L499)). Each entry is a `StreamManager`, which owns the backend stream/queue and a deferred-free wait list ([Src/Base/AMReX_GpuDevice.H:63](../../Src/Base/AMReX_GpuDevice.H#L63) through [Src/Base/AMReX_GpuDevice.H:73](../../Src/Base/AMReX_GpuDevice.H#L73)).

Backend creation:

- HIP: `hipStreamCreate` for every pool entry ([Src/Base/AMReX_GpuDevice.cpp:514](../../Src/Base/AMReX_GpuDevice.cpp#L514), [Src/Base/AMReX_GpuDevice.cpp:515](../../Src/Base/AMReX_GpuDevice.cpp#L515)).
- CUDA: `cudaStreamCreate` for every pool entry ([Src/Base/AMReX_GpuDevice.cpp:542](../../Src/Base/AMReX_GpuDevice.cpp#L542), [Src/Base/AMReX_GpuDevice.cpp:543](../../Src/Base/AMReX_GpuDevice.cpp#L543)).
- SYCL: new in-order `sycl::queue` objects on AMReX's selected context/device ([Src/Base/AMReX_GpuDevice.cpp:557](../../Src/Base/AMReX_GpuDevice.cpp#L557) through [Src/Base/AMReX_GpuDevice.cpp:559](../../Src/Base/AMReX_GpuDevice.cpp#L559)).

On finalize, AMReX synchronizes all streams, stops profiler hooks, and destroys/deletes streams or queues ([Src/Base/AMReX_GpuDevice.cpp:461](../../Src/Base/AMReX_GpuDevice.cpp#L461) through [Src/Base/AMReX_GpuDevice.cpp:480](../../Src/Base/AMReX_GpuDevice.cpp#L480)).

### Per-thread Current Stream

`gpu_stream_index` is resized to the maximum OpenMP thread count and initialized to stream index 0 ([Src/Base/AMReX_GpuDevice.cpp:641](../../Src/Base/AMReX_GpuDevice.cpp#L641)). Each CPU thread has its own current stream index.

`Gpu::Device::gpuStream()` returns:

- the top external stream if an external stream region is active;
- otherwise `gpu_stream_pool[gpu_stream_index[OpenMP::get_thread_num()]].getStream()`.

Source: [Src/Base/AMReX_GpuDevice.H:85](../../Src/Base/AMReX_GpuDevice.H#L85) through [Src/Base/AMReX_GpuDevice.H:93](../../Src/Base/AMReX_GpuDevice.H#L93). The free function `Gpu::gpuStream()` forwards to `Device::gpuStream()` ([Src/Base/AMReX_GpuDevice.H:289](../../Src/Base/AMReX_GpuDevice.H#L289) through [Src/Base/AMReX_GpuDevice.H:293](../../Src/Base/AMReX_GpuDevice.H#L293)).

`setStreamIndex(idx)` stores `idx % max_gpu_streams` for the current OpenMP thread ([Src/Base/AMReX_GpuDevice.cpp:727](../../Src/Base/AMReX_GpuDevice.cpp#L727) through [Src/Base/AMReX_GpuDevice.cpp:732](../../Src/Base/AMReX_GpuDevice.cpp#L732)). `resetStream()` returns the old stream and resets the current thread to stream 0 ([Src/Base/AMReX_GpuDevice.cpp:739](../../Src/Base/AMReX_GpuDevice.cpp#L739) through [Src/Base/AMReX_GpuDevice.cpp:745](../../Src/Base/AMReX_GpuDevice.cpp#L745)). `setStream(s)` validates that `s` is AMReX-managed or currently active as an external stream ([Src/Base/AMReX_GpuDevice.cpp:748](../../Src/Base/AMReX_GpuDevice.cpp#L748) through [Src/Base/AMReX_GpuDevice.cpp:765](../../Src/Base/AMReX_GpuDevice.cpp#L765)).

`Gpu::Device::numGpuStreams()` returns 1 inside a single-stream region or external-stream region; otherwise it returns `max_gpu_streams` ([Src/Base/AMReX_GpuDevice.H:105](../../Src/Base/AMReX_GpuDevice.H#L105) through [Src/Base/AMReX_GpuDevice.H:110](../../Src/Base/AMReX_GpuDevice.H#L110)). The flags are in `AMReX_GpuControl.H` ([Src/Base/AMReX_GpuControl.H:148](../../Src/Base/AMReX_GpuControl.H#L148) through [Src/Base/AMReX_GpuControl.H:176](../../Src/Base/AMReX_GpuControl.H#L176)).

### External Streams

`setExternalStream()` is only allowed outside OpenMP parallel regions and validates backend-specific ownership:

- CUDA 12.8+: `cudaStreamGetDevice` must match AMReX's device id.
- HIP 5.6+: `hipStreamGetDevice` must match AMReX's device id.
- SYCL: queue must be non-null, use AMReX's context and device, and be in-order.

Source: [Src/Base/AMReX_GpuDevice.cpp:768](../../Src/Base/AMReX_GpuDevice.cpp#L768) through [Src/Base/AMReX_GpuDevice.cpp:809](../../Src/Base/AMReX_GpuDevice.cpp#L809). Reset optionally synchronizes the external stream and restores the saved stream index ([Src/Base/AMReX_GpuDevice.cpp:812](../../Src/Base/AMReX_GpuDevice.cpp#L812) through [Src/Base/AMReX_GpuDevice.cpp:833](../../Src/Base/AMReX_GpuDevice.cpp#L833)).

### Synchronization and Deferred Frees

`StreamManager::sync()` synchronizes the backend stream/queue, then frees memory queued on that stream's deferred-free wait list ([Src/Base/AMReX_GpuDevice.cpp:158](../../Src/Base/AMReX_GpuDevice.cpp#L158) through [Src/Base/AMReX_GpuDevice.cpp:192](../../Src/Base/AMReX_GpuDevice.cpp#L192)). CUDA/HIP use stream synchronize calls; SYCL uses `wait_and_throw`.

`Gpu::Device::streamSynchronize()` synchronizes the current AMReX stream or active external stream ([Src/Base/AMReX_GpuDevice.cpp:854](../../Src/Base/AMReX_GpuDevice.cpp#L854) through [Src/Base/AMReX_GpuDevice.cpp:864](../../Src/Base/AMReX_GpuDevice.cpp#L864)). `streamSynchronizeAll()` synchronizes all external and pool streams ([Src/Base/AMReX_GpuDevice.cpp:919](../../Src/Base/AMReX_GpuDevice.cpp#L919) through [Src/Base/AMReX_GpuDevice.cpp:930](../../Src/Base/AMReX_GpuDevice.cpp#L930)).

## GPU Memory Subsystem

### Arena Initialization Order

`Arena::Initialize()` starts at [Src/Base/AMReX_Arena.cpp:393](../../Src/Base/AMReX_Arena.cpp#L393). For non-minimal GPU startup, the default `The_Arena()` initial reservation is set to 75% of total GPU memory divided by the number of MPI ranks sharing the same physical device ([Src/Base/AMReX_Arena.cpp:408](../../Src/Base/AMReX_Arena.cpp#L408) through [Src/Base/AMReX_Arena.cpp:416](../../Src/Base/AMReX_Arena.cpp#L416)). SYCL additionally caps this by `Gpu::Device::maxMemAllocSize()` ([Src/Base/AMReX_Arena.cpp:413](../../Src/Base/AMReX_Arena.cpp#L413)).

The only direct environment variable read by this path is `AMREX_THE_ARENA_INIT_SIZE`, which overrides `the_arena_init_size` after expression parsing ([Src/Base/AMReX_Arena.cpp:423](../../Src/Base/AMReX_Arena.cpp#L423) through [Src/Base/AMReX_Arena.cpp:428](../../Src/Base/AMReX_Arena.cpp#L428)).

Runtime parameters then configure initial sizes, release thresholds, defragmentation flags, `amrex.the_arena_is_managed`, and `amrex.abort_on_out_of_gpu_memory` ([Src/Base/AMReX_Arena.cpp:430](../../Src/Base/AMReX_Arena.cpp#L430) through [Src/Base/AMReX_Arena.cpp:447](../../Src/Base/AMReX_Arena.cpp#L447)).

### Arena Decision Tree

```text
The_Arena()
  |
  |-- if BL_COALESCE_FABS or AMREX_USE_GPU:
  |     new CArena(...)
  |       |
  |       |-- if amrex.the_arena_is_managed = true:
  |       |     ArenaInfo::SetPreferred()
  |       |     => managed memory, preferred to current device
  |       |
  |       |-- else:
  |             ArenaInfo::SetDeviceMemory()
  |             => explicit device memory in GPU builds
  |
  |-- else:
        The_BArena() CPU malloc/free arena

The_Device_Arena()
  |
  |-- if The_Arena()->isDevice(): alias The_Arena()
  |-- else: new CArena(SetDeviceMemory())

The_Managed_Arena()
  |
  |-- if The_Arena()->isManaged(): alias The_Arena()
  |-- else: new CArena(default ArenaInfo, managed memory)

The_Pinned_Arena()
  |
  |-- always new CArena(SetHostAlloc())

The_Comms_Arena()
  |
  |-- if AMREX_USE_GPU and ParallelDescriptor::UseGpuAwareMpi():
  |     use/allocate device memory
  |
  |-- else if AMREX_USE_GPU:
  |     alias The_Pinned_Arena()
  |
  |-- else:
        The_BArena()
```

Source locations:

- `The_Arena()` creation and optional preallocation: [Src/Base/AMReX_Arena.cpp:449](../../Src/Base/AMReX_Arena.cpp#L449) through [Src/Base/AMReX_Arena.cpp:479](../../Src/Base/AMReX_Arena.cpp#L479).
- `The_Device_Arena()` alias/new logic: [Src/Base/AMReX_Arena.cpp:485](../../Src/Base/AMReX_Arena.cpp#L485) through [Src/Base/AMReX_Arena.cpp:498](../../Src/Base/AMReX_Arena.cpp#L498).
- `The_Managed_Arena()` alias/new logic: [Src/Base/AMReX_Arena.cpp:500](../../Src/Base/AMReX_Arena.cpp#L500) through [Src/Base/AMReX_Arena.cpp:512](../../Src/Base/AMReX_Arena.cpp#L512).
- `The_Pinned_Arena()` creation: [Src/Base/AMReX_Arena.cpp:514](../../Src/Base/AMReX_Arena.cpp#L514) through [Src/Base/AMReX_Arena.cpp:523](../../Src/Base/AMReX_Arena.cpp#L523).
- `The_Comms_Arena()` selection: [Src/Base/AMReX_Arena.cpp:525](../../Src/Base/AMReX_Arena.cpp#L525) through [Src/Base/AMReX_Arena.cpp:544](../../Src/Base/AMReX_Arena.cpp#L544).
- Accessors return the initialized arena or `The_Null_Arena()` after teardown ([Src/Base/AMReX_Arena.cpp:804](../../Src/Base/AMReX_Arena.cpp#L804) through [Src/Base/AMReX_Arena.cpp:851](../../Src/Base/AMReX_Arena.cpp#L851)).

### Allocation Meaning by Arena Type

`ArenaInfo` defaults to managed GPU memory in GPU builds unless changed by `SetDeviceMemory()`, `SetHostAlloc()`, or `SetCpuMemory()` ([Src/Base/AMReX_Arena.H:78](../../Src/Base/AMReX_Arena.H#L78) through [Src/Base/AMReX_Arena.H:118](../../Src/Base/AMReX_Arena.H#L118)).

`Arena::allocate_system()` maps arena flags to backend allocation APIs:

```text
use_cpu_memory:
    std::malloc

device_use_hostalloc:
    HIP:  hipHostMalloc(..., hipHostMallocMapped | hipHostMallocNonCoherent)
    CUDA: cudaHostAlloc(..., cudaHostAllocMapped)
    SYCL: sycl::malloc_host(context)

device_use_managed_memory:
    HIP:  hipMallocManaged
    CUDA: cudaMallocManaged
    SYCL: sycl::malloc_shared(device, context)

explicit device memory:
    HIP:  hipMalloc
    CUDA: cudaMalloc
    SYCL: sycl::malloc_device(device, context)
```

Source: [Src/Base/AMReX_Arena.cpp:172](../../Src/Base/AMReX_Arena.cpp#L172) through [Src/Base/AMReX_Arena.cpp:347](../../Src/Base/AMReX_Arena.cpp#L347). Deallocation maps to `std::free`, `hipHostFree`/`cudaFreeHost`/`sycl::free`, or `hipFree`/`cudaFree`/`sycl::free` ([Src/Base/AMReX_Arena.cpp:350](../../Src/Base/AMReX_Arena.cpp#L350) through [Src/Base/AMReX_Arena.cpp:373](../../Src/Base/AMReX_Arena.cpp#L373)).

The arena classification helpers report device accessibility, host accessibility, managed/device/pinned status from these flags ([Src/Base/AMReX_Arena.cpp:65](../../Src/Base/AMReX_Arena.cpp#L65) through [Src/Base/AMReX_Arena.cpp:120](../../Src/Base/AMReX_Arena.cpp#L120)).

GPU-aware allocator wrappers in `AMReX_GpuAllocators.H` simply forward STL-style allocation to the chosen global arena: `The_Arena`, `The_Device_Arena`, `The_Pinned_Arena`, `The_Managed_Arena`, or `The_Async_Arena` ([Src/Base/AMReX_GpuAllocators.H:71](../../Src/Base/AMReX_GpuAllocators.H#L71) through [Src/Base/AMReX_GpuAllocators.H:99](../../Src/Base/AMReX_GpuAllocators.H#L99)).

## Launch Mechanism Initialization

Most launch code is template/header-only and is not separately "initialized" beyond the state set by `Gpu::Device::Initialize()`:

- `in_launch_region` starts as `true` in GPU builds ([Src/Base/AMReX_GpuControl.cpp:6](../../Src/Base/AMReX_GpuControl.cpp#L6), [Src/Base/AMReX_GpuControl.cpp:7](../../Src/Base/AMReX_GpuControl.cpp#L7)).
- `Gpu::inLaunchRegion()` and `Gpu::setLaunchRegion()` read/write that global flag ([Src/Base/AMReX_GpuControl.H:88](../../Src/Base/AMReX_GpuControl.H#L88) through [Src/Base/AMReX_GpuControl.H:118](../../Src/Base/AMReX_GpuControl.H#L118)).
- `LaunchSafeGuard` and `GraphSafeGuard` are RAII wrappers for launch and graph flags ([Src/Base/AMReX_GpuControl.H:130](../../Src/Base/AMReX_GpuControl.H#L130) through [Src/Base/AMReX_GpuControl.H:146](../../Src/Base/AMReX_GpuControl.H#L146)).

Kernel launch configuration depends on:

- compile-time `AMREX_GPU_MAX_THREADS`;
- `Gpu::Device::numThreadsMin`, `numThreadsOverride`, and `numBlocksOverride`;
- device properties queried during `initialize_gpu()`.

`ExecutionConfig` constructors call `Gpu::Device::grid_stride_threads_and_blocks()` or `n_threads_and_blocks()` ([Src/Base/AMReX_GpuLaunch.H:118](../../Src/Base/AMReX_GpuLaunch.H#L118) through [Src/Base/AMReX_GpuLaunch.H:147](../../Src/Base/AMReX_GpuLaunch.H#L147)). `initialize_gpu()` reads thread/block overrides into static variables ([Src/Base/AMReX_GpuDevice.cpp:643](../../Src/Base/AMReX_GpuDevice.cpp#L643) through [Src/Base/AMReX_GpuDevice.cpp:667](../../Src/Base/AMReX_GpuDevice.cpp#L667)).

Default sizing:

- `n_threads_and_blocks(N)` uses `AMREX_GPU_MAX_THREADS` threads and enough blocks to cover `N` ([Src/Base/AMReX_GpuDevice.cpp:1189](../../Src/Base/AMReX_GpuDevice.cpp#L1189) through [Src/Base/AMReX_GpuDevice.cpp:1194](../../Src/Base/AMReX_GpuDevice.cpp#L1194)).
- tiled box launches prefer x-direction coalescing and respect device max thread dimensions ([Src/Base/AMReX_GpuDevice.cpp:1204](../../Src/Base/AMReX_GpuDevice.cpp#L1204) through [Src/Base/AMReX_GpuDevice.cpp:1259](../../Src/Base/AMReX_GpuDevice.cpp#L1259)).
- grid-stride defaults use `32 * num_SMs` blocks when possible and then apply runtime block/thread overrides ([Src/Base/AMReX_GpuDevice.cpp:1262](../../Src/Base/AMReX_GpuDevice.cpp#L1262) through [Src/Base/AMReX_GpuDevice.cpp:1338](../../Src/Base/AMReX_GpuDevice.cpp#L1338)).
- CUDA/HIP `max_blocks_per_launch` is computed as `4 * numMultiProcessors() * maxThreadsPerMultiProcessor() / AMREX_GPU_MAX_THREADS`; SYCL leaves the default value ([Src/Base/AMReX_GpuDevice.cpp:681](../../Src/Base/AMReX_GpuDevice.cpp#L681) through [Src/Base/AMReX_GpuDevice.cpp:685](../../Src/Base/AMReX_GpuDevice.cpp#L685)).

CUDA/HIP kernel launches go through `AMREX_LAUNCH_KERNEL` / `AMREX_LAUNCH_KERNEL_NOBOUND` macros ([Src/Base/AMReX_GpuLaunch.H:35](../../Src/Base/AMReX_GpuLaunch.H#L35) through [Src/Base/AMReX_GpuLaunch.H:45](../../Src/Base/AMReX_GpuLaunch.H#L45)) and the `launch_global` wrapper ([Src/Base/AMReX_GpuLaunch.H:54](../../Src/Base/AMReX_GpuLaunch.H#L54) through [Src/Base/AMReX_GpuLaunch.H:67](../../Src/Base/AMReX_GpuLaunch.H#L67)). The low-level launch helpers pass `Gpu::gpuStream()` to the backend launch ([Src/Base/AMReX_GpuLaunchFunctsG.H:902](../../Src/Base/AMReX_GpuLaunchFunctsG.H#L902) through [Src/Base/AMReX_GpuLaunchFunctsG.H:929](../../Src/Base/AMReX_GpuLaunchFunctsG.H#L929)).

User-facing `launch(...)` and `ParallelFor(...)` overloads default to `AMREX_GPU_MAX_THREADS` ([Src/Base/AMReX_GpuLaunchFunctsG.H:1295](../../Src/Base/AMReX_GpuLaunchFunctsG.H#L1295) through [Src/Base/AMReX_GpuLaunchFunctsG.H:1320](../../Src/Base/AMReX_GpuLaunchFunctsG.H#L1320)).

`HostDeviceParallelFor` checks `Gpu::inLaunchRegion()`: if true, it launches on the GPU; if false, it runs a host loop for CUDA/HIP builds, while SYCL aborts for that HOST_DEVICE path ([Src/Base/AMReX_GpuLaunchFunctsG.H:1784](../../Src/Base/AMReX_GpuLaunchFunctsG.H#L1784) through [Src/Base/AMReX_GpuLaunchFunctsG.H:1814](../../Src/Base/AMReX_GpuLaunchFunctsG.H#L1814)).

CUDA graph warm-up can be requested by `device.graph_init=1`; AMReX records dummy graph nodes with `InitializeGraph(graph_size)` ([Src/Base/AMReX_GpuDevice.cpp:122](../../Src/Base/AMReX_GpuDevice.cpp#L122) through [Src/Base/AMReX_GpuDevice.cpp:145](../../Src/Base/AMReX_GpuDevice.cpp#L145), [Src/Base/AMReX_GpuDevice.cpp:669](../../Src/Base/AMReX_GpuDevice.cpp#L669) through [Src/Base/AMReX_GpuDevice.cpp:679](../../Src/Base/AMReX_GpuDevice.cpp#L679)). CUDA graph recording and execution are CUDA-only code paths ([Src/Base/AMReX_GpuDevice.cpp:999](../../Src/Base/AMReX_GpuDevice.cpp#L999) through [Src/Base/AMReX_GpuDevice.cpp:1113](../../Src/Base/AMReX_GpuDevice.cpp#L1113)).

## GPU-aware MPI

`ParallelDescriptor::Initialize()` detects GPU-aware MPI after GPU device initialization and before arena initialization ([Src/Base/AMReX.cpp:686](../../Src/Base/AMReX.cpp#L686), [Src/Base/AMReX.cpp:689](../../Src/Base/AMReX.cpp#L689)).

Detection paths:

- CUDA + Open MPI extension: `MPIX_Query_cuda_support()` ([Src/Base/AMReX_ParallelDescriptor.cpp:1548](../../Src/Base/AMReX_ParallelDescriptor.cpp#L1548) through [Src/Base/AMReX_ParallelDescriptor.cpp:1551](../../Src/Base/AMReX_ParallelDescriptor.cpp#L1551)).
- CUDA + MPICH extension: `MPIX_GPU_query_support(MPIX_GPU_SUPPORT_CUDA, ...)` ([Src/Base/AMReX_ParallelDescriptor.cpp:1552](../../Src/Base/AMReX_ParallelDescriptor.cpp#L1552) through [Src/Base/AMReX_ParallelDescriptor.cpp:1556](../../Src/Base/AMReX_ParallelDescriptor.cpp#L1556)).
- HIP + Open MPI ROCm extension: `MPIX_Query_rocm_support()` ([Src/Base/AMReX_ParallelDescriptor.cpp:1559](../../Src/Base/AMReX_ParallelDescriptor.cpp#L1559) through [Src/Base/AMReX_ParallelDescriptor.cpp:1562](../../Src/Base/AMReX_ParallelDescriptor.cpp#L1562)).
- HIP + MPICH extension: `MPIX_GPU_query_support(MPIX_GPU_SUPPORT_HIP, ...)` ([Src/Base/AMReX_ParallelDescriptor.cpp:1563](../../Src/Base/AMReX_ParallelDescriptor.cpp#L1563) through [Src/Base/AMReX_ParallelDescriptor.cpp:1567](../../Src/Base/AMReX_ParallelDescriptor.cpp#L1567)).
- SYCL + MPICH Level Zero extension: `MPIX_GPU_query_support(MPIX_GPU_SUPPORT_ZE, ...)` ([Src/Base/AMReX_ParallelDescriptor.cpp:1570](../../Src/Base/AMReX_ParallelDescriptor.cpp#L1570) through [Src/Base/AMReX_ParallelDescriptor.cpp:1576](../../Src/Base/AMReX_ParallelDescriptor.cpp#L1576)).

The detected value defaults to `false` and is exposed as `amrex.use_gpu_aware_mpi`, allowing runtime override through ParmParse ([Src/Base/AMReX_ParallelDescriptor.cpp:68](../../Src/Base/AMReX_ParallelDescriptor.cpp#L68), [Src/Base/AMReX_ParallelDescriptor.cpp:1581](../../Src/Base/AMReX_ParallelDescriptor.cpp#L1581) through [Src/Base/AMReX_ParallelDescriptor.cpp:1584](../../Src/Base/AMReX_ParallelDescriptor.cpp#L1584)).

If GPU-aware MPI is available/enabled, `The_Comms_Arena()` uses device memory, either aliasing `The_Device_Arena()` when compatible or creating a separate device-memory CArena ([Src/Base/AMReX_Arena.cpp:525](../../Src/Base/AMReX_Arena.cpp#L525) through [Src/Base/AMReX_Arena.cpp:538](../../Src/Base/AMReX_Arena.cpp#L538)). If not, `The_Comms_Arena()` aliases `The_Pinned_Arena()` ([Src/Base/AMReX_Arena.cpp:539](../../Src/Base/AMReX_Arena.cpp#L539) through [Src/Base/AMReX_Arena.cpp:541](../../Src/Base/AMReX_Arena.cpp#L541)). Higher-level communication paths then stage through host/pinned memory when device buffers cannot be passed directly to MPI; for example, FabArray communication checks device arenas against `UseGpuAwareMpi()` before choosing staging behavior ([Src/Base/AMReX_FabArrayCommI.H:771](../../Src/Base/AMReX_FabArrayCommI.H#L771)).

## Fallback Without GPU Support

When compiled without `AMREX_USE_GPU`:

- `amrex::Initialize()` does not call `Gpu::Device::Initialize()` because the call is inside `#ifdef AMREX_USE_GPU` ([Src/Base/AMReX.cpp:556](../../Src/Base/AMReX.cpp#L556) through [Src/Base/AMReX.cpp:562](../../Src/Base/AMReX.cpp#L562)).
- `Gpu::inLaunchRegion()` is a constexpr `false`, `notInLaunchRegion()` is `true`, and launch/graph/single-stream guards become no-op or CPU-default states ([Src/Base/AMReX_GpuControl.H:197](../../Src/Base/AMReX_GpuControl.H#L197) through [Src/Base/AMReX_GpuControl.H:225](../../Src/Base/AMReX_GpuControl.H#L225)).
- `AMREX_DEFAULT_RUNON` defaults to `RunOn::Host` ([Src/Base/AMReX_GpuControl.H:72](../../Src/Base/AMReX_GpuControl.H#L72) through [Src/Base/AMReX_GpuControl.H:76](../../Src/Base/AMReX_GpuControl.H#L76)).
- `The_Device_Arena()`, `The_Managed_Arena()`, and `The_Comms_Arena()` are `The_BArena()` CPU arenas ([Src/Base/AMReX_Arena.cpp:496](../../Src/Base/AMReX_Arena.cpp#L496), [Src/Base/AMReX_Arena.cpp:510](../../Src/Base/AMReX_Arena.cpp#L510), [Src/Base/AMReX_Arena.cpp:542](../../Src/Base/AMReX_Arena.cpp#L542)).
- `Arena::isDeviceAccessible()` is false; host accessibility is true ([Src/Base/AMReX_Arena.cpp:65](../../Src/Base/AMReX_Arena.cpp#L65) through [Src/Base/AMReX_Arena.cpp:84](../../Src/Base/AMReX_Arena.cpp#L84)).
- `AMReX_GpuLaunch.H` includes CPU launch functions instead of GPU launch functions ([Src/Base/AMReX_GpuLaunch.H:292](../../Src/Base/AMReX_GpuLaunch.H#L292) through [Src/Base/AMReX_GpuLaunch.H:299](../../Src/Base/AMReX_GpuLaunch.H#L299)).
- CPU `ParallelFor` and `For` are plain host loops with optional SIMD pragmas ([Src/Base/AMReX_GpuLaunchFunctsC.H:121](../../Src/Base/AMReX_GpuLaunchFunctsC.H#L121) through [Src/Base/AMReX_GpuLaunchFunctsC.H:191](../../Src/Base/AMReX_GpuLaunchFunctsC.H#L191)).

GPU containers therefore continue to compile as allocator-backed host containers where the selected arena is a CPU arena. Some helper routines explicitly switch to host loops under `#ifndef AMREX_USE_GPU`, such as `Gpu::fillAsync` ([Src/Base/AMReX_GpuContainers.H:418](../../Src/Base/AMReX_GpuContainers.H#L418) through [Src/Base/AMReX_GpuContainers.H:422](../../Src/Base/AMReX_GpuContainers.H#L422)).

## Platform-specific Branch Summary

```text
CUDA
  - Device count: cudaGetDeviceCount
  - Select: cudaSetDevice unless minimal
  - Properties: cudaGetDeviceProperties
  - Requires compute capability >= 3.5
  - Streams: cudaStreamCreate/cudaStreamDestroy
  - Allocations: cudaMalloc, cudaMallocManaged, cudaHostAlloc
  - MPI detection: MPIX_Query_cuda_support or MPICH CUDA query
  - Extra: CUDA profiler hooks, optional CUDA graph initialization

HIP
  - Device count: hipGetDeviceCount
  - Select: hipSetDevice unless minimal
  - Properties: hipGetDeviceProperties
  - Streams: hipStreamCreate/hipStreamDestroy
  - Allocations: hipMalloc, hipMallocManaged, hipHostMalloc
  - MPI detection: MPIX_Query_rocm_support or MPICH HIP query
  - Extra: optional memory pool support query, ROCtx profiler hooks

SYCL
  - Device count: sycl::platform(sycl::gpu_selector_v).get_devices()
  - Select: store gpu_devices[device_id] in sycl_device
  - Context: create sycl::context with AMReX async exception handler
  - Queues: in-order sycl::queue objects
  - Properties: filled from sycl::info::device queries
  - Allocations: sycl::malloc_device, malloc_shared, malloc_host
  - MPI detection: MPICH Level Zero query when available
  - Extra: Intel extension properties and free-memory query when available
```

## Key Classes and State

- `Gpu::Device`: owns selected device id, device properties, stream pool, per-thread stream indices, external stream stack, launch sizing defaults, and memory/profiler helpers ([Src/Base/AMReX_GpuDevice.H:77](../../Src/Base/AMReX_GpuDevice.H#L77) through [Src/Base/AMReX_GpuDevice.H:199](../../Src/Base/AMReX_GpuDevice.H#L199)).
- `Gpu::StreamManager`: wraps a backend stream/queue plus deferred stream-ordered frees ([Src/Base/AMReX_GpuDevice.H:63](../../Src/Base/AMReX_GpuDevice.H#L63) through [Src/Base/AMReX_GpuDevice.H:73](../../Src/Base/AMReX_GpuDevice.H#L73)).
- `Arena` / `CArena`: implement pooled system allocations over CPU, device, managed, or pinned backend allocation APIs ([Src/Base/AMReX_Arena.H:78](../../Src/Base/AMReX_Arena.H#L78), [Src/Base/AMReX_Arena.cpp:172](../../Src/Base/AMReX_Arena.cpp#L172)).
- Global arenas: `The_Arena`, `The_Device_Arena`, `The_Managed_Arena`, `The_Pinned_Arena`, `The_Comms_Arena`, and `The_Cpu_Arena` ([Src/Base/AMReX_Arena.H:48](../../Src/Base/AMReX_Arena.H#L48) through [Src/Base/AMReX_Arena.H:71](../../Src/Base/AMReX_Arena.H#L71)).

