# AMReX Startup Flow

> 📐 [查看架构图](startup-flow-architecture.html)

This note traces the AMReX startup path centered on `Src/`, especially the common C++ entry pattern:

```cpp
int main (int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    ...
    amrex::Finalize();
}
```

Representative tests use this form, for example `Tests/Amr/Advection_AmrCore/Source/main.cpp:12-14`, `Tests/GPU/CNS/Source/main.cpp:13-15`, and many other `Tests/*/main.cpp` files.

## Key Files

- `Src/Base/AMReX.H:78-125`: public declarations for `Initialize()`, `Finalize()`, `Init_minimal()`, `Finalize_minimal()`, and finalize/initialize callback registration.
- `Src/Base/AMReX.cpp:341-800`: main implementation of `amrex::Initialize()` overloads and startup ordering.
- `Src/Base/AMReX.cpp:809-953`: main implementation of `amrex::Finalize()`.
- `Src/Base/AMReX_ParallelDescriptor.cpp:297-340`: MPI startup and ownership decision.
- `Src/Base/AMReX_ParallelDescriptor.cpp:1545-1587`: post-MPI AMReX parallel setup, including GPU-aware MPI detection.
- `Src/Base/AMReX_ParmParse.cpp:1418-1465` and `Src/Base/AMReX_ParmParse.cpp:1650-1664`: runtime parameter initialization.
- `Src/Base/AMReX_GpuDevice.cpp:225-459`: GPU device initialization for CUDA/HIP/SYCL builds.
- `Src/Base/AMReX_Arena.cpp:394-585`: AMReX arena and memory pool setup.
- `Src/Base/AMReX_BoxArray.cpp:238-279`: `BoxArray` and `BARef` global setup.
- `Src/Base/AMReX_DistributionMapping.cpp:107-164`: `DistributionMapping` defaults and strategy setup.
- `Src/Base/AMReX_BLBackTrace.cpp:49-120`: signal handler target used by AMReX.

## Public Initialize Variants

The public overloads are declared in `Src/Base/AMReX.H:78-100`.

- `amrex::Initialize(int& argc, char**& argv, const std::function<void()>& func_parm_parse, ...)` delegates to the full initializer with `build_parm_parse=true` and `MPI_COMM_WORLD` at `Src/Base/AMReX.cpp:352-360`.
- `amrex::Initialize(int& argc, char**& argv, bool build_parm_parse=true, MPI_Comm mpi_comm=MPI_COMM_WORLD, ...)` is the full implementation at `Src/Base/AMReX.cpp:362-800`.
- `amrex::Initialize(MPI_Comm mpi_comm, ...)` constructs a zero-argument initialization and calls the full implementation with `build_parm_parse=false` at `Src/Base/AMReX.cpp:341-350`.
- `amrex::Init_minimal(MPI_Comm mpi_comm)` increments a minimal-init counter and calls `Initialize(mpi_comm)` at `Src/Base/AMReX.cpp:1091-1099`. Minimal mode disables signal handling, sets verbosity to zero, skips random seed initialization and async output, and avoids preallocating pinned arena memory.
- Fortran entry points convert a command string to `argc/argv` and call the C++ initializer in `Src/F_Interfaces/Base/AMReX_init_fi.cpp:16-37`; Fortran parallel initialization can also call `MPI_Init` directly in `Src/F_Interfaces/Base/AMReX_parallel_mod.F90:65-101`.

## High-Level Pipeline

For `amrex::Initialize(argc, argv)`, the effective path is:

```text
user main
  -> amrex::Initialize(argc, argv)
     -> full Initialize(argc, argv, build_parm_parse=true, MPI_COMM_WORLD, ...)
        -> set AMReX system defaults
        -> ParallelDescriptor::StartParallel()
           -> MPI_Initialized()
           -> MPI_Init_thread() or MPI_Init(), if AMReX owns MPI
           -> MPI_Comm_dup(), if MPI already initialized by caller
        -> record executable path and command-line text
        -> run ExecOnInitialize stack
        -> initialize BLProfiler
        -> ParmParse::Initialize()
           -> AMREX_DEFAULT_INIT environment defaults
           -> optional inputs file
           -> command-line key/value overrides
        -> optional user func_parm_parse()
        -> read/add core amrex.* defaults
        -> OpenMP::Initialize(), if enabled
        -> Machine::Initialize()
        -> Gpu::Device::Initialize(), if enabled
        -> install signal/FPE handlers
        -> ParallelDescriptor::Initialize()
           -> GPU-aware MPI detection and communication teams
        -> TinyProfiler memory init
        -> Arena::Initialize()
        -> amrex_mempool_init()
        -> random seed setup
        -> BaseFab, BoxArray, DistributionMapping, FArrayBox, IArrayBox
        -> FabArrayBase, MultiFab, iMultiFab, VisMF, AsyncOut
        -> optional FFT, EB, HYPRE, PETSc, SUNDIALS initialization
        -> TinyProfiler init
        -> push AMReX instance and return AMReX::top()
```

## Step-by-Step Call Chain

1. Public overload selection.
   - `amrex::Initialize(argc, argv, func, ...)` calls the full overload with `MPI_COMM_WORLD` and `build_parm_parse=true` at `Src/Base/AMReX.cpp:353-359`.
   - The full initializer starts at `Src/Base/AMReX.cpp:363`.

2. Global system defaults.
   - Normal initialization sets signal handling on, enables SIGSEGV/SIGINT/SIGABRT/SIGFPE/SIGILL handling by default, enables `call_addr2line`, stores output/error streams, and installs the optional error handler at `Src/Base/AMReX.cpp:384-399`.
   - Minimal initialization sets `verbose=0`, disables signal handling, disables `call_addr2line`, and clears custom streams/handlers at `Src/Base/AMReX.cpp:368-383`.
   - Static default variables live in `namespace amrex::system` at `Src/Base/AMReX.cpp:106-129`.

3. MPI startup.
   - `Initialize()` calls `ParallelDescriptor::StartParallel(&argc, &argv, mpi_comm)` at `Src/Base/AMReX.cpp:401`.
   - `StartParallel()` checks `MPI_Initialized()` at `Src/Base/AMReX_ParallelDescriptor.cpp:297-302`.
   - If MPI is not initialized, AMReX calls `MPI_Init_thread(argc, argv, MPI_THREAD_MULTIPLE, ...)` when `AMREX_MPI_THREAD_MULTIPLE` is defined, otherwise `MPI_Init(argc, argv)` at `Src/Base/AMReX_ParallelDescriptor.cpp:303-312`; AMReX then uses `MPI_COMM_WORLD` and records that it should call `MPI_Finalize()` later at `Src/Base/AMReX_ParallelDescriptor.cpp:314-315`.
   - If MPI is already initialized, AMReX duplicates the supplied communicator and records that it does not own MPI finalization at `Src/Base/AMReX_ParallelDescriptor.cpp:316-319`.
   - With `AMREX_MPI_THREAD_MULTIPLE`, AMReX verifies the provided thread level and aborts if it is too low at `Src/Base/AMReX_ParallelDescriptor.cpp:326-340`.

4. Command-line capture.
   - `Initialize()` builds `system::exename`, `command_line`, and `command_arguments` from `argv` at `Src/Base/AMReX.cpp:415-431`.
   - Accessors are `amrex::get_command()`, `amrex::command_argument_count()`, and `amrex::get_command_argument()` at `Src/Base/AMReX.cpp:967-987`.

5. Early callbacks and profiling.
   - Functions registered with `ExecOnInitialize()` are popped and executed in LIFO order at `Src/Base/AMReX.cpp:437-447`.
   - `BL_PROFILE_INITIALIZE()` runs at `Src/Base/AMReX.cpp:449`.
   - Finalize callbacks are stored by `ExecOnFinalize()` in `The_Finalize_Function_Stack` at `Src/Base/AMReX.cpp:323-333` and are later run at `Src/Base/AMReX.cpp:846-856`.

6. ParmParse construction and command-line parsing.
   - If `build_parm_parse` is true and `argc == 1`, AMReX initializes `ParmParse` with no input file or extra arguments at `Src/Base/AMReX.cpp:452-457`.
   - If the first post-executable argument begins with `-`, AMReX avoids treating the command line as ParmParse input and initializes with no inputs at `Src/Base/AMReX.cpp:458-467`.
   - Otherwise AMReX scans up to `--`; arguments after `--` are ignored by ParmParse at `Src/Base/AMReX.cpp:470-476`.
   - If `argv[1]` contains `=` or `argv[2]` is exactly `=`, AMReX treats the command line as key/value ParmParse input with no inputs file at `Src/Base/AMReX.cpp:477-483`.
   - Otherwise `argv[1]` is treated as the inputs file and later arguments before `--` are command-line overrides at `Src/Base/AMReX.cpp:484-488`.
   - If `build_parm_parse` is false, AMReX still calls `ParmParse::Initialize(0,nullptr,nullptr)` at `Src/Base/AMReX.cpp:492-494`.
   - `ParmParse::Initialize()` checks for double initialization, sizes thread-local parser-recursion state, calls `ppinit()`, and registers `ParmParse::Finalize()` at `Src/Base/AMReX_ParmParse.cpp:1650-1664`.
   - `ppinit()` first loads `AMREX_DEFAULT_INIT`, then the optional input file, then appends command-line definitions so command-line values override earlier defaults by being appended later at `Src/Base/AMReX_ParmParse.cpp:1418-1465`.
   - Input files are read once and broadcast through `ParallelDescriptor::ReadAndBcastFile()` at `Src/Base/AMReX_ParmParse.cpp:614-643`; parser conditionals support `AMREX_SPACEDIM`, `AMREX_USE_GPU`, and `!AMREX_USE_GPU` branches at `Src/Base/AMReX_ParmParse.cpp:648-709`.
   - `FILE = <path>` recursively includes another file, and `UNSET = <key>` removes keys at `Src/Base/AMReX_ParmParse.cpp:742-795`.

7. Core AMReX parameters.
   - AMReX invokes the optional user parameter hook `func_parm_parse()` after the initial table is built at `Src/Base/AMReX.cpp:496-498`.
   - It then reads/adds `amrex.verbose` and `amrex.init_snan` at `Src/Base/AMReX.cpp:500-506`.
   - Later it reads/adds `amrex.regtest_reduction`, `amrex.signal_handling`, `amrex.throw_exception`, `amrex.call_addr2line`, and `amrex.abort_on_unused_inputs` at `Src/Base/AMReX.cpp:564-570`.
   - Defaults are commonly recorded with `ParmParse::queryAdd`, which both queries user input and adds the effective default when absent.

8. OpenMP and machine detection.
   - If `AMREX_USE_OMP` is enabled, `OpenMP::Initialize()` is called at `Src/Base/AMReX.cpp:523-524`.
   - `OpenMP::Initialize()` reads/adds `amrex.omp_threads`, optionally sets the OpenMP thread count, and initializes OpenMP locks at `Src/Base/AMReX_OpenMP.cpp:148-203`.
   - `Machine::Initialize()` records known machine names from environment variables and registers finalization at `Src/Base/AMReX_Machine.cpp:14-42`. GPU assignment uses this for Perlmutter and Frontier heuristics.

9. GPU initialization.
   - In GPU builds, `Gpu::Device::Initialize(initialization_by_init_minimal, a_device_id)` runs after ParmParse and machine detection at `Src/Base/AMReX.cpp:555-562`.
   - It reads/adds `amrex.max_gpu_streams` and `device.verbose` at `Src/Base/AMReX_GpuDevice.cpp:239-247`.
   - CUDA/HIP count devices with `cudaGetDeviceCount()` or `hipGetDeviceCount()`; SYCL uses `sycl::gpu_selector_v` and platform devices at `Src/Base/AMReX_GpuDevice.cpp:256-273`.
   - Device selection is: current device in minimal mode, explicit `a_device_id` when nonnegative, zero for single process or single visible GPU, otherwise local rank/node rank/processor rank/modulo mapping at `Src/Base/AMReX_GpuDevice.cpp:275-302`.
   - Perlmutter and Frontier remap visible multi-GPU order with machine-specific heuristics at `Src/Base/AMReX_GpuDevice.cpp:304-325`.
   - CUDA/HIP call `cudaSetDevice()` or `hipSetDevice()` outside minimal mode at `Src/Base/AMReX_GpuDevice.cpp:328-333`; backend-specific `initialize_gpu(minimal)` follows at `Src/Base/AMReX_GpuDevice.cpp:335-340`.
   - Multi-rank GPU builds gather UUIDs through MPI for CUDA/HIP/SYCL to count unique devices and ranks sharing a device at `Src/Base/AMReX_GpuDevice.cpp:341-425`.
   - CUPTI startup is optional and follows GPU initialization at `Src/Base/AMReX.cpp:559-560`.

10. Signal handling and FPE traps.
    - Signal-related ParmParse keys are read after GPU initialization, because SYCL can alter defaults based on device vendor at `Src/Base/AMReX.cpp:564-579`.
    - For Intel SYCL GPU devices, SIGSEGV handling is disabled by default because discrete Intel GPU managed memory may use SIGSEGV internally at `Src/Base/AMReX.cpp:572-579`.
    - When enabled, AMReX saves prior handlers and installs `BLBackTrace::handler` for SIGSEGV, SIGTERM, SIGINT, SIGABRT, SIGFPE, and SIGILL according to individual `amrex.handle_*` switches at `Src/Base/AMReX.cpp:581-625`.
    - FPE trap switches `amrex.fpe_trap_invalid`, `amrex.fpe_trap_zero`, and `amrex.fpe_trap_overflow` are read/addded at `Src/Base/AMReX.cpp:627-633`.
    - Linux/glibc uses `fegetexcept()` and `feenableexcept()` at `Src/Base/AMReX.cpp:634-644`; Apple x86_64 uses SSE exception masks at `Src/Base/AMReX.cpp:645-654`; Apple aarch64 configures FPCR and expects SIGILL for traps at `Src/Base/AMReX.cpp:657-672`.
    - `BLBackTrace::handler` resets the signal to default, finalizes async output, prints the signal cause, writes a `Backtrace.<rank>[.<thread>]` file, and includes AMReX backtrace stack entries at `Src/Base/AMReX_BLBackTrace.cpp:49-120`.

11. AMReX parallel layer.
    - `ParallelDescriptor::Initialize()` is called at `Src/Base/AMReX.cpp:686`.
    - In GPU builds it probes GPU-aware MPI support through Open MPI or MPICH extension APIs for CUDA, HIP, or SYCL/Level Zero at `Src/Base/AMReX_ParallelDescriptor.cpp:1545-1580`.
    - It reads/adds `amrex.use_gpu_aware_mpi` and starts AMReX communication teams at `Src/Base/AMReX_ParallelDescriptor.cpp:1581-1586`.

12. Memory arenas and mempool.
    - `BL_TINY_PROFILE_MEMORYINITIALIZE()` runs before arena setup at `Src/Base/AMReX.cpp:688`.
    - `Arena::Initialize(initialization_by_init_minimal)` runs at `Src/Base/AMReX.cpp:689`.
    - Arena defaults are file-scope variables in `Src/Base/AMReX_Arena.cpp:29-61`: default init sizes are 8 MiB, release thresholds default to `Long::max()`, defragmentation defaults are mostly true, HIP comms defragmentation defaults false, and `the_arena_is_managed` defaults false.
    - In non-minimal GPU mode, the main arena default init size is reset to three quarters of per-partner GPU memory, capped by SYCL maximum allocation size when applicable, at `Src/Base/AMReX_Arena.cpp:408-417`.
    - `AMREX_THE_ARENA_INIT_SIZE` can override the main arena init size before ParmParse keys are queried at `Src/Base/AMReX_Arena.cpp:423-428`.
    - Arena ParmParse keys are read/added under `amrex.*`: `the_arena_init_size`, `the_device_arena_init_size`, `the_managed_arena_init_size`, `the_pinned_arena_init_size`, `the_comms_arena_init_size`, release thresholds, defragmentation flags, `the_arena_is_managed`, and `abort_on_out_of_gpu_memory` at `Src/Base/AMReX_Arena.cpp:430-448`.
    - `The_Arena`, `The_Async_Arena`, `The_Device_Arena`, `The_Managed_Arena`, `The_Pinned_Arena`, `The_CPU_Arena`, and `The_Comms_Arena` are constructed and optionally preallocated at `Src/Base/AMReX_Arena.cpp:449-585`.
    - `The_Comms_Arena` uses device memory if GPU-aware MPI is enabled; otherwise it falls back to pinned memory at `Src/Base/AMReX_Arena.cpp:525-544`.
    - `amrex_mempool_init()` follows arena setup at `Src/Base/AMReX.cpp:690`; it creates one CPU `CArena` per OpenMP thread and warms it with a 1 MiB double buffer at `Src/Base/AMReX_MemPool.cpp:31-66`.

13. Random state and core data structures.
    - Normal initialization seeds AMReX random state with `MyProc()+1` and `NProcs()` at `Src/Base/AMReX.cpp:692-697`; minimal initialization skips this.
    - Thread-safe global initialization then occurs in this exact order at `Src/Base/AMReX.cpp:699-712`:
      - `BaseFab_Initialize()`
      - `BoxArray::Initialize()`
      - `DistributionMapping::Initialize()`
      - `FArrayBox::Initialize()`
      - `IArrayBox::Initialize()`
      - `FabArrayBase::Initialize()`
      - `MultiFab::Initialize()`
      - `iMultiFab::Initialize()`
      - `VisMF::Initialize()`
      - `AsyncOut::Initialize()` unless minimal
      - `VectorGrowthStrategy::Initialize()`

14. BoxArray setup.
    - `BoxArray::Initialize()` sets an internal initialized flag, calls `BARef::Initialize()`, and registers `BoxArray::Finalize()` at `Src/Base/AMReX_BoxArray.cpp:270-279`.
    - `BARef::Initialize()` sets its own flag and optionally registers memory profiling categories for BoxArray storage at `Src/Base/AMReX_BoxArray.cpp:238-260`.

15. DistributionMapping setup.
    - `DistributionMapping::m_Strategy` defaults to `SFC` at `Src/Base/AMReX_DistributionMapping.cpp:41-44`.
    - `DistributionMapping::Initialize()` resets defaults every startup: `verbose=0`, `sfc_threshold=0`, `max_efficiency=0.9`, `node_size=0`, `flag_verbose_mapper=0` at `Src/Base/AMReX_DistributionMapping.cpp:107-118`.
    - It reads `DistributionMapping.verbose`, `DistributionMapping.efficiency`, `DistributionMapping.sfc_threshold`, `DistributionMapping.node_size`, `DistributionMapping.verbose_mapper`, and `DistributionMapping.strategy` at `Src/Base/AMReX_DistributionMapping.cpp:119-155`.
    - If no strategy is specified, it applies the current default strategy, which is SFC, at `Src/Base/AMReX_DistributionMapping.cpp:156-159`.

16. FAB, FabArray, MultiFab, and I/O setup.
    - `BaseFab_Initialize()` resets per-thread allocation counters and registers memory profiling at `Src/Base/AMReX_BaseFab.cpp:29-56`.
    - `FArrayBox::Initialize()` reads `fab.format`, `fab.ordering`, `fab.initval`, and `fab.do_initval`; the default output format is native binary and the default init value is quiet NaN when available at `Src/Base/AMReX_FArrayBox.cpp:333-428`.
    - `FabArrayBase::Initialize()` reads/adds `fabarray.mfiter_tile_size`, `fabarray.comm_tile_size`, `fabarray.maxcomp`, and `amrex.mf.alloc_single_chunk` at `Src/Base/AMReX_FabArrayBase.cpp:94-132`.
    - `VisMF::Initialize()` applies default file counts, registers finalization, and reads `vismf.verbose` and `vismf.headerversion` at `Src/Base/AMReX_VisMF.cpp:108-130`.
    - `AsyncOut::Initialize()` reads/adds `amrex.async_out` and `amrex.async_out_nfiles`, optionally checks `MPI_THREAD_MULTIPLE`, splits an output communicator, and starts a background thread at `Src/Base/AMReX_AsyncOut.cpp:23-55`.

17. Optional subsystem branches.
    - FFT: `FFT::detail::Initialize()` is called when `AMREX_USE_FFT` is enabled at `Src/Base/AMReX.cpp:714-716`; HIP builds call `rocfft_setup()`, and CPU multi-threaded FFTW builds initialize FFTW threads at `Src/FFT/AMReX_FFT.cpp:18-35`.
    - EB: `EB2::Initialize()` is called when `AMREX_USE_EB` is enabled at `Src/Base/AMReX.cpp:718-720`; it reads/adds `eb2.max_grid_size`, `eb2.extend_domain_face`, and `eb2.num_coarsen_opt` at `Src/EB/AMReX_EB2.cpp:35-43`.
    - Marching Cubes: in 3D EB finalization calls `MC::Finalize()` at `Src/EB/AMReX_EB2.cpp:45-50`; `MC::Initialize()` allocates and copies a lookup table to `The_Arena()` on GPU builds at `Src/EB/AMReX_MarchingCubes.cpp:651-662`.
    - HYPRE: if `AMREX_USE_HYPRE` and `amrex.init_hypre` are true, AMReX calls `HYPRE_Init()` and configures GPU memory/execution policy for CUDA/HIP HYPRE builds at `Src/Base/AMReX.cpp:725-773`.
    - PETSc: if `AMREX_USE_PETSC` and PETSc is not already initialized, AMReX calls `PetscInitialize()` and records ownership at `Src/Base/AMReX.cpp:775-787`.
    - SUNDIALS: if `AMREX_USE_SUNDIALS`, AMReX calls `sundials::Initialize(amrex::OpenMP::get_max_threads())` at `Src/Base/AMReX.cpp:789-790`.

18. Startup completion.
    - AMReX prints completion when verbose, initializes the tiny profiler, pushes a new `AMReX` instance onto the internal stack, and returns `AMReX::top()` at `Src/Base/AMReX.cpp:793-800`.
    - `amrex::Initialized()` is true when the AMReX instance stack is not empty at `Src/Base/AMReX.cpp:803-807`.

## Finalize Order

`amrex::Finalize()` delegates to `Finalize(AMReX::top())` at `Src/Base/AMReX.cpp:809-813`. The major shutdown order is:

```text
Finalize()
  -> synchronize all GPU streams
  -> erase AMReX instance
  -> PETSc Finalize if AMReX initialized PETSc
  -> HYPRE_Finalize if enabled/owned
  -> tiny/profile finalization
  -> deallocate GPU random seed array
  -> Lazy::Finalize if enabled
  -> run ExecOnFinalize stack in LIFO order
  -> mem profiler / SUNDIALS cleanup
  -> tiny memory profiler finalization
  -> amrex_mempool_finalize()
  -> Arena::Finalize()
  -> restore signal and FPE state
  -> Gpu::Device::Finalize()
  -> OpenMP::Finalize()
  -> UPC++ finalize if enabled
  -> restore new-handler and stream precision
  -> ParallelDescriptor::EndParallel()
     -> free duplicated communicator or call MPI_Finalize()
```

Important references:

- GPU stream synchronization and instance erase: `Src/Base/AMReX.cpp:816-823`.
- PETSc/HYPRE/profiling/random/Lazy cleanup: `Src/Base/AMReX.cpp:824-844`.
- Finalize callback stack: `Src/Base/AMReX.cpp:846-856`.
- MemPool and arena cleanup: `Src/Base/AMReX.cpp:897-900`.
- Signal/FPE restoration: `Src/Base/AMReX.cpp:902-924`.
- GPU/OpenMP/UPC++ cleanup and MPI shutdown: `Src/Base/AMReX.cpp:926-948`.
- `ParallelDescriptor::EndParallel()` frees the duplicated communicator if AMReX did not initialize MPI, or calls `MPI_Finalize()` if AMReX owns MPI, at `Src/Base/AMReX_ParallelDescriptor.cpp:444-453`.
- `Arena::Finalize()` prints usage, deletes arena objects, preserves default `BArena` fallbacks where applicable, and deregisters profiling at `Src/Base/AMReX_Arena.cpp:738-796`.

## Configuration and Default Parameter Sources

- Global AMReX system defaults are hard-coded in `Src/Base/AMReX.cpp:106-129` and reset for each initialization in `Src/Base/AMReX.cpp:368-399`.
- ParmParse boot defaults are loaded from `AMREX_DEFAULT_INIT` before input files and command-line overrides at `Src/Base/AMReX_ParmParse.cpp:1424-1463`.
- Arena defaults are file-scope values in `Src/Base/AMReX_Arena.cpp:29-61`, then adjusted by GPU memory/minimal mode/environment and ParmParse in `Src/Base/AMReX_Arena.cpp:408-448`.
- DistributionMapping defaults are explicitly reset inside `DistributionMapping::Initialize()` at `Src/Base/AMReX_DistributionMapping.cpp:107-118`.
- FArrayBox defaults are set inside `FArrayBox::Initialize()` at `Src/Base/AMReX_FArrayBox.cpp:391-425`.
- FabArray tile/default behavior is set or recorded in `FabArrayBase::Initialize()` at `Src/Base/AMReX_FabArrayBase.cpp:94-132`.
- Optional subsystems generally use `ParmParse::queryAdd()` during their own initialization so effective defaults are visible in the global parameter table.

## Platform-Specific Branches

- MPI thread support: `AMREX_MPI_THREAD_MULTIPLE` switches `MPI_Init()` to `MPI_Init_thread()` and validates `MPI_THREAD_MULTIPLE` at `Src/Base/AMReX_ParallelDescriptor.cpp:303-340`.
- PMI: `ParallelDescriptor::PMI_Initialize()` runs when `AMREX_PMI` is defined at `Src/Base/AMReX.cpp:406-408`.
- UPC++: `upcxx::init()` and `upcxx::finalize()` are guarded by `AMREX_USE_UPCXX` at `Src/Base/AMReX.cpp:433-435` and `Src/Base/AMReX.cpp:934-936`.
- GPU backends: CUDA/HIP/SYCL branches select device-count APIs, stream cleanup, UUID gathering, and GPU-aware MPI probes in `Src/Base/AMReX_GpuDevice.cpp:256-425`, `Src/Base/AMReX_GpuDevice.cpp:461-480`, and `Src/Base/AMReX_ParallelDescriptor.cpp:1545-1580`.
- SYCL Intel GPUs disable SIGSEGV handling by default at `Src/Base/AMReX.cpp:572-579`.
- FPE trap implementation differs across Linux/glibc, Apple x86_64, and Apple aarch64 at `Src/Base/AMReX.cpp:634-672`; restoration has matching branches at `Src/Base/AMReX.cpp:911-922`.
- Windows OpenMP lock storage uses heap-allocated `omp_lock_t` objects, while other platforms use direct `omp_lock_t` storage at `Src/Base/AMReX_OpenMP.cpp:190-199`.

## ASCII Summary

```text
main(argc, argv)
  |
  v
amrex::Initialize(argc, argv)
  |
  +-- system defaults / streams / error handler
  |
  +-- ParallelDescriptor::StartParallel
  |     +-- MPI_Initialized?
  |     +-- no  -> MPI_Init_thread or MPI_Init; AMReX owns MPI_Finalize
  |     +-- yes -> MPI_Comm_dup(user/default comm); caller owns MPI_Finalize
  |
  +-- command capture: exename, command_line, command_arguments
  +-- ExecOnInitialize callbacks
  +-- BLProfiler init
  |
  +-- ParmParse::Initialize
  |     +-- AMREX_DEFAULT_INIT
  |     +-- optional inputs file, broadcast by IO rank
  |     +-- command-line key/value overrides before "--"
  |     +-- func_parm_parse hook
  |
  +-- amrex.* core params
  +-- OpenMP params and locks
  +-- Machine env detection
  +-- GPU device init (CUDA/HIP/SYCL)
  +-- signal and FPE handlers
  +-- ParallelDescriptor::Initialize
  |     +-- GPU-aware MPI probe
  |     +-- communication teams
  |
  +-- Arena::Initialize
  |     +-- The_Arena / Device / Managed / Pinned / Comms / CPU / Async
  +-- amrex_mempool_init
  +-- random seed
  |
  +-- BaseFab -> BoxArray -> DistributionMapping
  +-- FArrayBox -> IArrayBox -> FabArrayBase
  +-- MultiFab -> iMultiFab -> VisMF -> AsyncOut
  +-- VectorGrowthStrategy
  |
  +-- optional FFT / EB / HYPRE / PETSc / SUNDIALS
  |
  v
AMReX::push(instance), return AMReX::top()
```

## Practical Startup Notes

- `ParmParse` exists before GPU, arena, distribution, and FAB initialization, so those subsystems can read runtime parameters during startup.
- `Gpu::Device::Initialize()` intentionally runs before `Arena::Initialize()`, because arena defaults depend on GPU memory and device-sharing information.
- `ParallelDescriptor::Initialize()` runs after GPU initialization so GPU-aware MPI and team setup can reflect backend availability.
- `BoxArray` and `DistributionMapping` are not constructed for a particular mesh during startup; their static/global support and defaults are initialized so later mesh objects can be created safely.
- Finalize callback registration is important: many subsystem `Initialize()` functions call `ExecOnFinalize()` so the later `Finalize()` LIFO pass cleans them up in reverse registration order.
