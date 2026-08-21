# AMReX 多 GPU 并行策略分析

本文面向 AMReX 开发者，基于当前源码树中的实际实现分析 AMReX 的 GPU 并行架构。重点结论是：AMReX 的主流多 GPU 模型是 **MPI ranks -> GPUs -> Boxes/Fabs -> GPU threads**。也就是说，跨 GPU 的并行主要由 MPI rank 分解实现；每个 rank 绑定一个当前 GPU 设备，在本 rank 拥有的 `FabArray`/`MultiFab` boxes、particle tiles 或 FFT 子域上发起 GPU kernels。AMReX 提供 CUDA/HIP/SYCL 的统一抽象、设备内存池、通信缓冲区、GPU-aware MPI 路径和 fused MultiFab kernel 入口，但不会在一个普通 rank 内自动把一个 `MultiFab` 的不同 boxes 分派到多张 GPU。

```text
全局 AMR 数据
  |
  |  BoxArray: 几何盒子列表
  |  DistributionMapping: box -> MPI rank
  v
+-------------------+    +-------------------+    +-------------------+
| MPI rank 0        |    | MPI rank 1        |    | MPI rank 2        |
| Gpu::Device id 0  |    | Gpu::Device id 1  |    | Gpu::Device id 2  |
| local boxes       |    | local boxes       |    | local boxes       |
| local Fabs        |    | local Fabs        |    | local Fabs        |
+-------------------+    +-------------------+    +-------------------+
        |                         |                         |
        v                         v                         v
  stream pool               stream pool               stream pool
        |                         |                         |
        v                         v                         v
  GPU blocks/threads        GPU blocks/threads        GPU blocks/threads
```

## 1. GPU 抽象层

### What

AMReX 的 GPU 抽象由 `Src/Base/AMReX_Gpu.H` 汇总入口引入，核心设备和 stream 管理在 `Src/Base/AMReX_GpuDevice.H` / `.cpp`，运行区域开关在 `Src/Base/AMReX_GpuControl.H` / `.cpp`。`AMReX_GpuControl.H` 用条件编译把 CUDA/HIP 的原生 stream 类型统一为 `amrex::gpuStream_t`：HIP 下是 `hipStream_t`，CUDA 下是 `cudaStream_t`（`Src/Base/AMReX_GpuControl.H:80`-`83`）。SYCL 路径则通过 AMReX 自己的 stream wrapper 暴露 `sycl::queue`。

`Gpu::Device` 是设备层的全局管理对象。它保存当前 `device_id`、stream pool、每个 OpenMP 线程当前使用的 stream index、设备属性和外部 stream 栈。公开接口包括：

- `Gpu::Device::Initialize` / `Finalize`：初始化和释放设备资源。
- `Gpu::Device::gpuStream()`：返回当前 AMReX stream，若存在外部 stream override，则返回外部 stream；否则按 OpenMP 线程号从 `gpu_stream_pool[gpu_stream_index[tid]]` 取 stream（`Src/Base/AMReX_GpuDevice.H:85`-`93`）。
- `Gpu::Device::numGpuStreams()`：如果进入 single-stream region 或使用外部 stream，则返回 1，否则返回 `max_gpu_streams`（`Src/Base/AMReX_GpuDevice.H:105`-`110`）。
- `Gpu::Device::streamSynchronize*` 和 `Gpu::Device::synchronize`：同步当前 stream、指定 stream、活跃 streams 或整个 device（`Src/Base/AMReX_GpuDevice.H:133`-`159`）。

### Why

AMReX 需要在同一套高层算法代码中支持 CUDA、HIP、SYCL 和 CPU-only 构建。GPU 抽象层的目的不是隐藏所有后端差异，而是把常见操作统一为：

```cpp
Gpu::gpuStream();
Gpu::htod_memcpy_async(...);
amrex::ParallelFor(...);
The_Arena()->alloc(...);
```

这样 `FabArray`、`ParticleContainer`、FFT、线性求解器等上层模块可以把并行表达为 AMReX kernel launch、AMReX arena 分配和 AMReX 通信协议，而不是直接依赖某个厂商 API。

### How

#### 设备发现与 rank-to-GPU 绑定

`Gpu::Device::Initialize(bool minimal, int a_device_id)` 首先读取 `amrex.max_gpu_streams` 和 `device.verbose`，然后统计 GPU 数量：SYCL 用 `sycl::platform(sycl::gpu_selector_v).get_devices()`，CUDA/HIP 用 `cudaGetDeviceCount` / `hipGetDeviceCount`（`Src/Base/AMReX_GpuDevice.cpp:239`-`273`）。

设备选择逻辑体现了 AMReX 的 1 rank per GPU 假设：

```text
如果 minimal: 使用当前 runtime device
否则如果用户传入 a_device_id: 使用该 id
否则如果只有 1 个 MPI rank 或 1 张 GPU: device_id = 0
否则:
  若每节点 rank 数等于可见 GPU 数: device_id = rank-in-node
  若每处理器 rank 数等于可见 GPU 数: device_id = rank-in-processor
  否则: device_id = global-rank % gpu_device_count
```

对应代码在 `Src/Base/AMReX_GpuDevice.cpp:275`-`302`。随后 AMReX 对 Perlmutter 和 Frontier 等机器有特定映射修正（`Src/Base/AMReX_GpuDevice.cpp:304`-`325`），并在 CUDA/HIP 路径调用 `cudaSetDevice` / `hipSetDevice`（`Src/Base/AMReX_GpuDevice.cpp:328`-`332`）。

初始化末尾会调用 `initialize_gpu(minimal)`，并设置 `num_devices_used = ParallelDescriptor::NProcs()`（`Src/Base/AMReX_GpuDevice.cpp:339`-`341`）。如果 MPI 多进程运行，AMReX 还会通过设备 UUID 统计有多少 ranks 共享同一物理设备，以便 arena 默认大小按共享伙伴数缩放（相关入口见 `Src/Base/AMReX_GpuDevice.cpp:341`-`365`，arena 使用见下文）。

#### Stream pool 与外部 stream

`initialize_gpu` 创建固定数量的 AMReX 管理 streams。HIP 路径调用 `hipStreamCreate`（`Src/Base/AMReX_GpuDevice.cpp:504`-`520`），CUDA 路径调用 `cudaStreamCreate`（`Src/Base/AMReX_GpuDevice.cpp:522`-`549`），SYCL 路径创建 in-order `sycl::queue`（`Src/Base/AMReX_GpuDevice.cpp:551`-`560`）。

`setStreamIndex(int idx)` 把当前 OpenMP 线程对应的 stream index 设置为 `idx % max_gpu_streams`（`Src/Base/AMReX_GpuDevice.cpp:727`-`737`）。这意味着一个 MPI rank 内可以通过多个 AMReX streams 发起并发 GPU work，但这些 streams 都属于当前 rank 的当前 device。

外部 stream 由 `Gpu::setExternalGpuStream` / `ExternalGpuStreamRegion` 管理。CUDA/HIP 路径会尽量检查外部 stream 所属设备是否等于 AMReX 当前 `deviceId()`；SYCL 路径要求外部 queue 使用 AMReX 的 context/device 且必须是 in-order queue（`Src/Base/AMReX_GpuDevice.cpp:768`-`810`）。退出外部 stream region 时，AMReX 默认同步该外部 stream，然后恢复原 AMReX stream index（`Src/Base/AMReX_GpuDevice.cpp:812`-`833`）。

#### Launch/no-sync/single-stream 控制

`AMReX_GpuControl.H` 维护三个重要运行状态：

- `in_launch_region`：是否发 GPU kernel。`Gpu::setLaunchRegion` 只影响宏式 launch；注释明确指出 `amrex::ParallelFor` 不受这个开关影响（`Src/Base/AMReX_GpuControl.H:95`-`118`）。
- `in_single_stream_region`：让 `Gpu::numStreams()` 暂时变为 1（`Src/Base/AMReX_GpuControl.H:148`-`172`）。
- `in_nosync_region`：禁用 MFIter 默认 GPU 同步，显式 `Gpu::streamSynchronize` 和 `Gpu::synchronize` 仍然有效（`Src/Base/AMReX_GpuControl.H:178`-`190`）。

这些状态在 GPU 构建下的默认值是：launch region 开启，graph、single-stream、no-sync region 关闭（`Src/Base/AMReX_GpuControl.cpp:6`-`10`）。

这些开关让上层代码可以在 fused kernel、通信 overlap、CUDA graph 或用户外部 stream 集成时控制同步粒度。

## 2. Kernel Launch 策略

### What

AMReX 的 kernel launch 有两条主线：

1. **Functor/lambda-based launch**：`amrex::ParallelFor`、`ParallelForRNG`、`ParallelReduce` 等模板函数把用户 lambda 包成后端 kernel。
2. **global function launch**：CUDA/HIP 路径通过 `amrex::launch_global` 这个 `AMREX_GPU_GLOBAL` 包装 kernel 调用 lambda；SYCL 路径走 `sycl::queue::submit`。

`AMReX_GpuLaunch.H` 汇总 C/G 后端实现；`AMReX_GpuLaunchFunctsG.H` 是 GPU 路径，`AMReX_GpuLaunchFunctsC.H` 是 CPU fallback；`AMReX_GpuLaunchGlobal.H` 提供 CUDA/HIP global 包装；`AMReX_GpuLaunchMacrosG.nolint.H` 提供宏式 host/device lambda launch。

### Why

AMReX 的数据结构是 box/cell/component 中心化的。用户期望写：

```cpp
amrex::ParallelFor(box, ncomp,
    [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept {
        // cell work
    });
```

而不想手动管理 `blockIdx/threadIdx`、Box 到线性索引的变换、后端差异和最大 launch 尺寸。因此 AMReX 把 box 迭代、执行配置、stream、错误检查都封装在 launch 层。

### How

#### CUDA/HIP global wrapper

`AMReX_GpuLaunchGlobal.H` 定义：

```cpp
template<class L>
AMREX_GPU_GLOBAL void launch_global (L f0) { f0(); }

template<int amrex_launch_bounds_max_threads, class L>
__launch_bounds__(amrex_launch_bounds_max_threads)
AMREX_GPU_GLOBAL void launch_global (L f0) { f0(); }
```

见 `Src/Base/AMReX_GpuLaunchGlobal.H:14`-`25`。这让 AMReX 可以用 `launch_global<<<...>>>(lambda)` 的形式发射带 launch bounds 的 lambda kernel。

#### `ParallelFor` 的线性化

GPU 版 `ParallelFor(BoxND<dim>, L)` 使用 `BoxIndexerND` 把 `icell` 映射回 `IntVect`。执行配置由 `Gpu::makeNExecutionConfigs<MT>` 生成；每个配置对应一次 launch，并使用当前 `Gpu::gpuStream()`（`Src/Base/AMReX_GpuLaunchFunctsG.H:1012`-`1032`）。

核心模式是：

```text
Box -> BoxIndexerND
numPts -> execution configs
kernel:
  icell = MT * blockIdx.x + threadIdx.x + start_idx
  if icell < numPts:
      iv = indexer.intVect(icell)
      call user lambda with (i,j,k[,n])
```

标量 `ParallelFor(n, f)` 也是类似的线性化；`tid = MT*blockIdx.x + threadIdx.x`，然后调用用户 lambda（`Src/Base/AMReX_GpuLaunchFunctsG.H:984`-`1005`）。

#### 宏式 launch 与 CPU fallback

`AMReX_GpuLaunchMacrosG.nolint.H` 的宏检查 `Gpu::inLaunchRegion()`。GPU region 中，它计算 `Gpu::ExecutionConfig` 并用 `AMREX_LAUNCH_KERNEL(..., Gpu::gpuStream(), ...)` 发起 kernel；否则回退为 CPU `for` 循环（`Src/Base/AMReX_GpuLaunchMacrosG.nolint.H:42`-`61`）。同一个文件也支持两个、三个等 fused launch，用 `blockIdx.y` 或 SYCL group 维度区分不同 logical loops（`Src/Base/AMReX_GpuLaunchMacrosG.nolint.H:115`-`147`）。

CPU fallback 的 `AMReX_GpuLaunchFunctsC.H` 直接嵌套循环 box 维度。比如 `ParallelFor(BoxND<dim>, ncomp, f)` 在 component 外层循环，在空间维内层递归/展开循环，并用 `AMREX_PRAGMA_SIMD` 标注最内层（`Src/Base/AMReX_GpuLaunchFunctsC.H:420`-`449`）。

#### `ParallelForRNG` 与 `ParallelReduce`

`ParallelForRNG` 与普通 `ParallelFor` 类似，但为每个 thread 传入随机数 engine。GPU reduce 则走 `AMReX_Reduce.H` / `AMReX_GpuReduce.H`：先在每个 block 内 reduce 到 per-block 结果，再把 per-block 结果做二次 reduce 并拷回 host。

`ReduceOps::eval_mf` 对 MultiFab 的 reduce 使用与 `MFParallelFor` 相同的 `ParForInfo` box metadata：`nblocks = nblocks_per_box * nboxes`，kernel 里由 `iblock / nblocks_per_box` 得到 `ibox`，由剩余 block/thread 得到 cell（`Src/Base/AMReX_Reduce.H:617`-`673`）。最终 `ReduceOps::value` 对所有 stream 的 per-block 数据做二次 GPU reduce，再 `Gpu::streamSynchronize()`（`Src/Base/AMReX_Reduce.H:872`-`942`）。

MPI 层 reduce 不直接操作 GPU 数据；它使用 host 上的最终 reduce 值调用 MPI collectives。`ParallelAllReduce` / `ParallelReduce` 底层 `detail::Reduce` 对 `root == -1` 走 `MPI_Allreduce`，否则走 `MPI_Reduce`（`Src/Base/AMReX_ParallelReduce.H:36`-`50`）。

## 3. 多 GPU 设备分配与内存 arena

### What

AMReX 的多 GPU 设备分配分两层：

- **设备绑定**：`Gpu::Device::Initialize` 把当前 MPI rank 绑定到一个当前 GPU。
- **内存分配**：`Arena` 系统在当前 rank/当前 device 上管理 device、managed、pinned、comms、async 等内存池。

关键 arena 入口在 `Src/Base/AMReX_Arena.H` / `.cpp`：

- `The_Arena()`：主 arena，GPU 构建下默认 device memory，可通过 `amrex.the_arena_is_managed` 变为 managed。
- `The_Device_Arena()`：非 managed device memory arena，可能是 `The_Arena()` 的别名。
- `The_Managed_Arena()`：managed memory arena，可能是 `The_Arena()` 的别名。
- `The_Pinned_Arena()`：pinned host memory arena。
- `The_Comms_Arena()`：MPI 通信缓冲区 arena，取决于 GPU-aware MPI。
- `The_Async_Arena()`：异步安全临时 arena。

### Why

AMReX 的核心对象如 `FArrayBox`、`BaseFab`、`Gpu::DeviceVector`、particle buffers、FFT workspaces 都需要频繁分配大块内存。如果每次直接调用 `cudaMalloc` / `hipMalloc` / `sycl::malloc_device`，成本高且容易碎片化。Arena 层提供缓存、预分配、释放阈值、profiling 和通信内存策略。

### How

#### 默认 arena 初始化

`Arena::Initialize` 在 GPU 构建下把 `the_arena_init_size` 设置为当前设备总显存除以共享同一设备的 rank 数，再取四分之三（`Src/Base/AMReX_Arena.cpp:408`-`420`）。这正是 `Gpu::Device::numDevicePartners()` 的用途：如果多个 MPI ranks 共享一张 GPU，默认 arena 不会每个 rank 都预占整张卡的大部分显存。

主 arena 初始化时：

- 如果 `the_arena_is_managed` 为 true，则 `The_Arena()` 是 managed/preferred arena。
- 否则 GPU 构建下 `The_Arena()` 是 device memory arena。

见 `Src/Base/AMReX_Arena.cpp:449`-`475`。

`The_Device_Arena()` 如果主 arena 已经是 device memory，就直接别名到 `The_Arena()`；否则新建 device `CArena`（`Src/Base/AMReX_Arena.cpp:485`-`495`）。`The_Managed_Arena()` 同理，如果主 arena 已经是 managed 就别名，否则单独新建（`Src/Base/AMReX_Arena.cpp:500`-`509`）。

通信 arena 取决于 MPI 是否 GPU-aware：如果 `ParallelDescriptor::UseGpuAwareMpi()` 为真，`The_Comms_Arena()` 使用 device memory；否则使用 pinned host memory（`Src/Base/AMReX_Arena.cpp:525`-`541`）。这直接影响 `FabArray` ghost exchange、ParallelCopy 和 particle communication 的 buffer 位置。

#### `The_Device_Arena()` 机制

`The_Device_Arena()` 等入口只是返回当前全局 arena 指针，未初始化时返回 `The_Null_Arena()`（`Src/Base/AMReX_Arena.cpp:805`-`870`）。这些 arena 是进程/rank 级别对象，因此在默认 1 rank per GPU 模型中也是当前 GPU 的 device allocator。

`AMReX_GpuAllocators.H` 把 arena 包装成 STL/PODVector allocator。`DeviceArenaWrapper::arena()` 返回 `The_Device_Arena()`，`PinnedArenaWrapper::arena()` 返回 `The_Pinned_Arena()`，`ManagedArenaWrapper::arena()` 返回 `The_Managed_Arena()`（`Src/Base/AMReX_GpuAllocators.H:72`-`97`）。`Gpu::DeviceVector<T>` 默认使用 `ArenaAllocator<T>`，即 `The_Arena()`；`Gpu::NonManagedDeviceVector<T>` 使用 `The_Device_Arena()`；`Gpu::PinnedVector<T>` 使用 pinned arena（`Src/Base/AMReX_GpuContainers.H:20`-`58`）。

```text
Gpu::DeviceVector<T>          -> The_Arena()
Gpu::NonManagedDeviceVector<T> -> The_Device_Arena()
Gpu::ManagedVector<T>         -> The_Managed_Arena()
Gpu::PinnedVector<T>          -> The_Pinned_Arena()
通信 buffer                    -> The_Comms_Arena()
```

## 4. MultiFab / FabArray GPU 并行

### What

`FabArrayBase` 把 `BoxArray` 和 `DistributionMapping` 组合成本 rank 的本地数据视图。`FabArray<FAB>` 只为 `indexArray` 中的本地 boxes 创建/持有 `FAB` 对象。`MultiFab` 是 `FabArray<FArrayBox>` 的常用实数数组特化。

MultiFab 级 GPU 并行入口是 `AMReX_MFParallelFor.H`，GPU 实现在 `AMReX_MFParallelForG.H`，CPU fallback 在 `AMReX_MFParallelForC.H`。

### Why

如果用户手写：

```cpp
for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
    auto const& bx = mfi.validbox();
    auto arr = mf.array(mfi);
    ParallelFor(bx, ...);
}
```

会产生每个 local box/tile 一次 kernel launch。对于小 boxes，这会带来明显 launch overhead。AMReX 的 `ParallelFor(mf, ...)` 可以把多个本地 boxes 融合成一次或少量 kernel launch，提高 GPU 利用率。

### How

#### 本地 box 选择

`FabArrayBase::define` 保存 `boxarray` 和 `distributionMap`，然后调用：

```cpp
indexArray = distributionMap.getIndexArray();
ownership = distributionMap.getOwnerShip();
```

见 `Src/Base/AMReX_FabArrayBase.cpp:183`-`204`。`DistributionMapping::getIndexArray()` 遍历全局 `m_pmap`，把 `ParallelDescriptor::sameTeam(rank)` 的 box index 加入本地 index array；未使用 team 时，注释说明这等价于 `distributionMap[i] == myProc`（`Src/Base/AMReX_DistributionMapping.cpp:1902`-`1917`）。

这说明 MultiFab 的 GPU 并行对象是 **本 rank 已拥有的 boxes**，而不是跨 ranks 或跨 devices 的全局 boxes。

#### Fused MultiFab kernel

`AMReX_MFParallelForG.H` 的核心逻辑：

- 读取 `mf.IndexArray()` 得到本地 box 数 `nboxes`。
- 如果 `nboxes == 1`，退化为普通 `ParallelFor(box, ...)`（`Src/Base/AMReX_MFParallelForG.H:62`-`72`）。
- 如果 `nboxes > 1`，从 `mf.getParForInfo(nghost)` 获取设备端 `BoxIndexer` 数组，并计算 `nblocks = nblocks_per_box * nboxes`（`Src/Base/AMReX_MFParallelForG.H:73`-`79`）。
- CUDA/HIP 用 `amrex::launch_global<MT><<<nblocks, MT, 0, Gpu::gpuStream()>>>`，SYCL 用 `amrex::launch<MT>(nblocks, Gpu::gpuStream(), ...)`（`Src/Base/AMReX_MFParallelForG.H:80`-`98`）。
- kernel 内用 `ibox = blockIdx.x / nblocks_per_box` 找本地 box，用 `icell` 遍历该 box 的 cells，再调用用户 lambda（`Src/Base/AMReX_MFParallelForG.H:99`-`104`）。

```text
本 rank 的 MultiFab
  indexArray = [global box ids owned by rank]
  ParForInfo = device BoxIndexer[] for grown/tiled boxes

fused kernel grid:
  blockIdx.x range = nboxes * nblocks_per_box

kernel:
  ibox  = blockIdx.x / nblocks_per_box
  icell = (blockIdx.x % nblocks_per_box) * MT + threadIdx.x
  (i,j,k) = BoxIndexer[ibox](icell)
  f(ibox, i, j, k[, n])
```

注意 `ibox` 是本地 fused kernel 中的 box ordinal，不是全局 box id。用户若需要访问 `MultiFab` 数据，通常在捕获中准备本地 FAB array 或使用 AMReX 提供的 array helpers。

## 5. Domain Decomposition 与 DistributionMapping

### What

`DistributionMapping` 是 AMReX 把 boxes 分配给 MPI ranks 的核心结构。它保存 `m_pmap`，即 `box index -> rank` 映射，并支持 RoundRobin、Knapsack、SFC/RRSFC 等构造策略。GPU 多卡并行本质上依赖这个映射：一个 box 被分到哪个 MPI rank，就由哪个 rank 的当前 GPU 处理。

### Why

AMR 的负载来自空间 boxes、物理操作、EB/particle 复杂度和网格层级。AMReX 把负载平衡问题放在 MPI rank 层解决，使每个 rank 的 GPU 工作量大体均衡。这样可以沿用成熟的 MPI 通信模式，并避免单进程多 GPU 的复杂数据一致性问题。

### How

#### RoundRobin

`DistributionMapping::RoundRobinDoIt` 使用 `ParallelContext::NProcsSub()` 得到参与 communicator 的 rank 数，然后按 round-robin 把 box 映射到 local rank，再通过 `ParallelContext::local_to_global_rank` 转成全局 rank（`Src/Base/AMReX_DistributionMapping.cpp:370`-`452`）。

#### SFC

`SFCProcessorMapDoIt` 使用 box 的小端点生成 Morton/SFC token，排序后按权重切成 team buckets，再映射到 ranks（`Src/Base/AMReX_DistributionMapping.cpp:1273`-`1332`，`1391`-`1406`）。这适合保留空间局部性，减少 ghost exchange 的跨 rank 表面积。

#### MPI + GPU 共存

`ParallelDescriptor` / `ParallelContext` 管理 MPI communicator、rank 编号和 sub-communicator rank 映射。`DistributionMapping` 使用 `ParallelContext::NProcsSub()` 和 `local_to_global_rank`，因此可以在子 communicator 中构造局部分布，同时最终 `m_pmap` 仍是全局 rank 编号。

默认多 GPU 使用方式是每张 GPU 一个 MPI rank：

```bash
mpirun -n <num_gpus> ./amrex_app inputs ...
```

AMReX 在 `Gpu::Device::Initialize` 中把每个 rank 映射到一个当前 device；`DistributionMapping` 把 boxes 映射到 ranks；`FabArray` 只创建本 rank boxes 的 Fabs；`ParallelFor` 在本 rank 当前 device 上执行。

```text
BoxArray:
  box 0, box 1, box 2, box 3, ...

DistributionMapping:
  box 0 -> rank 0 -> GPU 0
  box 1 -> rank 1 -> GPU 1
  box 2 -> rank 0 -> GPU 0
  box 3 -> rank 2 -> GPU 2

rank 0 FabArray:
  IndexArray = [0, 2]
  kernels run on rank 0 current GPU
```

## 6. GPU 内存与数据移动

### What

AMReX 提供三类常用 GPU 数据移动接口：

- arena-backed containers：`Gpu::DeviceVector`、`Gpu::PinnedVector`、`Gpu::ManagedVector`。
- raw async memcpy wrappers：`Gpu::htod_memcpy_async`、`dtoh_memcpy_async`、`dtod_memcpy_async`。
- lifetime-safe temporary wrapper：`Gpu::AsyncArray`。

### Why

GPU 数据移动必须和 stream 顺序、host pinned memory、异步释放、MPI buffer 位置一致。AMReX 用统一接口把这些约束内聚到 `Gpu` 和 `Arena` 层，上层代码只需要决定数据语义：host-to-device、device-to-host、device-to-device、通信 buffer 或临时数组。

### How

#### Async copy wrappers

`Gpu::htod_memcpy_async` 在 SYCL 路径用当前 queue 提交 `memcpy`，CUDA/HIP 路径用 `cudaMemcpyAsync` / `hipMemcpyAsync` 并传入 `Gpu::gpuStream()`（`Src/Base/AMReX_GpuDevice.H:421`-`431`）。`dtoh_memcpy_async` 和 `dtod_memcpy_async` 同理（`Src/Base/AMReX_GpuDevice.H:434`-`459`）。

`Gpu::copyAsync` 是 iterator 级别包装，要求 trivially copyable 且容器连续存储。例如 H2D 版本最终调用 `htod_memcpy_async(&(*result), &(*begin), size*sizeof(value_type))`（`Src/Base/AMReX_GpuContainers.H:227`-`240`），D2H 和 D2D 版本分别见 `Src/Base/AMReX_GpuContainers.H:261`-`305`。

#### AsyncArray

`Gpu::AsyncArray<T>` 用 pinned host memory 保存 host copy，并在 GPU launch region 中分配 device copy、异步 H2D（`Src/Base/AMReX_GpuAsyncArray.H:32`-`43`）。析构时，如果 GPU region 中存在 device data，CUDA 用 `cudaLaunchHostFunc`、HIP 用 `hipStreamAddCallback`、SYCL 用 `host_task` 延迟释放 host/device 内存，保证释放发生在 stream 上前序 work 完成之后（`Src/Base/AMReX_GpuAsyncArray.H:71`-`103`）。

#### FabArray copy 与通信数据移动

`FabArray::FillBoundary` 和 `ParallelCopy` 的 GPU-aware 路径会先用 GPU kernel pack send buffer，再用 MPI 发送；接收完成后用 GPU kernel unpack 到目标 FAB。通信 buffer 来自 `The_Comms_Arena()`，如果 MPI 不是 GPU-aware，`The_Comms_Arena()` 是 pinned host memory，AMReX 必要时执行 D2H/H2D staging。

`FabArrayCommI.H` 中 `FillBoundary_nowait` 的 MPI 路径：

1. `PostRcvs` 先贴接收（`Src/Base/AMReX_FabArrayCommI.H:112`-`120`）。
2. `PrepareSendBuffers` 分配发送 buffer（`Src/Base/AMReX_FabArrayCommI.H:133`-`136`）。
3. GPU region 中调用 `pack_send_buffer_gpu`（`Src/Base/AMReX_FabArrayCommI.H:138`-`149`）。
4. `PostSnds` 发 MPI send（`Src/Base/AMReX_FabArrayCommI.H:157`-`158`）。
5. 本地 copy/add 与通信重叠执行（`Src/Base/AMReX_FabArrayCommI.H:163`-`170`）。

`FillBoundary_finish` 等待 receives，然后 GPU unpack（`Src/Base/AMReX_FabArrayCommI.H:219`-`285`）。`ParallelCopy_nowait/finish` 使用同样模式：GPU pack、本地 GPU copy、MPI wait、GPU unpack（`Src/Base/AMReX_FabArrayCommI.H:581`-`650`，`669`-`735`）。

## 7. GPU Reduce 与通信

### What

AMReX 的 reduce 分两阶段：

1. **rank 内 GPU reduce**：在当前 GPU 上把 cells/particles/local arrays reduce 成 host 上的标量或 tuple。
2. **rank 间 MPI reduce**：用 `ParallelAllReduce` / `ParallelReduce` 对 host 标量执行 MPI collective。

### Why

MPI 标准 collective 通常面向 host buffer；即使某些 MPI 支持 GPU-aware collectives，AMReX 的通用 reduce 接口仍需要跨 CUDA/HIP/SYCL/CPU 保持一致。因此 AMReX 先把 GPU 局部结果收敛并同步到 host，再走 MPI。

### How

`AMReX_GpuReduce.H` 提供 warp/block/device reduce primitives。CUDA/HIP 路径优先使用 warp shuffle、CUB 或 rocPRIM block reduce；SYCL 路径使用 local memory 和 group primitives。上层 `ReduceOps` 的 `parallel_update` 调用 `Gpu::blockReduceSum/Min/Max` 等接口。

MultiFab reduce 的 kernel 复用 `ParForInfo`，一次 kernel 覆盖所有本地 boxes；每个 block 写一个 `ReduceTuple` 到 `ReduceData` 的 device buffer（`Src/Base/AMReX_Reduce.H:617`-`673`）。`ReduceOps::value` 再发一个单 block reduce kernel 汇总所有 stream 的 per-block 结果，并同步 stream（`Src/Base/AMReX_Reduce.H:872`-`942`）。

MPI reduce 入口在 `AMReX_ParallelReduce.H`。`detail::Reduce` 对 `root == -1` 调用 `MPI_Allreduce(MPI_IN_PLACE, ...)`，否则调用 `MPI_Reduce`（`Src/Base/AMReX_ParallelReduce.H:36`-`50`）。`ParallelAllReduce::Max/Min/Sum` 等只是选择不同 `ReduceOp`（`Src/Base/AMReX_ParallelReduce.H:318`-`358`）。

```text
GPU cells on rank r
  -> per-block reduce on GPU
  -> final local reduce on GPU
  -> copy/sync to host scalar
  -> MPI_Allreduce across ranks
  -> global scalar on each rank
```

## 8. FFT on GPUs

### What

AMReX FFT 模块使用厂商库：

- CUDA：cuFFT
- HIP：rocFFT
- SYCL：oneMKL DFT
- CPU：FFTW

分布式 FFT 仍然依赖 `BoxArray`、`DistributionMapping` 和 MPI 数据重排。GPU 执行阶段使用当前 `Gpu::gpuStream()`，临时 workspace 来自 `The_Arena()`。

### Why

FFT 的核心数值 kernel 已由厂商库高度优化。AMReX 主要负责把 AMR/MultiFab 数据整理成适合 FFT 的 slab/pencil 布局、处理 real/complex 存储、跨 MPI rank 做 transpose/copy，并把执行绑定到 AMReX 当前 stream 和 arena。

### How

`AMReX_FFT_Helper.H` 根据后端包含 cuFFT/rocFFT/oneMKL 头，并定义 `Plan<T>` 的 `VendorPlan` 类型（`Src/FFT/AMReX_FFT_Helper.H:22`-`37`，`195`-`216`）。CUDA 执行时调用 `cufftSetStream(plan, Gpu::gpuStream())`，为 workspace 从 `The_Arena()` 分配内存，执行后同步并释放（`Src/FFT/AMReX_FFT_Helper.H:788`-`812`）。HIP 的 `hip_execute` 为 rocFFT 设置 work buffer 和 AMReX stream，然后执行并同步（`Src/FFT/AMReX_FFT.cpp:108`-`125`）。

分布式布局方面，`R2C::make_layout_from_local_domain` 用 `MPI_Allgather` 收集每个 rank 的 local box，过滤空 box，并构造 `BoxArray` 与 `DistributionMapping`（`Src/FFT/AMReX_FFT_R2C.H:758`-`783`）。自动 slab/pencil 策略会依据最短边和 rank 数选择 decomposition；随后用 `amrex::decompose` 生成 real/spectral layouts，并用 `detail::make_iota_distromap` 映射到 ranks（`Src/FFT/AMReX_FFT_R2C.H:533`-`581`，`Src/FFT/AMReX_FFT.cpp:98`-`105`）。

## 9. Particle 方法 on GPUs

### What

Particle 模块把粒子按 AMR level、grid id 和 tile id 组织：

```cpp
using ParticleLevel = std::map<std::pair<int, int>, ParticleTileType>;
```

见 `Src/Particle/AMReX_ParticleContainer.H:187`-`205`。`ParticleTileType` 内部支持 AoS/SoA/运行时 SoA；SoA 数组和通信 buffers 使用 `Gpu::DeviceVector` 等 AMReX GPU containers。

### Why

粒子算法需要兼顾：

- 按网格/ tile 与 field data 局部性匹配。
- 在 GPU 上高效遍历、sort、deposit、interpolate。
- 粒子跨 box/rank 移动后重新归属。
- ghost/neighbor particles 需要通信和本地复制。

因此 particle 容器沿用 AMReX 的 `BoxArray`/`DistributionMapping`/`MFIter` 层级，但 tile 内数据布局偏向 GPU-friendly SoA。

### How

#### 与 DistributionMapping 的关系

`ParticleContainer` 构造参数包括 `Geometry`、`DistributionMapping` 和 `BoxArray`，文档注释明确 `dmap` 描述 boxes 如何分布到 MPI tasks（`Src/Particle/AMReX_ParticleContainer.H:228`-`248`）。粒子容器有 `m_dummy_mf[level]`，用于借助 `MFIter` 遍历本 rank 的 grids/tiles；`ParIter` 继承/包装 `MFIter`，并跳过空 particle tile（`Src/Particle/AMReX_ParIter.H:173`-`208`）。

#### Redistribute

`Redistribute` 把粒子按当前位置重新放回正确 level/grid/tile。如果 `local == 0`，粒子可能发往任意 rank；如果 `local > 0`，AMReX 可以利用最大移动距离做邻居通信优化（`Src/Particle/AMReX_ParticleContainer.H:477`-`514`）。GPU 版本声明为 `RedistributeGPU`（`Src/Particle/AMReX_ParticleContainer.H:1283`-`1288`），实际实现会构造 copy plan、pack particles、通信、unpack 到目标 tile。

#### Sort 与 deposition

`SortParticlesForDeposition` 按 cell/node/bin 重新排序 tile 内粒子，使内存相邻粒子更可能落在相邻 cells，从而改善 GPU deposition 的访存局部性（`Src/Particle/AMReX_ParticleContainer.H:531`-`545`）。`SparseBins` 和 `DenseBins` 使用 `Gpu::DeviceVector` 存储 bins、offsets、permutation，并通过 `Gpu::copyAsync` 把 host 端 bin metadata 传到 device（`Src/Particle/AMReX_SparseBins.H:126`-`170`）。

#### GPU neighbor particles

`AMReX_NeighborParticlesGPUImpl.H` 展示了典型 GPU-aware particle communication：

- 可选择把 send/recv buffer arena 设置为 `The_Comms_Arena()`（`Src/Particle/AMReX_NeighborParticlesGPUImpl.H:266`-`269`）。
- 先在 GPU 上 `packBuffer`。
- 如果 `ParallelDescriptor::UseGpuAwareMpi()`，直接用 device/comms buffer 通信，然后 GPU unpack local 和 remote particles（`Src/Particle/AMReX_NeighborParticlesGPUImpl.H:271`-`279`）。
- 如果不是 GPU-aware MPI，则同步 GPU，把 send buffer staging 到 pinned host buffer，MPI 通信完成后再 H2D 到 device receive buffer 并 unpack（`Src/Particle/AMReX_NeighborParticlesGPUImpl.H:280`-`302`）。

这和 `FabArray` ghost exchange 的通信策略一致。

## 10. 总体架构图与执行路径

### What

AMReX 的多 GPU strategy 可以概括为：

```text
MPI communicator
  |
  +-- rank 0
  |     +-- current GPU device selected by Gpu::Device::Initialize
  |     +-- AMReX stream pool
  |     +-- The_Arena / The_Device_Arena / The_Comms_Arena
  |     +-- FabArray local Fabs from DistributionMapping::getIndexArray()
  |     +-- Particle tiles for local grids
  |
  +-- rank 1
  |     +-- current GPU device
  |     +-- local Fabs / particles / FFT subdomain
  |
  +-- ...
```

AMReX 不把单个 `ParallelFor(mf, ...)` 的 boxes 自动拆到多个 devices。跨 device 并行来自多个 MPI ranks 各自在自己的 current device 上执行同一段代码。

### Why

这种设计在 HPC 上有几个实际优势：

- MPI rank 是清晰的 ownership 边界；`DistributionMapping` 已经能做负载均衡。
- GPU 内存 ownership 与 rank ownership 一致，避免单进程多设备指针、peer access 和同步复杂性。
- Ghost cell exchange、ParallelCopy、particle redistribute 可以复用 MPI 通信图。
- 每个 rank 内保留多 stream 能力，用于 overlap 和高级场景，但不改变 owner 模型。

### How：一次典型 MultiFab 操作

```text
1. 用户构造 BoxArray ba 和 DistributionMapping dm

2. MultiFab mf(ba, dm, ncomp, ngrow)
   FabArrayBase::define:
     boxarray = ba
     distributionMap = dm
     indexArray = dm.getIndexArray()

3. 当前 rank 初始化 GPU
   Gpu::Device::Initialize:
     device_id = rank-in-node / rank % visible-gpus / user override
     create stream pool
   Arena::Initialize:
     create device/pinned/comms arenas for this rank/device

4. 用户调用 ParallelFor(mf, ...)
   AMReX_MFParallelForG:
     nboxes = mf.IndexArray().size()
     build/get device BoxIndexer[]
     launch fused kernel on Gpu::gpuStream()

5. 需要 ghost cells
   mf.FillBoundary_nowait:
     PostRcvs
     pack send buffers on GPU
     PostSnds
     local copy/add on GPU
   mf.FillBoundary_finish:
     MPI Waitall
     unpack recv buffers on GPU
```

### Stream 并发边界

AMReX 的 stream pool 是 rank-local、device-local 的。`Gpu::Device::numGpuStreams()` 返回当前可用 stream 数；`SingleStreamRegion` 和 external stream 会把可见 stream 数收缩到 1（`Src/Base/AMReX_GpuDevice.H:105`-`110`）。`streamSynchronizeActive()` 在 single stream region 只同步当前 stream，否则同步所有 AMReX streams（`Src/Base/AMReX_GpuDevice.cpp:907`-`917`）。

这意味着 stream 并发适合：

- rank 内多个独立 GPU kernels 的 overlap；
- pack/unpack 与本地计算的 overlap；
- CUDA graph /外部库 stream 集成；
- 减少不必要的 MFIter 同步。

它不等价于多 GPU 调度。多 GPU 调度仍来自多个 MPI ranks。

## 11. 开发者检查清单

修改 AMReX GPU 相关代码时，建议按以下路径验证理解：

1. 先确定 ownership：这个数据是全局 box、rank-local box、tile 还是 particle buffer？
2. 如果涉及跨 rank 数据，检查 `DistributionMapping`、`IndexArray()`、`OwnerShip()` 是否符合预期。
3. 如果分配内存，确认应使用 `The_Arena()`、`The_Device_Arena()`、`The_Pinned_Arena()` 还是 `The_Comms_Arena()`。
4. 如果涉及 MPI，确认 GPU-aware MPI 和 non-GPU-aware staging 两条路径都正确。
5. 如果发 kernel，确认 lambda 可以在 CUDA/HIP/SYCL 下编译，且没有捕获 host-only 对象。
6. 如果使用多 stream 或 no-sync region，明确谁负责最终同步。
7. 如果做 reduce，区分 rank-local GPU reduce 和 MPI allreduce。

## 12. 关键源码索引

- GPU 抽象与控制：
  - `Src/Base/AMReX_Gpu.H`
  - `Src/Base/AMReX_GpuDevice.H`
  - `Src/Base/AMReX_GpuDevice.cpp`
  - `Src/Base/AMReX_GpuControl.H`
  - `Src/Base/AMReX_GpuControl.cpp`
- Kernel launch：
  - `Src/Base/AMReX_GpuLaunch.H`
  - `Src/Base/AMReX_GpuLaunchFunctsG.H`
  - `Src/Base/AMReX_GpuLaunchFunctsC.H`
  - `Src/Base/AMReX_GpuLaunchGlobal.H`
  - `Src/Base/AMReX_GpuLaunchMacrosG.nolint.H`
- Memory：
  - `Src/Base/AMReX_Arena.H`
  - `Src/Base/AMReX_Arena.cpp`
  - `Src/Base/AMReX_GpuAllocators.H`
  - `Src/Base/AMReX_GpuContainers.H`
  - `Src/Base/AMReX_GpuAsyncArray.H`
- MultiFab/FabArray：
  - `Src/Base/AMReX_FabArray.H`
  - `Src/Base/AMReX_FabArrayBase.H`
  - `Src/Base/AMReX_FabArrayBase.cpp`
  - `Src/Base/AMReX_MFParallelFor.H`
  - `Src/Base/AMReX_MFParallelForG.H`
  - `Src/Base/AMReX_FabArrayCommI.H`
- Distribution/MPI：
  - `Src/Base/AMReX_DistributionMapping.H`
  - `Src/Base/AMReX_DistributionMapping.cpp`
  - `Src/Base/AMReX_ParallelDescriptor.H`
  - `Src/Base/AMReX_ParallelDescriptor.cpp`
  - `Src/Base/AMReX_ParallelContext.H`
  - `Src/Base/AMReX_ParallelContext.cpp`
- Reduce：
  - `Src/Base/AMReX_Reduce.H`
  - `Src/Base/AMReX_GpuReduce.H`
  - `Src/Base/AMReX_ParallelReduce.H`
- FFT：
  - `Src/FFT/AMReX_FFT.H`
  - `Src/FFT/AMReX_FFT.cpp`
  - `Src/FFT/AMReX_FFT_Helper.H`
  - `Src/FFT/AMReX_FFT_R2C.H`
- Particles：
  - `Src/Particle/AMReX_ParticleContainer.H`
  - `Src/Particle/AMReX_ParticleContainerI.H`
  - `Src/Particle/AMReX_ParIter.H`
  - `Src/Particle/AMReX_ParticleTile.H`
  - `Src/Particle/AMReX_NeighborParticlesGPUImpl.H`
