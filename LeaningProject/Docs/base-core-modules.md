# AMReX Src/Base 核心模块笔记

本文整合 `Src/Base/_Base_Notes` 下所有笔记，按主题归并冗余内容，形成单一参考文档。

---

## 目录

1. [GPU 宏与限定符](#1-gpu-宏与限定符)
2. [Array 视图基础设施](#2-array-视图基础设施)
3. [ParallelFor 调用链](#3-parallelfor-调用链)
4. [规约 (Reduce) 框架](#4-规约-reduce-框架)
5. [GPU Atomic 原子操作](#5-gpu-atomic-原子操作)

---

## 1. GPU 宏与限定符

### 1.1 `AMREX_GPU_HOST_DEVICE`

定义于 [`AMReX_GpuQualifiers.H`](../AMReX_GpuQualifiers.H)。

**作用：** 声明函数可同时在 CPU 和 GPU 端调用。

| 编译环境 | 展开 | 说明 |
|---------|------|------|
| CUDA/HIP (非 SYCL) | `__host__ __device__` | 双端可调用 |
| 纯 CPU | 空宏 | 无额外修饰 |

**使用方式：**

```cpp
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real square(Real x) noexcept { return x * x; }
```

**典型场景：**
- `Array4` / `ArrayND` 的索引访问函数
- 小型数学工具函数
- `IntVect`、`Dim3` 等轻量类的成员

**注意事项：**
- 函数体需保持轻量，避免 `std::cout`、异常/RTTI、host-only 库调用
- 函数需同时通过 host 和 device 编译

### 1.2 其他常用限定符

- `AMREX_GPU_DEVICE`：仅 device 端可用
- `AMREX_FORCE_INLINE`：强制内联
- `AMREX_GPU_GLOBAL`：全局 kernel 函数（等同于 `__global__`）

---

## 2. Array 视图基础设施

### 2.1 概念分层

```text
BaseFab / FArrayBox / MultiFab     ← 拥有数据的容器
        │
        │ 提供底层连续内存首地址
        v
ArrayND<T, N, last_dim_component>   ← 通用 N 维非 owning 视图
        │
        │ 别名
        v
Array4<T> = ArrayND<T, 4, true>     ← AMReX 最常见特化
```

**核心原则：** `Array4` / `ArrayND` **不拥有内存**，只是把一段已存在的连续内存解释成多维索引访问形式。

### 2.2 `ArrayND<T, N, last_dim_component>` 模板参数

| 参数 | 含义 |
|------|------|
| `T` | 元素类型（如 `Real`、`int`、`const Real`） |
| `N` | 维数 |
| `last_dim_component` | `false`：普通 N 维数组；`true`：最后一维是 component 维 |

```cpp
// 普通 3 维数组: (i,j,k)
ArrayND<Real, 3, false>

// 空间 3 维 + component 1 维: (i,j,k,n)
ArrayND<Real, 4, true>   // 即 Array4<Real>
```

### 2.3 内部数据结构

```cpp
T* p;          // 数据首地址
stride[];      // 各维步长
begin[];       // 各维起始下标（包含式）
end[];         // 各维结束下标（排除式）
```

### 2.4 内存布局（Fortran 风格 column-major）

**`i` 最快变化 → `j` 次之 → `k` 最慢 → `n` (component) 最慢。**

对一个 `nx=4, ny=3, nz=2` 的 Box：
- 先存所有 `(i,j,k,0)` 的空间点
- 再存所有 `(i,j,k,1)`
- 依此类推

**Stride 公式：**
```text
stride[0] = nx
stride[1] = nx * ny
stride[2] = nx * ny * nz
```

**索引到偏移的换算（Array4）：**
```text
offset = (i - ilo)
       + (j - jlo) * nx
       + (k - klo) * nx * ny
       + n         * nx * ny * nz

address = p + offset
```

### 2.5 `Array4` 构造来源

通常不手写构造，由容器生成：

```cpp
// BaseFab
fab.array()          → Array4<T>
fab.const_array()    → Array4<T const>

// FabArray / MultiFab
mf.array(mfi)        → Array4<T>
mf.const_array(mfi)  → Array4<T const>
```

**`Dim3` 构造（最常见路径）：**
```cpp
Array4(T* p, Dim3 const& begin, Dim3 const& end, int ncomp)
```

**组件切片构造：**
```cpp
Array4<T> sub(arr, start_comp);           // 从 start_comp 开始
Array4<T> sub(arr, start_comp, num_comp); // 取 num_comp 个分量
```

### 2.6 访问接口

```cpp
// 单分量访问（默认 n=0）
arr(i, j, k)

// 指定 component
arr(i, j, k, n)

// 指针访问
arr.ptr(i, j, k, n)

// 边界查询
arr.contains(i, j, k)
arr.contains(i, j, k, n)
```

### 2.7 CPU vs GPU

`Array4` 的类型本身不区分 CPU/GPU。区别在于 `p` 指向的内存：
- 指向 host 可访问内存 → CPU 上访问
- 指向 device 可访问内存 → GPU kernel 中访问
- Unified memory → 两边均可

### 2.8 常见误区

| 误区 | 正解 |
|------|------|
| `Array4` 是容器 | 它不分配/释放内存，只是 view |
| `arr(i,j,k)` 默认访问所有分量 | 只访问 `n=0` |
| `end` 是闭区间 | 内部是半开区间 `[begin, end)` |
| Component 是第一维 | Component 是最后一维（最慢维） |

---

## 3. ParallelFor 调用链

### 3.1 用户入口

```cpp
// 最常用
ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
    arr(i,j,k) = ...;
});

// 带 component
ParallelFor(box, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept {
    ...
});

// 一维 index 空间
ParallelFor(n, [=] AMREX_GPU_DEVICE (int i) noexcept { ... });
```

### 3.2 CPU 路径

```text
ParallelFor(box, lambda)
  → ParallelFor_impND
  → 递归展开 dim 重循环（i, j, k）
  → 最内层调 lambda(i, j, k)
```

在 1D/2D/3D 特化中会加 `AMREX_PRAGMA_SIMD`。

### 3.3 GPU 完整调用链

```text
ParallelFor(box, user_lambda)
  │
  ▼
ParallelFor<AMREX_GPU_MAX_THREADS>(Gpu::KernelInfo{}, box, user_lambda)
  │  补默认线程块大小和 KernelInfo
  ▼
ParallelFor(Gpu::KernelInfo, box, user_lambda) [GPU 实现]
  │  - 空 box 直接返回
  │  - 构造 BoxIndexerND 线性索引器
  │  - 生成 execution config 片段
  ▼
AMREX_LAUNCH_KERNEL(...)
  │  CUDA: launch_global<<<grid, block, shared, stream>>>(...)
  │  HIP:  hipLaunchKernelGGL(launch_global, ...)
  ▼
launch_global (__global__ kernel)
  │  执行外层 launch lambda
  ▼
线程计算 icell = MT * blockIdx.x + threadIdx.x + start_idx
BoxIndexerND::intVect(icell) → (i, j, k)
  ▼
detail::call_f_intvect_handler(user_lambda, iv)
  │  把 IntVect 展开为 (i, j, k) 参数
  ▼
user_lambda(i, j, k) 被执行
```

### 3.4 线性化映射

GPU 路径的关键：把 `Box` 的三维空间压成一维 `icell` 空间。

**3D 情况（Box 尺寸 `nx, ny, nz`）：**
```text
icell = (i - ilo)
      + (j - jlo) * nx
      + (k - klo) * nx * ny
```

**反解（icell → i,j,k）：**
```text
k  = icell / (nx * ny)  + klo
r1 = icell % (nx * ny)
j  = r1 / nx            + jlo
i  = r1 % nx            + ilo
```

与 `Array4` 的空间偏移公式完全一致（Fortran 风格：`i` 最快，`k` 最慢）。

### 3.5 核心实现文件

| 文件 | 职责 |
|------|------|
| `AMReX_GpuLaunch.H` | 总入口，按后端选择实现 |
| `AMReX_GpuLaunchFunctsG.H` | GPU 路径实现（CUDA/HIP/SYCL） |
| `AMReX_GpuLaunchFunctsC.H` | CPU 路径实现（递归循环） |
| `AMReX_Box.H` | `BoxIndexerND` 线性索引器 |
| `AMReX_TypeTraits.H` | `MaybeDeviceRunnable` trait |

---

## 4. 规约 (Reduce) 框架

### 4.1 核心直觉

**规约 = "返回值版 ParallelFor"。**

- `ParallelFor`：每个点执行一次，副作用写入外部数组
- `Reduce`：每个点执行一次，返回局部值，由 AMReX 合并为最终结果

### 4.2 对象分工

```text
用户接口
  → Reduce::Sum / Min / Max / MinMax / AnyOf
  → Reducer<Ops, Ts...>
  → ParReduce(...)

核心调度层
  → ReduceOps<Ops...>        ← "在哪个空间上规约，如何启动"
  → ReduceData<Ts...>        ← "结果存在哪，最后怎么取"
  → ReduceOpSum/Min/Max/...  ← "怎么合并"（初值 + 合并规则）

底层后端
  → Gpu::blockReduceSum/Min/Max  ← block 内规约
  → Gpu::deviceReduceSum/Min/Max ← block 结果写回目标
  → Gpu::Atomic::*               ← 多 block 间原子合并
```

### 4.3 `ReduceOp` 三要素

以 `ReduceOpSum` 为例：

| 要素 | 函数 | 含义 |
|------|------|------|
| 初值 | `init(t)` | `sum` 初始化为 `0` |
| 局部合并 | `local_update(d, s)` | 线程内 `d += s` |
| 并行合并 | `parallel_update(d, s)` | GPU block 内并行规约 |

其他 `ReduceOp`：
- `ReduceOpMin`：初值 `+inf`，规则 `d = min(d, s)`
- `ReduceOpMax`：初值 `-inf`，规则 `d = max(d, s)`
- `ReduceOpLogicalAnd`：初值 `1`，规则 `d = d && s`
- `ReduceOpLogicalOr`：初值 `0`，规则 `d = d || s`

### 4.4 常见调用模式

#### 模式 1：一维 index 空间

```cpp
auto s = Reduce::Sum<Real>(n,
    [=] AMREX_GPU_DEVICE (int i) noexcept -> Real {
        return data[i];
    });
```

#### 模式 2：Reducer（Box + 多操作）

```cpp
Reducer<ReduceOpSum, ReduceOpMax, Real> reducer;

reducer.eval(box,
    [=] AMREX_GPU_DEVICE (int i, int j, int k)
    noexcept -> GpuTuple<Real, Real> {
        return { arr(i,j,k), arr(i,j,k) };
    });

auto r = reducer.getResult();
Real sum = get<0>(r);
Real max = get<1>(r);
```

#### 模式 3：ParReduce（MultiFab）

```cpp
auto r = ParReduce(
    TypeList<ReduceOpSum, ReduceOpMax>{},
    TypeList<Real, Real>{},
    mf, IntVect(0),
    [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int k) noexcept
    -> GpuTuple<Real, Real> {
        return { ma[box_no](i,j,k), ma[box_no](i,j,k) };
    });
```

#### 模式 4：FabArrayUtility 高层包装

```cpp
Real total = ReduceSum(mf, 0, 0);  // component 0, no ghost
Real vmin  = ReduceMin(mf, 0, 1);  // component 0, include ghost
```

### 4.5 GPU 后端规约步骤

```text
每个 thread 持有一个局部值 source
  │
  ▼
blockReduceSum(source) [block 内规约]
  │  - warp 内 shuffle/warpReduce
  │  - 每个 warp 结果写 shared memory
  │  - __syncthreads()
  │  - 第一个 warp 再规约所有 warp 结果
  │  - thread 0 得到 block aggregate
  ▼
threadIdx.x == 0 的线程写回
  │
  ▼
Gpu::Atomic::AddNoRet(dest, aggregate)  [多 block 合并]
  或 写 partial[blockIdx.x] → host 最终规约
```

**AMReX 主路径本来就写 partial buffer**，在 `value()` 中合并。真正依赖 atomic 的是 `deviceReduce*` 的 `_full` 路径（block 结果直接 atomic 写回）。

### 4.6 本地规约 vs MPI 全局规约

| | 本地规约 | MPI 全局规约 |
|------|---------|------------|
| 接口 | `Reduce::Sum` / `Reducer` / `ParReduce` | `ParallelAllReduce::Sum/Max/Min` |
| 范围 | 单进程/单 GPU | 跨 MPI rank |
| 调用顺序 | 先执行 | 本地规约后再调用 |

### 4.7 关键源码文件

| 文件 | 职责 |
|------|------|
| `AMReX_Reduce.H` | `ReduceOp*`、`ReduceOps`、`ReduceData`、`Reducer`、`Reduce::Sum/Min/Max` |
| `AMReX_GpuReduce.H` | GPU block 级规约：`blockReduce*`、`deviceReduce*` |
| `AMReX_GpuAtomic.H` | Block 结果写回时的原子操作 |
| `AMReX_ParReduce.H` | `MultiFab`/`FabArray` 高层包装 |
| `AMReX_FabArrayUtility.H` | `ReduceSum`/`ReduceMin`/`ReduceMax` 工具函数 |

### 4.8 reduce::detail 分发层

`Reduce::detail` 中的三个函数是支撑多操作 tuple reduce 的关键模板分发层：

| 函数 | 作用 |
|------|------|
| `for_each_init` | 对 tuple 每个分量调用 `ReduceOp::init` |
| `for_each_local` | 线程私有累积，对每个分量调 `local_update` |
| `for_each_parallel` | block 内并行规约，对每个分量调 `parallel_update` |

---

## 5. GPU Atomic 原子操作

### 5.1 文件定位

[`AMReX_GpuAtomic.H`](../AMReX_GpuAtomic.H) 是 AMReX 对 GPU 原子操作的统一封装层，使上层代码能用统一接口跨不同后端（CUDA/HIP/SYCL/CPU）。

### 5.2 主要 API 总览

| API | 作用 | 返回值 | 设备端实现 |
|-----|------|--------|-----------|
| `Add` | 原子加 | 旧值 | `atomicAdd` 或 CAS loop |
| `AddNoRet` | 原子加（不返回旧值） | void | 同上 |
| `Min` | 原子最小值 | 旧值 | `atomicMin` 或 CAS loop |
| `Max` | 原子最大值 | 旧值 | `atomicMax` 或 CAS loop |
| `LogicalOr` | 原子逻辑或 | 旧值 (int) | `atomicOr` |
| `LogicalAnd` | 原子逻辑与 | 旧值 (int) | `atomicAnd` |
| `Exch` | 原子交换 | 旧值 | `atomicExch` |
| `CAS` | Compare-And-Swap | 旧值 | `atomicCAS` |
| `Multiply` | 原子乘 | 旧值 | CAS loop |
| `Divide` | 原子除 | 旧值 | CAS loop |
| `If` | 条件原子更新 | bool | CAS loop |

**重要提醒：** `Gpu::Atomic::*` 在 **host 代码中不是原子的**。host/OpenMP 并发需使用 `HostDevice::Atomic::*`。

### 5.3 CAS Loop 实现原理

对于硬件不直接支持的原子操作（如 `double` 的 `Add`、浮点 `Min/Max`、`Multiply/Divide`），AMReX 用 CAS loop 实现通用原子更新：

```text
1. 读取旧值的 bit 表示: old_I = *address
2. 假设当前值 = assumed_I
3. 按目标类型解释，计算新值: new = f(old, value)
4. 把 new 按整数 bit pattern 解释
5. atomicCAS(address, assumed, new_bit_pattern)
6. 如果期间别人改了地址 → CAS 失败 → 循环重试
7. 成功 → 返回旧值
```

封装在 `detail::atomic_op` 和 `detail::atomic_op_if`（带条件的 CAS loop）。

### 5.4 `HostDevice::Atomic`

`Gpu::Atomic::*` 的 host 分支不是原子的。需要在 host/OpenMP 侧也保证原子性时使用：

```cpp
HostDevice::Atomic::Add(ptr, value)
```

- device 端：转发到 `Gpu::Atomic::AddNoRet`
- host 端：`#pragma omp atomic update` 或普通更新

### 5.5 核心调用场景分类

#### 场景 1：Reduce — block 结果合并

**文件：** `AMReX_GpuReduce.H`

使用 `AddNoRet`、`Min`、`Max`、`LogicalAnd`、`LogicalOr`。

**逻辑：** block 内规约得到 `aggregate` → 代表线程 atomic 写回全局 `dest`。

#### 场景 2：Scan — 全局计数与状态

**文件：** `AMReX_Scan.H`

使用 `Add`（分配 virtual block id）、`Exch`（写入 block 状态）。

#### 场景 3：Fab/MultiFab 累加

**文件：** `AMReX_BaseFab.H`、`AMReX_FBI.H`、`AMReX_FabArrayUtility.H`、`AMReX_MultiFab.cpp`

使用 `AddNoRet`、`Add`、`HostDevice::Atomic::Add`。

**场景：** 重叠区域累加、mask/owner mask 计数、通信 unbuffer 后累加。

#### 场景 4：Flag / First-Hit / Lock

**文件：** `AMReX_FabArrayUtility.H`、`AMReX_FArrayBox.H`、`AMReX_BaseFab.H`、`AMReX_FBI.H`、`AMReX_BlockMutex.H`

使用 `Exch`（抢占第一个写位置、轻量锁）、`CAS`（获取/释放写入权）、原生 `atomicCAS`（BlockMutex）。

#### 场景 5：Particle / EB 模块

**文件：** `Particle/AMReX_Particle_mod_K.H`、`EB/AMReX_EB_*` 等

大量使用 `AddNoRet`、`Add`、`Exch`，用于粒子沉积、cut-cell redistribution、flux register 更新。

### 5.6 SCALE 移植策略

`AMReX_GpuAtomic.H` 对 SCALE 移植是**高风险文件** —— AMReX 上层大量依赖 atomic 语义（Particle、EB、Reduce、Scan），且实现深度依赖 CUDA/HIP/SYCL 原生 atomic 或 CAS loop。

**按优先级分四层处理：**

| 优先级 | 场景 | 建议策略 |
|--------|------|---------|
| 1 | Reduce | 改成 `partial[blockIdx.x]` + host 最终规约 |
| 2 | Fab/MultiFab Add | deterministic 路径 / 分桶合并 / 二阶段累加 |
| 3 | Scan | 单独重写 scan 调度（不依赖 device 端全局计数器） |
| 4 | CAS / Exch / Lock | 初期不支持；后续按需重写算法 |

**Reduce 替代（最优先）：**
```text
每个 block 写 d_partial[blockIdx.x]     ← 无冲突，不需 atomic
kernel 结束 → d_partial 拷回 h_partial
host 端用普通 for 循环做最终规约
```

**block 内规约替代（不依赖 warp shuffle）：**
```cpp
__shared__ T sh[BLOCK_SIZE];
sh[threadIdx.x] = local_sum;
__syncthreads();
for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
        sh[threadIdx.x] += sh[threadIdx.x + stride];
    }
    __syncthreads();
}
if (threadIdx.x == 0) partial[blockIdx.x] = sh[0];
```

---

## 附录：阅读路线建议

### 学习顺序
1. `AMREX_GPU_HOST_DEVICE` → GPU 限定符
2. `ArrayND` → `Array4` → 内存布局
3. `ParallelFor` → 重载链 → GPU 线性化 → launch_global
4. `Reducer` / `Reduce::Sum` → `ReduceOps` / `ReduceData` → `GpuReduce` 后端
5. `GpuAtomic` → CAS loop → 调用场景分类

### 核心源码文件索引

| 文件 | 本文对应章节 |
|------|------------|
| `AMReX_GpuQualifiers.H` | §1 GPU 宏 |
| `AMReX_Array4.H` | §2 Array 视图 |
| `AMReX_GpuLaunch.H` / `*FunctsG.H` / `*FunctsC.H` | §3 ParallelFor |
| `AMReX_Box.H` (BoxIndexerND) | §3.4 线性化 |
| `AMReX_Reduce.H` | §4 规约框架 |
| `AMReX_GpuReduce.H` | §4.5 GPU 后端 |
| `AMReX_ParReduce.H` | §4.4 ParReduce |
| `AMReX_GpuAtomic.H` | §5 Atomic |
| `AMReX_Scan.H` | §5.5 Scan |
| `AMReX_BlockMutex.H` | §5.5 Lock |
| `AMReX_BaseFab.H` | §2 Array4 构造, §5.5 累加 |
| `AMReX_FBI.H` | §5.5 Flag/累加 |
| `AMReX_MultiFab.cpp` | §5.5 累加 |

---

> **整合说明：** 本文合并了 `_Base_Notes` 下 13 个原始文档。主要归并：
> - 3 个 Atomic 文档 → §5 GPU Atomic
> - 4 个 Reduce 文档 → §4 规约框架
> - 2 个 Array 文档 → §2 Array 视图
> - 2 个 ParallelFor 文档 → §3 ParallelFor
> - 1 个 GPU 宏文档 → §1
> - 1 个 README 索引 → 目录 + 附录
