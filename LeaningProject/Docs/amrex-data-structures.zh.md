# AMReX 核心数据结构

## 目录

1. [概述](#概述)
2. [关系图](#关系图)
3. [IntVect](#intvect)
4. [Box](#box)
5. [RealBox](#realbox)
6. [Geometry](#geometry)
7. [BoxArray](#boxarray)
8. [DistributionMapping](#distributionmapping)
9. [Array4](#array4)
10. [BaseFab](#basefab)
11. [FabArray](#fabarray)
12. [MultiFab](#multifab)
13. [iMultiFab](#imultifab)
14. [整体串联](#整体串联)

## 概述

AMReX 通过一小组可组合的类来表示网格数据。最底层是整数坐标和实数坐标辅助类。`IntVect` 表示整数网格位置、范围、扩展向量（grow vectors）、细化比、节点标志。`Box` 使用两个 `IntVect` 加一个 `IndexType` 来描述索引空间中的闭合矩形区域。`RealBox` 描述对应的物理坐标范围，而 `Geometry` 将一个以单元为中心（cell-centered）的问题域 `Box` 绑定到该物理范围、坐标系、单元尺寸、单元尺寸倒数以及周期性。

在索引几何之上是布局类。`BoxArray` 是一个引用计数的 Box 集合。它是一个 AMR 层级或一个场布局的有效区域布局。`DistributionMapping` 是一个引用计数的处理器映射，每个 Box 对应一个 rank 分配。`BoxArray` 和 `DistributionMapping` 共同定义分布式数组的全局分解和所有权。

数据存储从 `BaseFab<T>` 开始，它是在一个 `Box` 和若干分量上拥有或非拥有的 Fortran 顺序数组。`FArrayBox` 是 `BaseFab<Real>` 加上浮点 I/O 和诊断；`IArrayBox` 是 `BaseFab<int>` 加上整数 I/O 和操作。`Array4<T>` 不是存储。它是由 `BaseFab::array()` 和 `FabArray::array(mfi)` 返回的轻量级、面向 kernel 的视图，用于 `(i,j,k,n)` 访问。

`FabArray<FAB>` 是分布式集合层。它存储共享的 `BoxArray`、`DistributionMapping`、分量数、ghost cell 宽度，以及 MPI rank 本地的 FAB。`MultiFab` 派生自 `FabArray<FArrayBox>`，是主要的实数值场容器。`iMultiFab` 派生自 `FabArray<IArrayBox>`，用于 mask、tag、整数计数、owner 数据以及类似的整数字段。

主要使用模式如下：

```cpp
Box domain(IntVect(0), IntVect(AMREX_D_DECL(nx-1, ny-1, nz-1)));
RealBox real_box({AMREX_D_DECL(0.0, 0.0, 0.0)},
                 {AMREX_D_DECL(1.0, 1.0, 1.0)});
Geometry geom(domain, &real_box, CoordSys::cartesian, is_periodic.data());

BoxArray ba(domain);
ba.maxSize(max_grid_size);
DistributionMapping dm(ba);

MultiFab state(ba, dm, ncomp, nghost);
state.setVal(0.0);
state.FillBoundary(geom.periodicity());
```

## 关系图

> 在浏览器中打开 `amrex-data-structures-diagram.html`，查看交互式 SVG 版本。

```mermaid
classDiagram
    direction TB

    class IntVect {
      +int vect[AMREX_SPACEDIM]
      +operator[]()
      +allGE()
      +coarsen()
      +TheZeroVector()
      +TheUnitVector()
    }

    class Box {
      +IntVect smallend
      +IntVect bigend
      +IndexType btype
      +smallEnd()
      +bigEnd()
      +ixType()
      +grow()
      +refine()
      +coarsen()
      +surroundingNodes()
      +enclosedCells()
    }

    class RealBox {
      +Real xlo[AMREX_SPACEDIM]
      +Real xhi[AMREX_SPACEDIM]
      +lo()
      +hi()
      +length()
      +volume()
    }

    class Geometry {
      +RealBox prob_domain
      +Box domain
      +bool is_periodic[]
      +Real dx[]
      +Real inv_dx[]
      +Domain()
      +ProbDomain()
      +CellSize()
      +periodicity()
      +GetVolume()
      +GetFaceArea()
    }

    class BoxArray {
      +shared_ptr~BARef~ m_ref
      +BATransformer m_bat
      +operator[]()
      +maxSize()
      +convert()
      +refine()
      +coarsen()
      +intersections()
      +minimalBox()
    }

    class DistributionMapping {
      +shared_ptr~Ref~ m_ref
      +Vector~int~ m_pmap
      +ProcessorMap()
      +operator[]()
      +makeSFC()
      +makeKnapSack()
      +makeRoundRobin()
    }

    class Array4~T~ {
      +T* p
      +stride[]
      +begin
      +end
      +operator()(i,j,k,n)
      +ptr()
      +nComp()
      +contains()
    }

    class BaseFab~T~ {
      +Box domain
      +int nvar
      +T* dptr
      +resize()
      +array()
      +const_array()
      +setVal()
      +copy()
      +min()
      +max()
      +sum()
    }

    class FArrayBox {
      +contains_nan()
      +contains_inf()
      +writeOn()
      +readFrom()
    }

    class IArrayBox {
      +readFrom()
      +getFABio()
    }

    class FabArray~FAB~ {
      +BoxArray boxarray
      +DistributionMapping distributionMap
      +IntVect n_grow
      +int n_comp
      +vector~FAB*~ m_fabs_v
      +array(MFIter)
      +FillBoundary()
      +ParallelCopy()
      +BuildMask()
    }

    class MultiFab {
      +min()
      +max()
      +norm0()
      +norm1()
      +Copy()
      +Add()
    }

    class iMultiFab {
      +min()
      +max()
      +sum()
      +plus()
    }

    IntVect "2" --> Box : bounds and nodal flags
    Box --> RealBox : can construct physical region
    RealBox --> Geometry : physical domain
    Box --> Geometry : index domain
    Box "many" --> BoxArray : valid regions
    BoxArray --> FabArray : layout
    DistributionMapping --> FabArray : ownership
    Box --> BaseFab : data region
    BaseFab --> Array4 : creates view
    BaseFab <|-- FArrayBox
    BaseFab <|-- IArrayBox
    FabArray <|-- MultiFab
    FabArray <|-- iMultiFab
    FArrayBox --> MultiFab : FAB type
    IArrayBox --> iMultiFab : FAB type
    Geometry ..> FabArray : periodicity/domain for communication
```

## IntVect

### 定义

`IntVect` 是 `Src/Base/AMReX_IntVect.H` 中 `IntVectND<dim>` 的 `AMREX_SPACEDIM` 特化。它是一个小型整数向量，其关键数据成员是 `int vect[dim]`。该类带有 host/device 使用注解，因此可用于 CPU 代码和 GPU kernels。它具有从单个整数、标量填充值、`int*`、`Vector<int>`、`Array<int,dim>` 以及用于 1D、2D 和 3D 构建的 `Dim3` 构造的构造函数。

### 目的

`IntVect` 为 AMReX 提供了一种与维度无关的方式来表达整数网格坐标和整数元组。同一个类型可以表示单元索引、Box 的下角或上角、grow-cell 向量、细化比、blocking factor、最大网格尺寸，或 index-type 标志，其中 `0` 表示 cell-centered，`1` 表示某个方向上是 nodal。

### 关键方法/API

常用方法包括用于数据访问和转换的 `operator[]`、`getVect()`、`begin()`、`end()`、`toArray()` 和 `dim3()`。比较包括字典序运算符以及按分量的谓词，如 `allLT`、`allLE`、`allGT` 和 `allGE`。算术按分量进行：`+`、`-`、`*`、`/`，这些运算符的标量版本，`min`、`max`、`scale`、`shift`、`diagShift`、`reflect` 和 `coarsen`。便利工厂包括 `TheZeroVector()`、`TheUnitVector()`、`TheDimensionVector(d)`、`TheNodeVector()` 和 `TheCellVector()`。

### 关系

`Box` 存储两个用于边界的 `IntVect` 和一个 `IndexType`，后者本身通常表示为类似 `IntVect` 的标志。`Geometry` 使用 `IntVect` 表示细化/粗化比以及周期长度。`BoxArray`、`FabArray`、`MultiFab` 和迭代器使用 `IntVect` 表示 grow 宽度和 tile 尺寸。`Array4` 在 `IntVectND<4>` 中存储边界，但在普通的 1D、2D 和 3D kernels 中暴露 `Dim3` 和 `IntVect` 风格的访问。

### 典型用例

当一个值在每个空间维度上都有一个整数时，就使用 `IntVect`：

```cpp
IntVect lo(AMREX_D_DECL(0, 0, 0));
IntVect hi(AMREX_D_DECL(63, 63, 63));
IntVect ng(2);
IntVect xface(AMREX_D_DECL(1, 0, 0)); // nodal in x, cell-centered elsewhere
```

它也是细化比的常规类型，例如 `geom.refine(IntVect(2))`，也是 tile 选择的常规类型，例如 `MFIter mfi(mf, IntVect(AMREX_D_DECL(1024000,8,8)))`。

## Box

### 定义

`Box` 是 `Src/Base/AMReX_Box.H` 中 `BoxND<dim>` 的 `AMREX_SPACEDIM` 别名，并由 `AMReX_Box.cpp` 提供实现支持。它的关键成员是 `IntVectND<dim> smallend`、`IntVectND<dim> bigend` 和 `IndexTypeND<dim> btype`。边界是闭合的。默认构造函数会创建一个 `smallend > bigend` 的无效 Box；`ok()` 用于测试有效性。

模板参数是维度。在普通应用代码中，别名 `Box` 跟随配置的 `AMREX_SPACEDIM`。

### 目的

`Box` 是 AMReX 的矩形索引空间原语。它表示数组分配和 kernels 运行的离散区域。与一对简单角点不同，`Box` 还记录居中方式（centering）。一个方向可以是 cell-centered 或 node-centered。将 cell-centered Box 转换为 nodes 会在该方向上把高端扩展 1；转换回去则会减小高端。这让 cell-centered state 和 face-centered flux fields 能共享同一个索引空间模型，而不会产生含糊的 off-by-one 约定。

### 关键方法/API

重要查询方法包括 `smallEnd()`、`bigEnd()`、`loVect()`、`hiVect()`、`ixType()`、`type()`、`length()`、`size()`、`numPts()`、`volume()`、`cellCentered()`、`contains()`、`strictly_contains()`、`intersects()`、`sameType()` 和 `sameSize()`。`index(IntVect)` 和 `atOffset(Long)` 方法在多维索引与 FAB 数据所用顺序中的线性偏移之间进行映射。

重要的修改器和自由操作包括 `shift`、`shiftHalf`、`convert`、`surroundingNodes`、`enclosedCells`、`grow`、`growLo`、`growHi`、`refine`、`coarsen`、`chop`、`minBox`，以及通过 `operator&` 或 `operator&=` 进行求交。该类还提供 `iterator()` 用于简单的点迭代。

### 关系

`Box` 使用 `IntVect` 表示坐标。`BoxArray` 是 Box 的集合。`BaseFab<T>` 在一个 `Box` 上拥有数据。`FabArrayBase::box(K)` 返回来自 `BoxArray` 的有效 Box，而 `FabArrayBase::fabbox(K)` 返回为 ghost cells 实际分配的 grow 后区域。`Geometry` 存储 cell-centered 的问题域 `Box`。`Array4` 可以由一个 `Box` 加一个数据指针和分量数构造。

### 典型用例

使用 `Box` 定义域、有效网格 patch、grow 后的 ghost 区域或 face 布局：

```cpp
Box cell_box(IntVect(AMREX_D_DECL(8,8,16)),
             IntVect(AMREX_D_DECL(15,15,31)));

Box xface_box = amrex::surroundingNodes(cell_box, 0);
Box grown = amrex::grow(cell_box, 2);
Box overlap = grown & geom.Domain();
```

对于 kernel 工作，有效 Box 或 tile Box 控制循环边界：

```cpp
for (MFIter mfi(state, true); mfi.isValid(); ++mfi) {
    Box const& bx = mfi.tilebox();
    Array4<Real> const a = state.array(mfi);
    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
        a(i,j,k,0) = 1.0;
    });
}
```

## RealBox

### 定义

`RealBox` 定义在 `Src/Base/AMReX_RealBox.H` 中，并在 `AMReX_RealBox.cpp` 中实现。它存储两个数组，`Real xlo[AMREX_SPACEDIM]` 和 `Real xhi[AMREX_SPACEDIM]`。构造函数接受原始 `Real*` 端点、`std::array<Real,AMREX_SPACEDIM>`、显式的特定维度值，或一个 `Box` 加单元间距和物理基准位置。

### 目的

`RealBox` 描述矩形物理坐标区域，通常是问题域。它将物理坐标与整数索引空间分离。例如，一个域 Box 在 x 方向可能是 `0:63`，而物理范围是 `[0.0, 1.0]`。

### 关键方法/API

核心 API 有意保持很小：`lo()`、`hi()`、`lo(dir)`、`hi(dir)`、`length(dir)`、低/高端点 setter、`ok()`、`volume()`、`contains(point, eps)`、`contains(RealBox, eps)`、`intersects()`、流 I/O，以及 `AlmostEqual`。

### 关系

`Geometry` 拥有一个作为其 `prob_domain` 的 `RealBox`。`RealBox` 与整数 `Geometry::Domain()` 一起用于计算 `dx` 和 `inv_dx`。粒子逻辑和物理边界逻辑在位置和单元之间映射时会使用这些物理边界。

### 典型用例

在定义 `Geometry` 时构造一个，或用它查询物理范围：

```cpp
RealBox rb({AMREX_D_DECL(0.0, 0.0, 0.0)},
           {AMREX_D_DECL(1.0, 1.0, 1.0)});
Geometry geom(domain, rb, CoordSys::cartesian, is_periodic.data());

Real dx0 = geom.ProbLength(0) / geom.Domain().length(0);
```

## Geometry

### 定义

`Geometry` 定义在 `Src/Base/AMReX_Geometry.H` 中，并派生自 `CoordSys`。它的重要数据成员包括一个 `RealBox prob_domain`、一个 cell-centered 的 `Box domain`、`bool is_periodic[AMREX_SPACEDIM]`、对舍入误差安全的粒子边界，以及从 `CoordSys` 继承的坐标系数据，包括 `dx`、`inv_dx` 和 `c_sys`。构造函数和 `define` 接受一个域 `Box`、一个可选或显式的 `RealBox`、坐标系以及周期性标志。

### 目的

`Geometry` 是整数网格布局和物理空间之间的桥梁。它回答这些问题：物理问题范围是什么，离散域是什么，使用什么坐标系，单元尺寸是多少，哪些方向是周期性的？`MultiFab` 有意不拥有周期性信息；当需要周期包装时，调用方将 `geom.periodicity()` 传入通信例程。

### 关键方法/API

重要查询包括 `Domain()`、`ProbDomain()`、`ProbLo()`、`ProbHi()`、`ProbLength()`、`ProbSize()`、`CellSize()`、`InvCellSize()`、`isPeriodic(dir)`、`isAnyPeriodic()`、`isAllPeriodic()`、`period(dir)`、`periodicity()` 和 `data()`。修改操作包括 `define`、`ProbDomain`、`Domain`、`setPeriodicity`、`coarsen` 和 `refine`。

`Geometry` 还提供度量辅助函数：`GetVolume`、`GetFaceArea`、`GetDLogA`，以及可在 device 调用的静态 `Volume(IntVect, GeometryData)`。周期性辅助方法包括 `periodicShift`、`growNonPeriodicDomain` 和 `growPeriodicDomain`。

### 关系

`Geometry` 组合了 `Box` 和 `RealBox`。它使用 `IntVect` 表示周期长度和细化/粗化。它用体积和面面积填充 `MultiFab` 或 `FArrayBox` 对象，并向 `FabArray` 通信提供 `Periodicity` 对象，例如 `FillBoundary`、`ParallelCopy`、`EnforcePeriodicity`、`OverrideSync` 和 `SumBoundary`。

### 典型用例

每个 AMR 层级通常有一个 `Geometry`。线性求解器和 AMR 驱动通常接受 `Vector<Geometry>`、`Vector<BoxArray>` 和 `Vector<DistributionMapping>`，因为它们跨层级操作。

```cpp
Geometry geom(domain, &real_box, CoordSys::cartesian, is_periodic.data());

MultiFab phi(ba, dm, 1, 1);
phi.FillBoundary(geom.periodicity());

MultiFab volume(ba, dm, 1, 0);
geom.GetVolume(volume);
```

## BoxArray

### 定义

`BoxArray` 定义在 `Src/Base/AMReX_BoxArray.H` 中，并在 `AMReX_BoxArray.cpp` 中实现。它存储一个 `std::shared_ptr<BARef> m_ref` 和一个 `BATransformer m_bat`。`BARef` 持有底层 Box 向量，而 transformer 记录 index-type 和粗化变换。公共访问器返回变换后的 Box，而存储可以保持为规范形式。

### 目的

`BoxArray` 是一个网格层级或场的矩形有效区域布局。它使 AMReX 能够把全局分解作为低成本的共享元数据携带：所有 MPI ranks 都知道全局 Box 列表，但只有 `DistributionMapping` 选中的 ranks 分配数据。引用计数使布局传递成本很低，也便于检查两个对象是否共享同一布局。

### 关键方法/API

构造支持空数组、单个 `Box`、固定大小、原始 Box 数组以及 `BoxList`。关键方法有 `define`、`clear`、`resize`、`size`、`empty`、`numPts`、`operator[]`、`get`、`getCellCenteredBox`、`ok`、`isDisjoint`、`CellEqual`、`ixType`、`crseRatio` 和 `SameRefs`。

布局变换包括 `maxSize`、`minmaxSize`、`refine`、`coarsen`、`grow`、`growLo`、`growHi`、`surroundingNodes`、`enclosedCells`、`convert` 和 `shift`。查询方法包括 `contains`、`intersects`、`intersections`、`minimalBox`、`complementIn`、`removeOverlap`、`boxList`、`simplified` 和 `clear_hash_bin`。求交方法对通信元数据和 ghost-cell 填充尤其重要。

### 关系

`BoxArray` 是 `Box` 对象的集合。`FabArrayBase` 将 `BoxArray` 作为有效区域布局存储，并将它与 `DistributionMapping` 一起使用。`MultiFab`、`iMultiFab`、粒子和线性求解器都接受 `BoxArray` 参数。`Geometry::Domain()` 通常用于初始化粗层级的 `BoxArray`，然后 `maxSize` 将域切分为 grids。

### 典型用例

创建一个域覆盖，将其切分成可管理的 grids，并为 staggered fields 转换它：

```cpp
BoxArray ba(geom.Domain());
ba.maxSize(IntVect(AMREX_D_DECL(32, 32, 32)));

BoxArray xba = amrex::convert(ba, IntVect(AMREX_D_DECL(1, 0, 0)));
MultiFab state(ba,  dm, ncomp, nghost);
MultiFab xflux(xba, dm, ncomp, 0);
```

在实现必须发现哪些 patches 与查询区域重叠的算法时，使用 `intersections`。

## DistributionMapping

### 定义

`DistributionMapping` 定义在 `Src/Base/AMReX_DistributionMapping.H` 中，并在 `AMReX_DistributionMapping.cpp` 中实现。它存储一个 `std::shared_ptr<Ref> m_ref`。`Ref` 包含 `Vector<int> m_pmap`，即每个全局 Box 对应的 rank，以及 `FabArray` 使用的本地索引和所有权元数据。主要策略枚举是 `UNDEFINED`、`ROUNDROBIN`、`KNAPSACK`、`SFC` 和 `RRSFC`；默认策略从 AMReX 参数初始化，默认采用 space-filling curve 行为。

### 目的

`DistributionMapping` 将“存在哪些 Box”与“每个 Box 由哪个 rank 拥有”分离。这种分离允许同一个 `BoxArray` 在负载均衡、checkpoint/restart、重映射和子任务工作流中重新分布，而不改变逻辑网格几何。

### 关键方法/API

构造支持显式 processor map、`BoxArray`，以及默认构造后调用 `define`。基本查询是 `ProcessorMap()`、`operator[](ibox)`、`size`、`empty`、`capacity`、`linkCount`、相等性和 `SameRefs`。

负载均衡 API 包括 `SFCProcessorMap`、`KnapSackProcessorMap`、`RoundRobinProcessorMap`、静态 builder `makeSFC`、`makeKnapSack`、`makeRoundRobin`，以及 `ComputeDistributionMappingEfficiency`。策略控制通过静态 `strategy()` 和 `SFC_Threshold()` 暴露；启动时读取诸如 `DistributionMapping.strategy`、`DistributionMapping.efficiency` 和 `DistributionMapping.sfc_threshold` 的参数。`MakeSimilarDM` 基于与现有 `MultiFab` 或源布局的重叠，为新的 `BoxArray` 构造映射。

### 关系

每个 `FabArray` 都有一个 `DistributionMapping`。`FabArrayBase::IndexArray()` 由它派生，并列出当前 rank 本地的全局 Box 索引。`MultiFab` 和 `iMultiFab` 构造函数同时需要 `BoxArray` 和 `DistributionMapping`。负载均衡例程通常从 `MultiFab` 计算成本，并返回新的 `DistributionMapping`。

### 典型用例

大多数应用会从当前 Box 布局构建分布映射：

```cpp
BoxArray ba(geom.Domain());
ba.maxSize(max_grid_size);
DistributionMapping dm(ba);
MultiFab state(ba, dm, ncomp, nghost);
```

对于自适应或不平衡问题，从权重计算新映射并重新分布：

```cpp
DistributionMapping new_dm = DistributionMapping::makeSFC(cost_mf);
MultiFab balanced(ba, new_dm, state.nComp(), state.nGrowVect());
balanced.ParallelCopy(state, 0, 0, state.nComp(),
                      IntVect(0), balanced.nGrowVect(),
                      geom.periodicity());
```

## Array4

### 定义

`Array4<T>` 是 `Src/Base/AMReX_Array4.H` 中的一个别名：

```cpp
template<typename T>
using Array4 = ArrayND<T, 4, true>;
```

`ArrayND<T,N,last_dim_component>` 存储 `T* p`、stride 元数据以及半开边界 `begin` 和 `end`。对于 `Array4`，前三个维度是空间维度，第四个维度是分量索引。模板参数 `T` 可以是 `Real`、`int`、`Real const` 或其他受支持的值类型。

### 目的

`Array4` 是 AMReX FAB 数据的 kernel-access 视图。它不分配、释放、调整大小或拥有内存。它只是将 `(i,j,k,n)` 坐标转换为由 `BaseFab`、`FArrayBox`、`IArrayBox` 或某个 `FabArray` 特化所拥有内存中的线性偏移。它是平凡可复制的，并设计为按值传入 GPU kernels。

### 关键方法/API

核心方法是用于分量零的 `operator()(i,j,k)`、用于显式分量访问的 `operator()(i,j,k,n)`、`operator()(IntVect, n)`、`ptr`、`dataPtr`、`nComp`、`contains`、`ok`，以及分量切片构造函数。在 debug 或 `AMREX_BOUND_CHECK` 构建中可用边界检查。

内存布局是 Fortran 风格，`i` 最快，然后是 `j`，再是 `k`，分量 `n` 最慢：

```text
offset = (i - ilo)
       + (j - jlo) * nx
       + (k - klo) * nx * ny
       + n         * nx * ny * nz
```

对于 1D 和 2D 构建，缺失的空间索引按惯例传入零。在通常的 `ParallelFor(Box, lambda)` 路径中，AMReX launch helpers 会为未使用的维度提供零。

### 关系

`BaseFab::array()` 和 `BaseFab::const_array()` 在一个 FAB 上创建 `Array4` 视图。`FabArray::array(mfi)` 和 `FabArray::const_array(mfi)` 转发到当前 FAB。因此 `MultiFab` 使用 `Array4<Real>` 和 `Array4<Real const>`；`iMultiFab` 使用 `Array4<int>` 和 `Array4<int const>`。

### 典型用例

在循环和 kernels 内使用 `Array4`，不要把它当作长生命周期的所有者：

```cpp
for (MFIter mfi(state, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
    Box const& bx = mfi.tilebox();
    Array4<Real const> const u = state.const_array(mfi);
    Array4<Real> const rhs = source.array(mfi);

    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
        rhs(i,j,k,0) = u(i,j,k,0) + u(i,j,k,1);
    });
}
```

const 限定很重要：`Array4<Real const>` 表示所指向的数据是只读的，而 `Array4<Real> const` 表示视图对象本身不会被重新赋值。

## BaseFab

### 定义

`BaseFab<T>` 定义在 `Src/Base/AMReX_BaseFab.H` 中，并部分实现在 `AMReX_BaseFab.cpp` 和 inline headers 中。它派生自 `DataAllocator`。其重要状态包括一个 `Box domain`、整数分量计数 `nvar`、数据指针 `dptr`、分配大小元数据、所有权标志以及用于存储的 arena。模板参数 `T` 是元素类型。

### 目的

`BaseFab<T>` 是基本的 Fortran Array Box：一个矩形数据块，每个点有一个或多个分量。它解决单个 patch 的存储问题。它拥有或别名化连续内存，用于存放 `domain.numPts() * nComp()` 个值，并提供在整个 Box 或 subboxes 上的操作。它有意不知道数据是有效单元还是 ghost cells；它只知道自身定义在哪个 Box 上。

### 关键方法/API

构造支持空对象、已分配对象、未分配对象、alias、非拥有原始指针以及由 `Array4` 支撑的形式。复制构造和复制赋值被删除，以避免意外的昂贵复制；支持移动操作。

重要方法包括 `resize`、`clear`、`release`、`nBytes`、`nBytesOwned`、`nComp`、`numPts`、`size`、`box`、`length`、`smallEnd`、`bigEnd`、`loVect`、`hiVect`、`contains`、`isAllocated`、`dataPtr`、`array`、`const_array` 和元素 `operator()(IntVect, comp)`。数据操作包括 `setVal`、`setComplement`、`copy`、`copyToMem`、`copyFromMem`、`addFromMem`、`norm`、`min`、`max`、`minmax`、`maxabs`、`sum`、`invert`、`negate`、`plus`、`minus`、`mult`、`divide`、`protected_divide`、`saxpy`、`xpay`、`addproduct`、`linInterp`、`linComb`、`dot`，以及 mask-building helpers，如 `maskLT`。

### 关系

`FArrayBox` 派生自 `BaseFab<Real>`。`IArrayBox` 派生自 `BaseFab<int>`。`FabArray<FAB>` 通常存储一个派生的 `BaseFab` 类型，并使用 factory 对象分配本地 FAB。`Array4` 是由 `BaseFab` 返回的轻量级视图。`Box` 定义范围；`Arena` 和 `DataAllocator` 定义内存放置和所有权。

### 典型用例

大多数用户通过 `MultiFab` 内部的 `FArrayBox` 或 `IArrayBox` 接触 `BaseFab`，但直接使用它来构造临时对象或本地 kernels 也很常见：

```cpp
FArrayBox fab(grown_box, ncomp);
fab.setVal(0.0);

Array4<Real> const a = fab.array();
ParallelFor(valid_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
    a(i,j,k,0) = 2.0;
});
```

Aliasing 对分量视图很有用：

```cpp
FArrayBox all(box, 4);
FArrayBox pressure(all, amrex::make_alias, 3, 1);
```

该 alias 不拥有内存，并且生命周期不得超过原始 FAB。

## FabArray

### 定义

`FabArray<FAB>` 定义在 `Src/Base/AMReX_FabArray.H` 中，并实现在 `AMReX_FabArray.cpp` 以及通信 inline headers 中。它派生自 `FabArrayBase`，后者存储 `BoxArray boxarray`、`DistributionMapping distributionMap`、`Vector<int> indexArray`、`IntVect n_grow` 和 `int n_comp`。`FabArray<FAB>` 增加了 `FabFactory<FAB>`、一个 `DataAllocator`、可选的 single-chunk allocation 状态、用于本地 FAB 的 `std::vector<FAB*> m_fabs_v`、缓存的 `MultiArray4` 视图以及内存/分析标签。

模板参数 `FAB` 通常是 `FArrayBox`、`IArrayBox` 或另一种类似 `BaseFab<T>` 的类型，不过该类也可支持其他类似 FAB 的结构。

### 目的

`FabArray` 是分布式数组层。它表示全局 `BoxArray` 中所有 Box 上的数据，但每个 MPI rank 只根据 `DistributionMapping` 分配它拥有的 FAB。它还拥有用于 ghost-cell 填充、不同布局之间复制、nodal synchronization、periodic enforcement 和 masks 的通信机制。

### 关键方法/API

构造和定义与 `MultiFab` 类似：传入一个 `BoxArray`、一个 `DistributionMapping`、分量数、grow 向量或标量 grow 宽度、`MFInfo` 和一个 `FabFactory`。从 `FabArrayBase` 继承的查询方法包括 `boxArray`、`DistributionMap`、`nComp`、`nGrow`、`nGrowVect`、`ixType`、`box(K)`、`fabbox(K)`、`size`、`local_size`、`IndexArray`、`localindex`、`is_nodal` 和 `is_cell_centered`。

数据访问方法包括 `operator[](MFIter)`、`operator[](K)`、`get`、`fabPtr`、`atLocalIdx`、`array(mfi)`、`const_array(mfi)`、`arrays()` 和 `const_arrays()`。所有权 hook 包括 `setFab`、`release` 和 `clear`。本地数据操作包括 `setVal`、`LocalCopy`、`LocalAdd`、`abs`、`plus`、`mult`、`invert`、`setBndry`、`setDomainBndry`、`sum` 和 `copyTo`。

通信操作是核心：`FillBoundary`、`FillBoundary_nowait`、`FillBoundary_finish`、`ParallelCopy`、`ParallelCopy_nowait`、`ParallelCopy_finish`、`ParallelAdd`、`ParallelCopyToGhost`、`Redistribute`、`FillBoundaryAndSync`、`OverrideSync`、`SumBoundary`、`EnforcePeriodicity` 和 `BuildMask`。

### 关系

`FabArray` 组合了 `BoxArray` 和 `DistributionMapping`；它存储 `FAB` 模板类型的本地实例。`MFIter` 迭代本地 FAB。`Array4` 视图由每个类似 `BaseFab` 的 FAB 产生。`Geometry` 向通信和边界方法提供域和周期性信息。`MultiFab` 和 `iMultiFab` 派生自具体的 `FabArray` 实例化。

### 典型用例

应用代码通常使用 `MultiFab`，但自定义 FAB arrays 使用相同模式：

```cpp
FabArray<FArrayBox> fa(ba, dm, ncomp, IntVect(nghost));

for (MFIter mfi(fa); mfi.isValid(); ++mfi) {
    Box const& bx = mfi.validbox();
    Array4<Real> const a = fa.array(mfi);
    // operate on bx
}

fa.FillBoundary(geom.periodicity());
```

`box(K)` 和 `fabbox(K)` 之间的区别很重要：`box(K)` 是来自 `BoxArray` 的有效区域，而 `fabbox(K)` 包含 grow cells。

## MultiFab

### 定义

`MultiFab` 定义在 `Src/Base/AMReX_MultiFab.H` 中，并在 `AMReX_MultiFab.cpp` 中实现。它公开派生自 `FabArray<FArrayBox>`，而 `FArrayBox` 公开派生自 `BaseFab<Real>`。构造函数可创建空对象、带默认 arena 的对象、由 `BoxArray`、`DistributionMapping`、分量数和 grow cells 创建的完整数据对象，或一个现有 `MultiFab` 在某个分量区间上的 alias。

### 目的

`MultiFab` 是 AMReX 的核心实数值场容器。它在 Box 并集上存储 cell、node、edge 或 face 数据，这些数据分布在 MPI ranks 上，并可选地分配在 GPU-aware arenas 中。它提供有限体积、有限差分、嵌入边界（embedded-boundary）、粒子-网格和线性求解器工作流所需的操作：初始化、算术、规约（reductions）、通信、同步、masking 和 kernel 访问。

### 关键方法/API

除了继承的 `FabArray` API 之外，`MultiFab` 还增加了实数值规约和算术。重要实例方法包括从 `Real` 赋值、`min`、`max`、`norm0`/`norminf`、`norm1`、`norm2`、`sum`，以及在区域、ghost cells、masks 或多个分量上操作的变体。`MultiFab` 中的静态 utility methods 包括常见的分量范围操作，如 `Copy`、`Add`、`Subtract`、`Multiply`、`Divide`、`Saxpy`、`LinComb` 和 dot products。通信仍然来自 `FabArray`：`FillBoundary`、`ParallelCopy`、`OverrideSync` 及相关例程。

### 关系

`MultiFab` 是 `FabArray<FArrayBox>`。每个本地 `FArrayBox` 都是一个 `BaseFab<Real>`，定义在由 `nGrowVect()` 从其有效 `BoxArray` 条目 grow 得到的 Box 上。`MultiFab` 使用 `Array4<Real>` 进行 kernel 写入，使用 `Array4<Real const>` 进行读取。`Geometry` 提供周期性和物理度量数据。许多 `MultiFab` norm 和 sync 操作接受 `iMultiFab` masks。

### 典型用例

使用 `MultiFab` 表示解状态、RHS arrays、系数、fluxes、source terms、plotfile 数据、临时残差和 solver vectors：

```cpp
MultiFab state(ba, dm, nstate, nghost);
MultiFab rhs(ba, dm, nstate, 0);

state.setVal(0.0);
state.FillBoundary(geom.periodicity());

for (MFIter mfi(state, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
    Box const& bx = mfi.tilebox();
    Array4<Real const> const s = state.const_array(mfi);
    Array4<Real> const r = rhs.array(mfi);
    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
        r(i,j,k,0) = -s(i,j,k,0);
    });
}

Real max_rhs = rhs.norm0(0);
```

对于 face-centered 的有限体积 fluxes，构造转换后的布局：

```cpp
Array<MultiFab, AMREX_SPACEDIM> flux;
for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
    BoxArray face_ba = amrex::convert(ba, IntVect::TheDimensionVector(dir));
    flux[dir].define(face_ba, dm, ncomp, 0);
}
```

## iMultiFab

### 定义

`iMultiFab` 定义在 `Src/Base/AMReX_iMultiFab.H` 中，并在 `AMReX_iMultiFab.cpp` 中实现。它公开派生自 `FabArray<IArrayBox>`，而 `IArrayBox` 派生自 `BaseFab<int>`。与 `MultiFab` 一样，它支持空对象、arena、完全定义对象以及 component-alias 构造函数。复制构造和复制赋值被删除；允许移动。

### 目的

`iMultiFab` 是 `MultiFab` 的整数伴随类型。它在相同的分布式 Box 布局上存储整数数据。对于 masks、flags、owner arrays、转换后的 refinement tags、particle deposition counts、overset masks，以及任何需要与实数值状态相同 MPI/layout 行为的整数字段，它都是自然的表示。

### 关键方法/API

它继承 `FabArray<IArrayBox>` 的访问和通信 API，包括 `array(mfi)`、`const_array(mfi)`、`FillBoundary`、`ParallelCopy` 和 `BuildMask`。它自己的扩展包括从 `int` 赋值、`min`、`max`、`sum`，以及整数算术 helpers，如 `plus`。`IArrayBox` 提供单个 FAB 的整数存储和 I/O 层。

### 关系

`iMultiFab` 与 `MultiFab` 共享相同的布局模型：`BoxArray` 加 `DistributionMapping` 加 `nComp` 加 grow cells。它经常作为 `MultiFab` 操作的 mask。AMReX 文档中的示例包括来自 `BuildMask` 的 point masks、来自 `makeFineMask` 的 fine masks、用于线性求解器的 overset masks，以及用于 nodal synchronization 的 owner masks。

### 典型用例

在一个层级上构建 masks：

```cpp
iMultiFab mask(ba, dm, 1, nghost);
mask.BuildMask(geom.Domain(), geom.periodicity(),
               10,  // ghost covered by valid cells
               11,  // ghost not covered
               12,  // physical boundary
               13); // interior valid cells
```

使用 mask 排除被 fine 覆盖的 coarse cells：

```cpp
iMultiFab fine_mask = makeFineMask(coarse_mf, fine_ba, ref_ratio,
                                   /*coarse_value=*/1,
                                   /*fine_value=*/0);
Real nrm = coarse_mf.norminf(fine_mask);
```

## 整体串联

典型的 AMReX 单层级场设置从索引域和物理域元数据开始，构建有效网格分解，将该分解映射到 MPI ranks，分配分布式数据，然后使用 `MFIter` 迭代本地 FAB，并通过 `Array4` 访问值。

```cpp
int n_cell = 64;
int max_grid_size = 32;
int ncomp = 5;
int nghost = 2;

Box domain(IntVect(AMREX_D_DECL(0, 0, 0)),
           IntVect(AMREX_D_DECL(n_cell-1, n_cell-1, n_cell-1)));

RealBox rb({AMREX_D_DECL(0.0, 0.0, 0.0)},
           {AMREX_D_DECL(1.0, 1.0, 1.0)});

Array<int,AMREX_SPACEDIM> periodic{
    {AMREX_D_DECL(1, 1, 1)}
};

Geometry geom(domain, rb, CoordSys::cartesian, periodic);

BoxArray ba(domain);
ba.maxSize(max_grid_size);

DistributionMapping dm(ba);

MultiFab state(ba, dm, ncomp, nghost);
MultiFab rhs(ba, dm, ncomp, 0);
iMultiFab mask(ba, dm, 1, nghost);
```

此时，每个 rank 都有相同的 `BoxArray` 和 `DistributionMapping` 元数据。每个 rank 只为其拥有的 Box 分配了 `FArrayBox` 或 `IArrayBox` 对象。`BoxArray` 条目定义有效单元；`MultiFab` grow 向量决定更大的 FAB 分配 Box。`Geometry` 拥有填充 ghost cells 所需的周期性。

```cpp
state.setVal(0.0);
rhs.setVal(0.0);
mask.BuildMask(geom.Domain(), geom.periodicity(), 1, 0, -1, 2);

state.FillBoundary(geom.periodicity());
```

计算通常在本地 Box 上进行：

```cpp
for (MFIter mfi(state, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
    Box const& bx = mfi.tilebox();

    Array4<Real const> const s = state.const_array(mfi);
    Array4<Real> const r = rhs.array(mfi);

    auto const gd = geom.data();

    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
        Real vol = Geometry::Volume(IntVect(AMREX_D_DECL(i,j,k)), gd);
        for (int n = 0; n < r.nComp(); ++n) {
            r(i,j,k,n) = s(i,j,k,n) / vol;
        }
    });
}
```

当数据在布局之间移动时，AMReX 会计算 `BoxArray` 之间的交集，并使用源和目标 `DistributionMapping` 来选择本地复制或 MPI messages：

```cpp
BoxArray fine_ba = ba;
fine_ba.refine(2);
fine_ba.maxSize(max_grid_size);

DistributionMapping fine_dm(fine_ba);
MultiFab fine_state(fine_ba, fine_dm, ncomp, nghost);

fine_state.ParallelCopy(state, 0, 0, ncomp,
                        IntVect(0), IntVect(nghost),
                        IntVect(0), geom.periodicity());
```

需要牢记的主要不变量是：

- `Box` 边界是闭合的，并携带 index type。
- `BoxArray` 描述有效区域，而不是 ghost-grown FAB 范围。
- `DistributionMapping::ProcessorMap()[i]` 拥有 `BoxArray[i]`。
- `FabArray` 只分配本地 FAB，但知道全局布局。
- `BaseFab` 拥有或别名化一个连续的 component-last 数据块。
- `Array4` 是该数据块的非拥有视图，适合 kernels 使用。
- `Geometry` 拥有物理范围和周期性；当周期边界重要时，把它的 `periodicity()` 传给 `MultiFab`/`FabArray` 通信。

这些类共同清晰地分离了关注点：`IntVect`、`Box`、`RealBox` 和 `Geometry` 描述数据位于哪里；`BoxArray` 和 `DistributionMapping` 描述网格如何分解以及由谁拥有；`BaseFab`、`FArrayBox` 和 `IArrayBox` 存储一个 patch；`Array4` 将该 patch 暴露给 kernels；而 `FabArray`、`MultiFab` 和 `iMultiFab` 提供 AMReX 应用程序通用的分布式场抽象。
