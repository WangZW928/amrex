# AMReX Core Data Structures

## Table of Contents

1. [Overview](#overview)
2. [Relationship Diagram](#relationship-diagram)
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
14. [Putting It All Together](#putting-it-all-together)

## Overview

AMReX represents mesh data through a small set of composable classes. At the
bottom are integer and real coordinate helpers. `IntVect` names integer grid
locations, extents, grow vectors, refinement ratios, and nodal flags. `Box`
uses two `IntVect`s plus an `IndexType` to describe an inclusive rectangular
region in index space. `RealBox` describes the corresponding physical
coordinate extent, and `Geometry` binds a cell-centered problem-domain `Box` to
that physical extent, coordinate system, cell sizes, inverse cell sizes, and
periodicity.

On top of index geometry are layout classes. `BoxArray` is a reference-counted
collection of boxes. It is the valid-region layout for one AMR level or one
field layout. `DistributionMapping` is a reference-counted processor map with
one rank assignment per box. Together, `BoxArray` and `DistributionMapping`
define the global decomposition and ownership of a distributed array.

Data storage starts with `BaseFab<T>`, an owning or non-owning Fortran-ordered
array over one `Box` and a number of components. `FArrayBox` is
`BaseFab<Real>` plus floating-point I/O and diagnostics; `IArrayBox` is
`BaseFab<int>` plus integer I/O and operations. `Array4<T>` is not storage. It
is the lightweight kernel-facing view returned by `BaseFab::array()` and
`FabArray::array(mfi)` for `(i,j,k,n)` access.

`FabArray<FAB>` is the distributed collection layer. It stores the shared
`BoxArray`, the `DistributionMapping`, component count, ghost-cell width, and
the FABs local to the MPI rank. `MultiFab` derives from `FabArray<FArrayBox>`
and is the main real-valued field container. `iMultiFab` derives from
`FabArray<IArrayBox>` and is used for masks, tags, integer counts, owner data,
and similar integer fields.

The dominant usage pattern is:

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

## Relationship Diagram

> Open `amrex-data-structures-diagram.html` in a browser for an interactive SVG version.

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

### Definition

`IntVect` is the `AMREX_SPACEDIM` specialization of `IntVectND<dim>` in
`Src/Base/AMReX_IntVect.H`. It is a small integer vector whose key data member
is `int vect[dim]`. The class is annotated for host/device use, so it can be
used in CPU code and in GPU kernels. It has constructors from individual
integers, a scalar fill value, `int*`, `Vector<int>`, `Array<int,dim>`, and
`Dim3` for 1D, 2D, and 3D builds.

### Purpose

`IntVect` gives AMReX a dimension-independent way to express integer grid
coordinates and integer tuples. The same type represents a cell index, a box
lower or upper corner, a grow-cell vector, a refinement ratio, a blocking
factor, a maximum grid size, or an index-type flag where `0` means cell-centered
and `1` means nodal in a direction.

### Key Methods/API

Common methods include `operator[]`, `getVect()`, `begin()`, `end()`,
`toArray()`, and `dim3()` for data access and conversion. Comparisons include
lexicographic operators plus componentwise predicates such as `allLT`, `allLE`,
`allGT`, and `allGE`. Arithmetic is componentwise: `+`, `-`, `*`, `/`, scalar
versions of those operators, `min`, `max`, `scale`, `shift`, `diagShift`,
`reflect`, and `coarsen`. Convenience factories include `TheZeroVector()`,
`TheUnitVector()`, `TheDimensionVector(d)`, `TheNodeVector()`, and
`TheCellVector()`.

### Relationships

`Box` stores two `IntVect`s for bounds and an `IndexType`, which itself is
often represented as an `IntVect`-like flag. `Geometry` uses `IntVect` for
refinement/coarsening ratios and for periodic lengths. `BoxArray`,
`FabArray`, `MultiFab`, and iterators use `IntVect` for grow widths and tile
sizes. `Array4` stores bounds in `IntVectND<4>`, but exposes `Dim3` and
`IntVect`-style access in normal 1D, 2D, and 3D kernels.

### Typical Use Cases

Use `IntVect` whenever a value has one integer per spatial dimension:

```cpp
IntVect lo(AMREX_D_DECL(0, 0, 0));
IntVect hi(AMREX_D_DECL(63, 63, 63));
IntVect ng(2);
IntVect xface(AMREX_D_DECL(1, 0, 0)); // nodal in x, cell-centered elsewhere
```

It is also the normal type for refinement ratios, e.g. `geom.refine(IntVect(2))`,
and for tiling choices such as `MFIter mfi(mf, IntVect(AMREX_D_DECL(1024000,8,8)))`.

## Box

### Definition

`Box` is the `AMREX_SPACEDIM` alias of `BoxND<dim>` in
`Src/Base/AMReX_Box.H`, with implementation support in `AMReX_Box.cpp`.
Its key members are `IntVectND<dim> smallend`, `IntVectND<dim> bigend`, and
`IndexTypeND<dim> btype`. Bounds are inclusive. The default constructor creates
an invalid box with `smallend > bigend`; `ok()` tests validity.

The template parameter is the dimension. In normal application code, the alias
`Box` follows the configured `AMREX_SPACEDIM`.

### Purpose

`Box` is AMReX's rectangular index-space primitive. It represents the discrete
region over which arrays are allocated and kernels run. Unlike a simple pair of
corners, a `Box` also records centering. A direction can be cell-centered or
node-centered. Converting a cell-centered box to nodes extends the high end by
one in that direction; converting back reduces it. This is what lets a
cell-centered state and face-centered flux fields share an index-space model
without ambiguous off-by-one conventions.

### Key Methods/API

Important query methods are `smallEnd()`, `bigEnd()`, `loVect()`, `hiVect()`,
`ixType()`, `type()`, `length()`, `size()`, `numPts()`, `volume()`,
`cellCentered()`, `contains()`, `strictly_contains()`, `intersects()`,
`sameType()`, and `sameSize()`. The `index(IntVect)` and `atOffset(Long)`
methods map between multidimensional indices and linear offsets in the order
used by FAB data.

Important mutators and free operations include `shift`, `shiftHalf`, `convert`,
`surroundingNodes`, `enclosedCells`, `grow`, `growLo`, `growHi`, `refine`,
`coarsen`, `chop`, `minBox`, and intersection with `operator&` or
`operator&=`. The class also provides `iterator()` for simple point iteration.

### Relationships

`Box` uses `IntVect` for coordinates. `BoxArray` is a collection of boxes.
`BaseFab<T>` owns data on one `Box`. `FabArrayBase::box(K)` returns the valid
box from the `BoxArray`, while `FabArrayBase::fabbox(K)` returns the grown
region actually allocated for ghost cells. `Geometry` stores the cell-centered
problem-domain `Box`. `Array4` can be constructed from a `Box` plus a data
pointer and component count.

### Typical Use Cases

Use `Box` to define domains, valid grid patches, grown ghost regions, or face
layouts:

```cpp
Box cell_box(IntVect(AMREX_D_DECL(8,8,16)),
             IntVect(AMREX_D_DECL(15,15,31)));

Box xface_box = amrex::surroundingNodes(cell_box, 0);
Box grown = amrex::grow(cell_box, 2);
Box overlap = grown & geom.Domain();
```

For kernel work, the valid box or tile box controls the loop bounds:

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

### Definition

`RealBox` is defined in `Src/Base/AMReX_RealBox.H` and implemented in
`AMReX_RealBox.cpp`. It stores two arrays, `Real xlo[AMREX_SPACEDIM]` and
`Real xhi[AMREX_SPACEDIM]`. Constructors accept raw `Real*` endpoints,
`std::array<Real,AMREX_SPACEDIM>`, explicit dimension-specific values, or a
`Box` plus cell spacing and physical base location.

### Purpose

`RealBox` describes a rectangular physical-coordinate region, typically the
problem domain. It separates physical coordinates from integer index space.
For example, a domain box might be `0:63` in x while the physical extent is
`[0.0, 1.0]`.

### Key Methods/API

The core API is deliberately small: `lo()`, `hi()`, `lo(dir)`, `hi(dir)`,
`length(dir)`, setters for low/high endpoints, `ok()`, `volume()`,
`contains(point, eps)`, `contains(RealBox, eps)`, `intersects()`, stream I/O,
and `AlmostEqual`.

### Relationships

`Geometry` owns a `RealBox` as its `prob_domain`. The `RealBox` is used with
the integer `Geometry::Domain()` to compute `dx` and `inv_dx`. Particle logic
and physical boundary logic use those physical bounds when mapping between
positions and cells.

### Typical Use Cases

Construct one while defining a `Geometry`, or use it to query physical extents:

```cpp
RealBox rb({AMREX_D_DECL(0.0, 0.0, 0.0)},
           {AMREX_D_DECL(1.0, 1.0, 1.0)});
Geometry geom(domain, rb, CoordSys::cartesian, is_periodic.data());

Real dx0 = geom.ProbLength(0) / geom.Domain().length(0);
```

## Geometry

### Definition

`Geometry` is defined in `Src/Base/AMReX_Geometry.H` and derives from
`CoordSys`. Its important data members are a `RealBox prob_domain`, a
cell-centered `Box domain`, `bool is_periodic[AMREX_SPACEDIM]`, roundoff-safe
particle bounds, and coordinate-system data inherited from `CoordSys`, including
`dx`, `inv_dx`, and `c_sys`. Constructors and `define` accept a domain `Box`, an
optional or explicit `RealBox`, coordinate system, and periodicity flags.

### Purpose

`Geometry` is the bridge between integer mesh layout and physical space. It
answers: what is the physical problem extent, what is the discrete domain, what
coordinate system is used, what are the cell sizes, and which directions are
periodic? `MultiFab` deliberately does not own periodicity information; callers
pass `geom.periodicity()` into communication routines when periodic wrapping is
needed.

### Key Methods/API

Important queries include `Domain()`, `ProbDomain()`, `ProbLo()`, `ProbHi()`,
`ProbLength()`, `ProbSize()`, `CellSize()`, `InvCellSize()`,
`isPeriodic(dir)`, `isAnyPeriodic()`, `isAllPeriodic()`, `period(dir)`,
`periodicity()`, and `data()`. Mutating operations include `define`,
`ProbDomain`, `Domain`, `setPeriodicity`, `coarsen`, and `refine`.

Geometry also provides metric helpers: `GetVolume`, `GetFaceArea`, `GetDLogA`,
and the static device-callable `Volume(IntVect, GeometryData)`. Periodic helper
methods include `periodicShift`, `growNonPeriodicDomain`, and
`growPeriodicDomain`.

### Relationships

`Geometry` composes `Box` and `RealBox`. It uses `IntVect` for periodic lengths
and refinement/coarsening. It fills `MultiFab` or `FArrayBox` objects with
volumes and face areas, and supplies `Periodicity` objects to `FabArray`
communication such as `FillBoundary`, `ParallelCopy`, `EnforcePeriodicity`,
`OverrideSync`, and `SumBoundary`.

### Typical Use Cases

Each AMR level usually has one `Geometry`. Linear solvers and AMR drivers often
take `Vector<Geometry>`, `Vector<BoxArray>`, and `Vector<DistributionMapping>`
because they operate across levels.

```cpp
Geometry geom(domain, &real_box, CoordSys::cartesian, is_periodic.data());

MultiFab phi(ba, dm, 1, 1);
phi.FillBoundary(geom.periodicity());

MultiFab volume(ba, dm, 1, 0);
geom.GetVolume(volume);
```

## BoxArray

### Definition

`BoxArray` is defined in `Src/Base/AMReX_BoxArray.H` and implemented in
`AMReX_BoxArray.cpp`. It stores a `std::shared_ptr<BARef> m_ref` and a
`BATransformer m_bat`. `BARef` holds the underlying vector of boxes, while the
transformer records index-type and coarsening transformations. Public accessors
return transformed boxes, while storage may be kept in a canonical form.

### Purpose

`BoxArray` is the layout of rectangular valid regions for one mesh level or
field. It lets AMReX carry a global decomposition as cheap, shared metadata:
all MPI ranks know the global list of boxes, but only ranks selected by the
`DistributionMapping` allocate data. Reference counting makes it cheap to pass
layouts around and to check whether two objects share the same layout.

### Key Methods/API

Construction supports an empty array, a single `Box`, a fixed size, raw box
arrays, and `BoxList`. Key methods are `define`, `clear`, `resize`, `size`,
`empty`, `numPts`, `operator[]`, `get`, `getCellCenteredBox`, `ok`,
`isDisjoint`, `CellEqual`, `ixType`, `crseRatio`, and `SameRefs`.

Layout transformations include `maxSize`, `minmaxSize`, `refine`, `coarsen`,
`grow`, `growLo`, `growHi`, `surroundingNodes`, `enclosedCells`, `convert`,
and `shift`. Query methods include `contains`, `intersects`, `intersections`,
`minimalBox`, `complementIn`, `removeOverlap`, `boxList`, `simplified`, and
`clear_hash_bin`. Intersection methods are especially important for
communication metadata and ghost-cell fills.

### Relationships

`BoxArray` is a collection of `Box` objects. `FabArrayBase` stores a
`BoxArray` as the valid-region layout and uses it with `DistributionMapping`.
`MultiFab`, `iMultiFab`, particles, and linear solvers all take `BoxArray`
arguments. `Geometry::Domain()` is commonly used to seed the coarse-level
`BoxArray`, and then `maxSize` chops the domain into grids.

### Typical Use Cases

Create a domain covering, split it into manageable grids, and convert it for
staggered fields:

```cpp
BoxArray ba(geom.Domain());
ba.maxSize(IntVect(AMREX_D_DECL(32, 32, 32)));

BoxArray xba = amrex::convert(ba, IntVect(AMREX_D_DECL(1, 0, 0)));
MultiFab state(ba,  dm, ncomp, nghost);
MultiFab xflux(xba, dm, ncomp, 0);
```

Use `intersections` when implementing algorithms that must discover which
patches overlap a query region.

## DistributionMapping

### Definition

`DistributionMapping` is defined in `Src/Base/AMReX_DistributionMapping.H` and
implemented in `AMReX_DistributionMapping.cpp`. It stores a
`std::shared_ptr<Ref> m_ref`. `Ref` contains `Vector<int> m_pmap`, the rank for
each global box, plus local index and ownership metadata used by `FabArray`.
The main strategy enum is `UNDEFINED`, `ROUNDROBIN`, `KNAPSACK`, `SFC`, and
`RRSFC`; the default strategy is initialized from AMReX parameters and defaults
to space-filling curve behavior.

### Purpose

`DistributionMapping` separates "what boxes exist" from "which rank owns each
box." That separation allows the same `BoxArray` to be redistributed for load
balancing, checkpoint/restart, remapping, and subtask workflows without changing
the logical mesh geometry.

### Key Methods/API

Construction supports an explicit processor map, a `BoxArray`, and default
construction followed by `define`. The essential queries are `ProcessorMap()`,
`operator[](ibox)`, `size`, `empty`, `capacity`, `linkCount`, equality, and
`SameRefs`.

Load-balancing APIs include `SFCProcessorMap`, `KnapSackProcessorMap`,
`RoundRobinProcessorMap`, static builders `makeSFC`, `makeKnapSack`,
`makeRoundRobin`, and `ComputeDistributionMappingEfficiency`. Strategy control
is exposed through static `strategy()` and `SFC_Threshold()`; startup reads
parameters such as `DistributionMapping.strategy`,
`DistributionMapping.efficiency`, and `DistributionMapping.sfc_threshold`.
`MakeSimilarDM` constructs a mapping for a new `BoxArray` based on overlap with
an existing `MultiFab` or source layout.

### Relationships

Every `FabArray` has a `DistributionMapping`. `FabArrayBase::IndexArray()` is
derived from it and lists the global box indices local to the current rank.
`MultiFab` and `iMultiFab` constructors require both a `BoxArray` and a
`DistributionMapping`. Load-balancing routines often compute costs from a
`MultiFab` and return a new `DistributionMapping`.

### Typical Use Cases

Most applications build a distribution map from the current box layout:

```cpp
BoxArray ba(geom.Domain());
ba.maxSize(max_grid_size);
DistributionMapping dm(ba);
MultiFab state(ba, dm, ncomp, nghost);
```

For adaptive or imbalanced problems, compute a new map from weights and
redistribute:

```cpp
DistributionMapping new_dm = DistributionMapping::makeSFC(cost_mf);
MultiFab balanced(ba, new_dm, state.nComp(), state.nGrowVect());
balanced.ParallelCopy(state, 0, 0, state.nComp(),
                      IntVect(0), balanced.nGrowVect(),
                      geom.periodicity());
```

## Array4

### Definition

`Array4<T>` is an alias in `Src/Base/AMReX_Array4.H`:

```cpp
template<typename T>
using Array4 = ArrayND<T, 4, true>;
```

`ArrayND<T,N,last_dim_component>` stores `T* p`, stride metadata, and
half-open bounds `begin` and `end`. For `Array4`, the first three dimensions
are spatial and the fourth dimension is component index. The template parameter
`T` can be `Real`, `int`, `Real const`, or another supported value type.

### Purpose

`Array4` is the kernel-access view for AMReX FAB data. It does not allocate,
free, resize, or own memory. It simply converts `(i,j,k,n)` coordinates into a
linear offset into memory owned by `BaseFab`, `FArrayBox`, `IArrayBox`, or a
`FabArray` specialization. It is trivially copyable and designed to be passed
by value into GPU kernels.

### Key Methods/API

The core methods are `operator()(i,j,k)` for component zero,
`operator()(i,j,k,n)` for explicit component access, `operator()(IntVect, n)`,
`ptr`, `dataPtr`, `nComp`, `contains`, `ok`, and component-slicing
constructors. Bounds checking is available in debug or `AMREX_BOUND_CHECK`
builds.

The memory layout is Fortran-style with `i` fastest, then `j`, then `k`, and
component `n` slowest:

```text
offset = (i - ilo)
       + (j - jlo) * nx
       + (k - klo) * nx * ny
       + n         * nx * ny * nz
```

For 1D and 2D builds, the missing spatial indices are conventionally passed as
zero. AMReX launch helpers supply zero for unused dimensions in the usual
`ParallelFor(Box, lambda)` path.

### Relationships

`BaseFab::array()` and `BaseFab::const_array()` create `Array4` views over one
FAB. `FabArray::array(mfi)` and `FabArray::const_array(mfi)` forward to the
current FAB. `MultiFab` therefore uses `Array4<Real>` and
`Array4<Real const>`; `iMultiFab` uses `Array4<int>` and
`Array4<int const>`.

### Typical Use Cases

Use `Array4` inside loops and kernels, not as a long-lived owner:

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

The const qualification matters: `Array4<Real const>` means the pointed-to data
is read-only, while `Array4<Real> const` means the view object itself is not
reassigned.

## BaseFab

### Definition

`BaseFab<T>` is defined in `Src/Base/AMReX_BaseFab.H` and implemented partly in
`AMReX_BaseFab.cpp` and inline headers. It derives from `DataAllocator`. Its
important state includes a `Box domain`, an integer component count `nvar`, a
data pointer `dptr`, allocation size metadata, ownership flags, and the arena
used for storage. The template parameter `T` is the element type.

### Purpose

`BaseFab<T>` is the basic Fortran Array Box: a rectangular block of data with
one or more components at each point. It solves the single-patch storage
problem. It owns or aliases contiguous memory for `domain.numPts() * nComp()`
values and provides operations over the full box or subboxes. It intentionally
does not know whether data are valid cells or ghost cells; it only knows the
box over which it is defined.

### Key Methods/API

Construction supports empty, allocated, non-allocated, alias, non-owning raw
pointer, and `Array4`-backed forms. Copy construction and copy assignment are
deleted to avoid accidental expensive copies; move operations are supported.

Important methods include `resize`, `clear`, `release`, `nBytes`,
`nBytesOwned`, `nComp`, `numPts`, `size`, `box`, `length`, `smallEnd`,
`bigEnd`, `loVect`, `hiVect`, `contains`, `isAllocated`, `dataPtr`, `array`,
`const_array`, and element `operator()(IntVect, comp)`. Data operations include
`setVal`, `setComplement`, `copy`, `copyToMem`, `copyFromMem`, `addFromMem`,
`norm`, `min`, `max`, `minmax`, `maxabs`, `sum`, `invert`, `negate`, `plus`,
`minus`, `mult`, `divide`, `protected_divide`, `saxpy`, `xpay`, `addproduct`,
`linInterp`, `linComb`, `dot`, and mask-building helpers such as `maskLT`.

### Relationships

`FArrayBox` derives from `BaseFab<Real>`. `IArrayBox` derives from
`BaseFab<int>`. `FabArray<FAB>` usually stores a derived `BaseFab` type and
uses factory objects to allocate the local FABs. `Array4` is the lightweight
view returned by a `BaseFab`. `Box` defines the extent; `Arena` and
`DataAllocator` define memory placement and ownership.

### Typical Use Cases

Most users encounter `BaseFab` through `FArrayBox` or `IArrayBox` inside a
`MultiFab`, but direct use is common for temporaries or local kernels:

```cpp
FArrayBox fab(grown_box, ncomp);
fab.setVal(0.0);

Array4<Real> const a = fab.array();
ParallelFor(valid_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
    a(i,j,k,0) = 2.0;
});
```

Aliasing is useful for component views:

```cpp
FArrayBox all(box, 4);
FArrayBox pressure(all, amrex::make_alias, 3, 1);
```

The alias does not own memory and must not outlive the original FAB.

## FabArray

### Definition

`FabArray<FAB>` is defined in `Src/Base/AMReX_FabArray.H` and implemented in
`AMReX_FabArray.cpp` plus communication inline headers. It derives from
`FabArrayBase`, which stores `BoxArray boxarray`, `DistributionMapping
distributionMap`, `Vector<int> indexArray`, `IntVect n_grow`, and `int n_comp`.
`FabArray<FAB>` adds the `FabFactory<FAB>`, a `DataAllocator`, optional
single-chunk allocation state, `std::vector<FAB*> m_fabs_v` for local FABs,
cached `MultiArray4` views, and memory/profiling tags.

The template parameter `FAB` is commonly `FArrayBox`, `IArrayBox`, or another
`BaseFab<T>`-like type, although the class can support other FAB-like
structures.

### Purpose

`FabArray` is the distributed array layer. It represents data on all boxes in a
global `BoxArray`, but each MPI rank allocates only the FABs it owns according
to the `DistributionMapping`. It also owns the communication machinery for
ghost-cell fills, copies between different layouts, nodal synchronization,
periodic enforcement, and masks.

### Key Methods/API

Construction and definition mirror `MultiFab`: pass a `BoxArray`, a
`DistributionMapping`, component count, grow vector or scalar grow width,
`MFInfo`, and a `FabFactory`. Query methods inherited from `FabArrayBase`
include `boxArray`, `DistributionMap`, `nComp`, `nGrow`, `nGrowVect`, `ixType`,
`box(K)`, `fabbox(K)`, `size`, `local_size`, `IndexArray`, `localindex`,
`is_nodal`, and `is_cell_centered`.

Data access methods include `operator[](MFIter)`, `operator[](K)`, `get`,
`fabPtr`, `atLocalIdx`, `array(mfi)`, `const_array(mfi)`, `arrays()`, and
`const_arrays()`. Ownership hooks include `setFab`, `release`, and `clear`.
Local data operations include `setVal`, `LocalCopy`, `LocalAdd`, `abs`, `plus`,
`mult`, `invert`, `setBndry`, `setDomainBndry`, `sum`, and `copyTo`.

Communication operations are central: `FillBoundary`, `FillBoundary_nowait`,
`FillBoundary_finish`, `ParallelCopy`, `ParallelCopy_nowait`,
`ParallelCopy_finish`, `ParallelAdd`, `ParallelCopyToGhost`, `Redistribute`,
`FillBoundaryAndSync`, `OverrideSync`, `SumBoundary`, `EnforcePeriodicity`, and
`BuildMask`.

### Relationships

`FabArray` composes `BoxArray` and `DistributionMapping`; it stores local
instances of the `FAB` template type. `MFIter` iterates over the local FABs.
`Array4` views are produced from each `BaseFab`-like FAB. `Geometry` supplies
domain and periodicity information to communication and boundary methods.
`MultiFab` and `iMultiFab` derive from concrete `FabArray` instantiations.

### Typical Use Cases

Application code usually uses `MultiFab`, but custom FAB arrays use the same
pattern:

```cpp
FabArray<FArrayBox> fa(ba, dm, ncomp, IntVect(nghost));

for (MFIter mfi(fa); mfi.isValid(); ++mfi) {
    Box const& bx = mfi.validbox();
    Array4<Real> const a = fa.array(mfi);
    // operate on bx
}

fa.FillBoundary(geom.periodicity());
```

The distinction between `box(K)` and `fabbox(K)` matters: `box(K)` is the valid
region from the `BoxArray`, while `fabbox(K)` includes grow cells.

## MultiFab

### Definition

`MultiFab` is defined in `Src/Base/AMReX_MultiFab.H` and implemented in
`AMReX_MultiFab.cpp`. It publicly derives from `FabArray<FArrayBox>`, and
`FArrayBox` publicly derives from `BaseFab<Real>`. Constructors create an empty
object, an object with a default arena, a full data object from `BoxArray`,
`DistributionMapping`, component count, and grow cells, or an alias of an
existing `MultiFab` over a component interval.

### Purpose

`MultiFab` is AMReX's workhorse real-valued field container. It stores cell,
node, edge, or face data over a union of boxes, distributed across MPI ranks
and optionally allocated in GPU-aware arenas. It provides the operations needed
by finite-volume, finite-difference, embedded-boundary, particle-mesh, and
linear-solver workflows: initialization, arithmetic, reductions,
communication, synchronization, masking, and kernel access.

### Key Methods/API

In addition to the inherited `FabArray` API, `MultiFab` adds real-valued
reductions and arithmetic. Important instance methods include assignment from
`Real`, `min`, `max`, `norm0`/`norminf`, `norm1`, `norm2`, `sum`, and variants
that operate over regions, ghost cells, masks, or multiple components. Static
utility methods in `MultiFab` include common component-range operations such as
`Copy`, `Add`, `Subtract`, `Multiply`, `Divide`, `Saxpy`, `LinComb`, and dot
products. Communication still comes from `FabArray`: `FillBoundary`,
`ParallelCopy`, `OverrideSync`, and related routines.

### Relationships

`MultiFab` is `FabArray<FArrayBox>`. Each local `FArrayBox` is a
`BaseFab<Real>` defined over a box grown from its valid `BoxArray` entry by
`nGrowVect()`. `MultiFab` uses `Array4<Real>` for kernel writes and
`Array4<Real const>` for reads. `Geometry` supplies periodicity and physical
metric data. `iMultiFab` masks are accepted by many `MultiFab` norm and sync
operations.

### Typical Use Cases

Use `MultiFab` for solution state, RHS arrays, coefficients, fluxes, source
terms, plotfile data, temporary residuals, and solver vectors:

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

For face-centered finite-volume fluxes, construct converted layouts:

```cpp
Array<MultiFab, AMREX_SPACEDIM> flux;
for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
    BoxArray face_ba = amrex::convert(ba, IntVect::TheDimensionVector(dir));
    flux[dir].define(face_ba, dm, ncomp, 0);
}
```

## iMultiFab

### Definition

`iMultiFab` is defined in `Src/Base/AMReX_iMultiFab.H` and implemented in
`AMReX_iMultiFab.cpp`. It publicly derives from `FabArray<IArrayBox>`, and
`IArrayBox` derives from `BaseFab<int>`. Like `MultiFab`, it supports empty,
arena, fully defined, and component-alias constructors. Copy construction and
copy assignment are deleted; moves are allowed.

### Purpose

`iMultiFab` is the integer companion to `MultiFab`. It stores integer data over
the same distributed box layouts. It is the natural representation for masks,
flags, owner arrays, refinement tags after conversion, particle deposition
counts, overset masks, and any integer field that needs the same MPI/layout
behavior as real-valued state.

### Key Methods/API

It inherits the `FabArray<IArrayBox>` access and communication API, including
`array(mfi)`, `const_array(mfi)`, `FillBoundary`, `ParallelCopy`, and
`BuildMask`. Its own additions include assignment from `int`, `min`, `max`,
`sum`, and integer arithmetic helpers such as `plus`. `IArrayBox` provides the
single-FAB integer storage and I/O layer.

### Relationships

`iMultiFab` shares the same layout model as `MultiFab`: `BoxArray` plus
`DistributionMapping` plus `nComp` plus grow cells. It often acts as a mask for
`MultiFab` operations. Examples in the AMReX documentation include point masks
from `BuildMask`, fine masks from `makeFineMask`, overset masks for linear
solvers, and owner masks for nodal synchronization.

### Typical Use Cases

Build masks over a level:

```cpp
iMultiFab mask(ba, dm, 1, nghost);
mask.BuildMask(geom.Domain(), geom.periodicity(),
               10,  // ghost covered by valid cells
               11,  // ghost not covered
               12,  // physical boundary
               13); // interior valid cells
```

Use a mask to exclude fine-covered coarse cells:

```cpp
iMultiFab fine_mask = makeFineMask(coarse_mf, fine_ba, ref_ratio,
                                   /*coarse_value=*/1,
                                   /*fine_value=*/0);
Real nrm = coarse_mf.norminf(fine_mask);
```

## Putting It All Together

A typical AMReX single-level field setup starts with index and physical domain
metadata, builds a valid-grid decomposition, maps that decomposition to MPI
ranks, allocates distributed data, then iterates over local FABs with `MFIter`
and accesses values through `Array4`.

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

At this point every rank has the same `BoxArray` and `DistributionMapping`
metadata. Each rank has allocated only the `FArrayBox` or `IArrayBox` objects
for the boxes it owns. The `BoxArray` entries define valid cells; the `MultiFab`
grow vector determines the larger FAB allocation boxes. `Geometry` owns the
periodicity needed to fill ghost cells.

```cpp
state.setVal(0.0);
rhs.setVal(0.0);
mask.BuildMask(geom.Domain(), geom.periodicity(), 1, 0, -1, 2);

state.FillBoundary(geom.periodicity());
```

Computation usually proceeds over local boxes:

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

When data move between layouts, AMReX computes intersections between
`BoxArray`s and uses the source and destination `DistributionMapping`s to choose
local copies or MPI messages:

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

The main invariants to keep straight are:

- `Box` bounds are inclusive and carry index type.
- `BoxArray` describes valid regions, not ghost-grown FAB extents.
- `DistributionMapping::ProcessorMap()[i]` owns `BoxArray[i]`.
- `FabArray` allocates only local FABs but knows the global layout.
- `BaseFab` owns or aliases one contiguous component-last data block.
- `Array4` is a non-owning view into that block, suitable for kernels.
- `Geometry` owns physical extent and periodicity; pass its `periodicity()` to
  `MultiFab`/`FabArray` communication when periodic boundaries matter.

Together, these classes separate concerns cleanly: `IntVect`, `Box`, `RealBox`,
and `Geometry` describe where the data live; `BoxArray` and
`DistributionMapping` describe how the grid is decomposed and owned;
`BaseFab`, `FArrayBox`, and `IArrayBox` store one patch; `Array4` exposes that
patch to kernels; and `FabArray`, `MultiFab`, and `iMultiFab` provide the
distributed field abstraction used throughout AMReX applications.
