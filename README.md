# Pecania

<p align="center">
  <img src="misc/logo/pecania.svg" width="320" alt="Pecania logo depicting the Ojiig fisher constellation as a triangular mesh">
</p>

Pecania is a WESL package for building, querying and editing triangle meshes on the GPU. Import functions into your own shader from the [domain](#find-a-module) that covers your task, or use the [compute entry points](https://phayes.github.io/pecania/reference/kernels.html). The application owns the buffers and decides when to publish results.

Read [the Pecania book](https://phayes.github.io/pecania/) for the full WESL reference, or [build it](#build-the-book) locally.

## Count one mesh per workgroup

Save this as `shaders/count.wesl` in a consumer project. Link with `mesh_read_only = true`. Dispatch one linear workgroup per validated mesh, bind one output record per mesh and reserve two ordinary scratch words per lane.

<!-- ANCHOR: count -->
```wesl
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import pecania::mesh::summary::{SummaryReport, summarize_mesh};

@group(0) @binding(0) var<storage, read_write> results: array<SummaryReport>;
@group(0) @binding(1) var<storage, read> mesh: array<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn count(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if group.x >= arrayLength(&results) { return; }
    let summary = summarize_mesh(&mesh, group.x, ctx);
    if ctx.index == 0u { results[group.x] = summary; }
}
```
<!-- ANCHOR_END: count -->

Every lane participates in the collective. One lane writes the report. Check `summary.status == SUMMARY_READY` before using its counts. The [summary function](https://phayes.github.io/pecania/reference/mesh/summary.html#summarize_mesh) checks descriptor bounds. Validate connectivity separately when accepting external data.

## Use the package

Register `pecania`, `nibe_gpu` and `workgroup` with the same resolver. The checkout's [wesl.toml](wesl.toml) points to sibling Nibe and workgroup projects. The [Cargo registration example](docs/host.md) uses the versions resolved by Cargo and works without the GPU bindings.

The shaders pass storage pointers to functions. Use the [pinned wgpu and Naga fork](Cargo.toml) or a compatible compiler. Initialize workgroup memory, specialize a single shared lane count and configure [strict arithmetic on Metal](docs/numerical_contract.md). If you use an NVIDIA GPU, review the [known driver issues](docs/known_issues.md).

| Task | Starting points |
| --- | --- |
| Weld vertices | [Exact positions, seam tags and keys](docs/welding.md), [kernel](https://phayes.github.io/pecania/reference/kernels/mesh/weld.html) |
| Build and check topology | [Packed layout](https://phayes.github.io/pecania/reference/mesh/layout.html), [construction](https://phayes.github.io/pecania/reference/mesh/build.html), [validation](https://phayes.github.io/pecania/reference/topology/validate.html), [two-mesh test](tests/niffer/mesh/build.test.wesl) |
| Sample a projected mesh | [Integer lattice coverage, single-writer ownership, normalized weights, scalar interpolation and gradients](https://phayes.github.io/pecania/reference/geom/lattice.html), [split-square examples](tests/niffer/geom/lattice.test.wesl) |
| Walk incident elements | [Queries](https://phayes.github.io/pecania/reference/mesh/query.html), [boundaries](examples/shaders/workgroup_boundaries.wesl), [components](examples/shaders/workgroup_components.wesl) |
| Change connectivity | [Flips](examples/shaders/workgroup.wesl), [split and retry](examples/shaders/split.wesl), [contraction](examples/shaders/contract.wesl), [legalization](examples/shaders/workgroup_legalize.wesl) |
| Process a surface | [Smoothing](examples/shaders/workgroup_smooth.wesl), [curvature](examples/shaders/workgroup_curvature.wesl), [simplification](docs/surface_simplification.md), [remeshing](examples/shaders/workgroup_remeshing.wesl) |
| Prepare large meshes for drawing | [Meshlets and levels of detail](docs/meshlets.md), [choosing what to draw](https://phayes.github.io/pecania/reference/meshlets/cull.html), [compression](docs/meshlets.md#compress-meshlets) |
| Query or combine solids | [Prepared geometry](examples/shaders/workgroup_prepared.wesl), [Booleans](docs/mesh_booleans.md), [fused dispatch](docs/boolean_dispatch.md), [field extraction and dual contouring](docs/field_extraction.md), [large grids](docs/field_extraction.md#device-wide-extraction) |

### Find a module

Modules are grouped by subject. Import `summarize_mesh` from `pecania::mesh::summary`, for example.

| Domain | Contents |
| --- | --- |
| [`mesh`](https://phayes.github.io/pecania/reference/mesh.html) | Packed mesh layout, construction, welding, positions and local queries |
| [`topology`](https://phayes.github.io/pecania/reference/topology.html) | Validation, boundaries, components, regions and edge and face records |
| [`edit`](https://phayes.github.io/pecania/reference/edit.html) | Flips, splits, insertion, contraction, legalization and row removal |
| [`geom`](https://phayes.github.io/pecania/reference/geom.html) | Triangle measurements, exact contact and intersection tests, projection and lattices |
| [`surface`](https://phayes.github.io/pecania/reference/surface.html) | Curvature, smoothing, relaxation and projection onto a captured surface |
| [`simplification`](https://phayes.github.io/pecania/reference/simplification.html) | Simplification and its error quadrics |
| [`meshlets`](https://phayes.github.io/pecania/reference/meshlets.html) | Splitting a surface into small pieces that are drawn as units, with levels of detail and compression |
| [`remeshing`](https://phayes.github.io/pecania/reference/remeshing.html) | Uniform remeshing with trial edits |
| [`spatial`](https://phayes.github.io/pecania/reference/spatial.html) | Prepared geometry, nearest, ray and box queries, box trees, signed distance and solid checks |
| [`field`](https://phayes.github.io/pecania/reference/field.html) | Sampled fields, contouring, dual contouring and field composition |
| [`boolean`](https://phayes.github.io/pecania/reference/boolean.html) | Mesh Booleans, from candidate pairs to the finished boundary |
| [`patches`](https://phayes.github.io/pecania/reference/patches.html) | Meshes stored as patches in an arena |
| [`parallel`](https://phayes.github.io/pecania/reference/parallel.html) | Dispatch grids and prefix sums |
| [`kernels`](https://phayes.github.io/pecania/reference/kernels.html) | Ready-made compute entry points, grouped by the same domains |

During edits, one workgroup owns each mesh. Give it disjoint topology, claim, edit and attribute ranges. Keep local IDs separate from absolute attribute bases. Order dependent dispatches and compare revisions before reusing a derived result. See [calling conventions](docs/calling.md), [workgroup parallelism](docs/workgroup_parallelism.md) and [the roadmap](ROADMAP.md).

## Build the book

Install the tools once, then regenerate the reference and build from the repository root.

```sh
cargo install --locked mdbook@0.5.4 rust-script@0.36.0
rust-script docs/scripts/build_docs.rs
mdbook build docs
```

Open `target/book/index.html` or run `mdbook serve docs`. The [generator](docs/scripts/build_docs.rs) reads `//!` module introductions and `///` comments on declarations and fields in `shaders/`. Keep implementation notes in `//` comments.

Use `private` for helpers local to one module. Put helpers shared between modules in the domain's `internal/` folder, which the reference omits. Import other modules as `package::domain::module`. WESL 0.6.0 requires `public` on declarations shared between modules when linking Pecania as a dependency.

## Test shaders

Use [Niffer](https://github.com/phayes/niffer) with per-module compile variants, typed storage fixtures and strict Metal math. For local development, keep `pecania`, `niffer`, `nibe` and `workgroup` side by side. From this checkout run

```sh
cargo install --locked --path ../niffer
niffer check
niffer test
niffer test mesh::build
```

[`niffer.toml`](niffer.toml) compiles the example and test consumers with their feature settings. Only the functions in [tests/niffer](tests/niffer) execute. Their folders match the shader domains, with shared setup in `support/` and tests of external packages and examples in `integration/`. Collective tests run at 1, 3, 64, 128 and 256 lanes. See [fixture provenance](tests/fixtures/README.md).

The verification script needs Python 3.11+, Cargo and Niffer. The shader suite also needs Tint. The GPU suite includes a host integration test that requires 20 storage buffers per stage.

```sh
python3 tools/check.py shaders
python3 tools/check.py gpu
python3 tools/check.py rust
```

To add or change a function, follow the [contributor guide](docs/contributing.md).

## Optional Rust bindings

The default Cargo feature set registers shader sources. Enable `workgroup-gpu` for wgpu buffers, dispatches and readback. The [host guide](docs/host.md) covers GPU construction and migration from CPU uploads.

```sh
cargo run --release --features workgroup-gpu --example summary
```

[BSD-2-Clause](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES)
