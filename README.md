# Pecania

<p align="center">
  <img src="misc/logo/pecania.svg" width="320" alt="Pecania logo depicting the Ojiig fisher constellation as a triangular mesh">
</p>

Pecania is a [WESL](https://wesl-lang.dev) library for building, querying and editing triangle meshes on the GPU. Import its functions into your own shaders, or dispatch its ready-made compute kernels.

**[Read the Pecania book](https://phayes.github.io/pecania/)** for the full reference.

## Count one mesh per workgroup

This shader counts the vertices, edges and faces of each mesh in a batch.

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

See [`summarize_mesh`](https://phayes.github.io/pecania/reference/mesh/summary.html#summarize_mesh) for its requirements and results.

## Get started

Follow the [Rust setup guide](docs/host.md) to add Pecania to a project and link this shader. Pecania needs the [wgpu fork pinned in Cargo.toml](Cargo.toml) or another compiler that lets functions take storage pointers.

The optional `workgroup-gpu` feature adds Rust bindings for buffers, dispatches and readback. To try them, run:

```sh
cargo run --release --features workgroup-gpu --example summary
```

Before relying on results, read about [strict arithmetic on Metal](docs/numerical_contract.md) and [known driver issues](docs/known_issues.md), especially on NVIDIA.

## Modules

| Module | Contents |
| --- | --- |
| [`mesh`](https://phayes.github.io/pecania/reference/mesh.html) | Mesh layout, construction, welding and queries |
| [`topology`](https://phayes.github.io/pecania/reference/topology.html) | Validation, boundaries, components and regions |
| [`edit`](https://phayes.github.io/pecania/reference/edit.html) | Flips, splits, insertion and contraction |
| [`geom`](https://phayes.github.io/pecania/reference/geom.html) | Triangle measurements, exact intersection tests and projection |
| [`surface`](https://phayes.github.io/pecania/reference/surface.html) | Curvature, smoothing and relaxation |
| [`simplification`](https://phayes.github.io/pecania/reference/simplification.html) | Reducing the number of triangles |
| [`meshlets`](https://phayes.github.io/pecania/reference/meshlets.html) | Small drawable pieces with levels of detail and compression |
| [`remeshing`](https://phayes.github.io/pecania/reference/remeshing.html) | Uniform remeshing |
| [`spatial`](https://phayes.github.io/pecania/reference/spatial.html) | Nearest, ray and box queries, and signed distance |
| [`field`](https://phayes.github.io/pecania/reference/field.html) | Sampled fields, contouring and dual contouring |
| [`boolean`](https://phayes.github.io/pecania/reference/boolean.html) | Mesh Booleans |
| [`patches`](https://phayes.github.io/pecania/reference/patches.html) | Meshes stored as patches |
| [`parallel`](https://phayes.github.io/pecania/reference/parallel.html) | Dispatch grids and prefix sums |
| [`kernels`](https://phayes.github.io/pecania/reference/kernels.html) | Ready-made compute entry points |

## Guides

- [Calling conventions](docs/calling.md) and [workgroup parallelism](docs/workgroup_parallelism.md)
- [Welding](docs/welding.md) and [cleaning and connecting index lists](docs/index_lists.md)
- [Simplification](docs/surface_simplification.md)
- [Meshlets and levels of detail](docs/meshlets.md)
- [Mesh Booleans](docs/mesh_booleans.md)
- [Field extraction](docs/field_extraction.md)
- [Example shaders](examples/shaders)

## Contribute

See the [contributor guide](docs/contributing.md) and [roadmap](ROADMAP.md).

[MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE) · [Third-party notices](THIRD_PARTY_NOTICES)
