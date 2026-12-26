# Pecania

<p align="center">
  <img src="misc/logo/pecania.svg" width="320" alt="Pecania logo depicting the Ojiig fisher constellation as a triangular mesh">
</p>

Pecania is a [WESL](https://wesl-lang.dev) library for building, querying and editing triangle meshes on the GPU. Import its functions into your own shaders, or dispatch its ready-made [compute kernels](https://phayes.github.io/pecania/reference/kernels.html).

**[Read the Pecania book](https://phayes.github.io/pecania/)** for the full reference.

## Count one mesh per workgroup

This shader counts the vertices, edges and faces of each [mesh](https://phayes.github.io/pecania/reference/mesh/layout.html) in a batch.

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

Follow the [Rust setup guide](https://phayes.github.io/pecania/guides/host.html) to add Pecania to a project and link this shader. Pecania needs the [wgpu fork pinned in Cargo.toml](Cargo.toml) or another compiler that lets functions take storage pointers.

For meshlet data alone, disable default features. `pecania::meshlets` provides
the compressed table entries, bounds, groups, nodes and hierarchy validation
without WESL or wgpu. The default `shaders` feature packages the WESL sources.

The optional `workgroup-gpu` feature adds Rust bindings for buffers, dispatches and readback. To try them, run:

```sh
cargo run --release --features workgroup-gpu --example summary
```

Before relying on results, read about [strict arithmetic on Metal](https://phayes.github.io/pecania/guides/numerical_contract.html) and [known driver issues](https://phayes.github.io/pecania/guides/known_issues.html), especially on NVIDIA.

## Modules

| Module | Contents |
| --- | --- |
| [`mesh`](https://phayes.github.io/pecania/reference/mesh.html) | Mesh [layout](https://phayes.github.io/pecania/reference/mesh/layout.html), [construction](https://phayes.github.io/pecania/reference/mesh/build.html), [welding](https://phayes.github.io/pecania/reference/mesh/weld.html), [cleaning](https://phayes.github.io/pecania/reference/mesh/clean.html) and [queries](https://phayes.github.io/pecania/reference/mesh/query.html) |
| [`topology`](https://phayes.github.io/pecania/reference/topology.html) | [Validation](https://phayes.github.io/pecania/reference/topology/validate.html), [boundaries](https://phayes.github.io/pecania/reference/topology/boundary.html), [components](https://phayes.github.io/pecania/reference/topology/components.html) and [regions](https://phayes.github.io/pecania/reference/topology/regions.html) |
| [`edit`](https://phayes.github.io/pecania/reference/edit.html) | [Flips](https://phayes.github.io/pecania/reference/edit/flip.html), [splits](https://phayes.github.io/pecania/reference/edit/split.html), [insertion](https://phayes.github.io/pecania/reference/edit/insert.html) and [contraction](https://phayes.github.io/pecania/reference/edit/contract.html) |
| [`geom`](https://phayes.github.io/pecania/reference/geom.html) | [Triangle measurements](https://phayes.github.io/pecania/reference/geom/triangle.html), exact [intersection tests](https://phayes.github.io/pecania/reference/geom/contact.html) and [projection](https://phayes.github.io/pecania/reference/geom/projection.html) |
| [`surface`](https://phayes.github.io/pecania/reference/surface.html) | [Curvature](https://phayes.github.io/pecania/reference/surface/curvature.html), [smoothing](https://phayes.github.io/pecania/reference/surface/smooth.html), [relaxation](https://phayes.github.io/pecania/reference/surface/relax.html) and [random points](https://phayes.github.io/pecania/reference/surface/area_samples.html) |
| [`simplification`](https://phayes.github.io/pecania/reference/simplification.html) | Reducing the number of triangles |
| [`meshlets`](https://phayes.github.io/pecania/reference/meshlets.html) | [Small drawable pieces](https://phayes.github.io/pecania/reference/meshlets/build.html) with [levels of detail](https://phayes.github.io/pecania/reference/meshlets/select.html) and [compression](https://phayes.github.io/pecania/reference/meshlets/encode.html) |
| [`remeshing`](https://phayes.github.io/pecania/reference/remeshing.html) | Uniform remeshing |
| [`spatial`](https://phayes.github.io/pecania/reference/spatial.html) | [Nearest](https://phayes.github.io/pecania/reference/spatial/prepared.html), [ray and box](https://phayes.github.io/pecania/reference/spatial/query.html) queries, [inside tests](https://phayes.github.io/pecania/reference/spatial/winding.html) and [signed distance](https://phayes.github.io/pecania/reference/spatial/signed_distance.html) |
| [`field`](https://phayes.github.io/pecania/reference/field.html) | [Sampled fields](https://phayes.github.io/pecania/reference/field/grid.html), [contouring](https://phayes.github.io/pecania/reference/field/extract.html) and [dual contouring](https://phayes.github.io/pecania/reference/field/dual.html) |
| [`boolean`](https://phayes.github.io/pecania/reference/boolean.html) | Mesh Booleans |
| [`patches`](https://phayes.github.io/pecania/reference/patches.html) | Meshes stored as patches |
| [`parallel`](https://phayes.github.io/pecania/reference/parallel.html) | [Dispatch grids](https://phayes.github.io/pecania/reference/parallel/grid.html) and [prefix sums](https://phayes.github.io/pecania/reference/parallel/scan.html) |
| [`kernels`](https://phayes.github.io/pecania/reference/kernels.html) | Ready-made compute entry points |

## Guides

- [Calling conventions](https://phayes.github.io/pecania/guides/calling.html) and [workgroup parallelism](https://phayes.github.io/pecania/guides/workgroup_parallelism.html)
- [Welding](https://phayes.github.io/pecania/guides/welding.html) and [cleaning and connecting index lists](https://phayes.github.io/pecania/guides/index_lists.html)
- [Simplification](https://phayes.github.io/pecania/guides/surface_simplification.html)
- [Meshlets and levels of detail](https://phayes.github.io/pecania/guides/meshlets.html)
- [Mesh Booleans](https://phayes.github.io/pecania/guides/mesh_booleans.html)
- [Field extraction](https://phayes.github.io/pecania/guides/field_extraction.html)
- [Example shaders](examples/shaders)

## Contribute

See the [contributor guide](docs/contributing.md) and [roadmap](ROADMAP.md).

[MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE) · [Third-party notices](THIRD_PARTY_NOTICES)
