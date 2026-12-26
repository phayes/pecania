# Register WESL from Rust

Place the application next to this checkout and save the [count shader](../README.md#count-one-mesh-per-workgroup) in it as `shaders/count.wesl`. Add these dependencies to the application's Cargo manifest.

```toml
[dependencies]
pecania = { path = "../pecania" }
wesl = "0.6.0"
```

Compile the application module with the same package instances for Pecania, Nibe and workgroup. This links WGSL without opening a device.

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut resolver = wesl::resolver::StandardResolver::new("shaders");
    for package in pecania::shader_packages() {
        resolver.add_package(package);
    }
    let mut compiler = wesl::Compiler::default();
    compiler.options.features.set("mesh_read_only", true);
    let wgsl = compiler.with_resolver(resolver)
        .compile_module(&"package::count".parse()?)?.to_string();
    std::fs::write("count.wgsl", wgsl)?;
    Ok(())
}
```

Use the same override names and values in the pipeline. The [example pipeline helper](../examples/support/workgroup.rs) uses `workgroup::config::WorkgroupConfig` with the WESL escape mangler. Use [strict math](numerical_contract.md) for geometry.

## Read meshlet tables on the CPU

Use `pecania = { path = "../pecania", default-features = false }` for a Rust
program that only needs meshlet records. This omits the shader compiler, the
shader packages and wgpu. The default `shaders` feature enables the example above.

Use `pecania::meshlets::MeshletHierarchy` for the meshlets, bounds, groups and
nodes, and `EncodedMeshlet` for offsets into a compressed stream. The same
records are available through `pecania::workgroup` with GPU bindings enabled.
Call `MeshletHierarchy::validate` to check the hierarchy. Check the lengths
and contents of the separate compressed lists when decoding them.

## Build a mesh on the GPU

Enable `features = ["workgroup-gpu"]` on the `pecania` dependency. Use `pecania::wgpu` to keep device and buffer types consistent. The [summary example](../examples/summary.rs) runs this sequence for two meshes in one submission.

1. Choose `Counts` capacities for each mesh. Reserve up to three edges per triangle when the exact count is unknown. Use `BatchLayout::empty` for size planning and `GpuBatch::allocate_empty` or `Runtime::allocate_empty` to initialize the header and descriptors.
2. Supply distinct storage buffers for counts and triangles. Write one pair of u32 vertex and face counts per mesh in dispatch order. Place three local vertex IDs per face at word offset `3 * face_base`. Include space for spare face rows between meshes.
3. Prepare `TriangleBuilder::new(device, lanes)?.for_batch(&batch, &counts, &indices)?` and encode the pass. Use its report buffer directly or prepare a readback, encode the copy, submit and poll the device.
4. Require `BuildReport::Built` before consuming that slot. Failed construction can leave a valid empty mesh. A successful summary or validation alone cannot prove the build succeeded.
5. Bind positions and other attributes at the descriptor bases. Publish position writes, keep revisions current and order consumers after writers. `prepare_growth` checks destinations and copies live GPU topology and requested attributes to larger allocations.

For external topology, `BatchLayout::from_words` checks only the packed layout and disjoint ranges. Validate relations on the GPU. For an end-to-end example with application shaders and indirect drawing, see [generated](../examples/generated.rs). For implicit geometry, see [field_blend](../examples/field_blend.rs).

## Migration

The CPU mesh builder, topology walks, CPU validation, batch uploads, legacy patch runtime and benchmark feature have been removed. Replace `Batch::build` and `upload` with the construction sequence above. Move queries and constraint marking to WESL. Host report decoding, buffer size calculations and attribute addressing still work without a CPU mesh representation.

## Order rows across workgroups

With `workgroup-gpu`, use a `Runtime` and two distinct STORAGE buffers.
The sort writes the original row IDs in stable ascending order of the
first `count` unsigned 32-bit keys. Both buffers must hold at least
`max(1, count)` words. A zero count leaves the destination untouched.

```rust,ignore
let sort = runtime.sort_indices(&keys, &indices, count)?;
sort.encode(&mut encoder);
```

The pass owns scratch and can be recorded repeatedly. To share scratch,
call `runtime.plan_sort_indices(count)?`, allocate at least
`plan.workspace_bytes()` bytes of STORAGE, and call
`plan.bind(&keys, &indices, Some(&scratch))?`. Keep all uses of the same
scratch in queue order. No upload of initial indices, CPU readback or
per-mesh report is required. See the [GPU test](../tests/gpu.rs) for
a three-dimensional dispatch and two sorts sharing scratch.

## Kernel contracts

Add each linked variant and entry point to the [catalog](../src/kernels.rs).
The build script links the specified feature set. The device cache keys
pipelines by variant, override values and lane count. Reflection checks
the specialized bindings, strides and workgroup memory against the catalog.
Algorithms choose their own scheduling and retry policies.

A report kernel binds its output at the declared storage slot. A device
kernel takes a dynamic uniform at binding zero followed by storage.
[DevicePass](../src/workgroup/gpu/device.rs) uploads the plan parameters
once and records the ordered grids using the plan's offsets.

## Shared records

Import position fields, stamps and publication from `mesh::positions`,
including the shared preflight and publication helpers `begin_field`,
`begin_vertices`, `vertex_result`, and `finish_positions`. A smoothing
step keeps those preflight results in `step.vertices`. Import
immutable source triangles from `geom::source`, and split piece
addresses, neighbors and fragments from `boolean::fragment`.
Use `boolean::pair_job` for operand IDs and `boolean::construction`
for Boolean reports and their publication checks. Prefix these paths
with `pecania::` in consumer shaders. The standalone kernel names are
`mesh::weld`, `boolean::mesh_checks` and `mesh::publish_indexed`.

In Rust, `IndexedMesh` defaults to the imported source. Use
`IndexedMesh<BooleanSource>` when naming a constructed result explicitly.
