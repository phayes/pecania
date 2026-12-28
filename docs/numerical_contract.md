# Numerical contract for geometry

Use safe arithmetic when compiling geometry on Metal. Pecania's Rust
compute pipelines opt in automatically. A WESL caller controls the
pipeline that compiles the linked shader. The setting covers all linked
functions in that stage, including Nibe calls.

## Compile a custom pipeline

Use the same [wgpu fork revision](https://github.com/phayes/wgpu/commit/c8c8c36d8dc91df9a149e4778aeb366e16d62b3c)
as [Cargo.toml](../Cargo.toml). With the `workgroup-gpu` feature enabled,
pass the specialization constants to the same helper as the runtime.

```rust
use pecania::{geometry_pipeline_options, wgpu};

fn compile(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    entry: &str,
    constants: &[(&str, f64)],
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        module: shader,
        entry_point: Some(entry),
        layout: None,
        compilation_options: geometry_pipeline_options(constants),
        cache: None,
    })
}
```

For a WESL-only consumer using the fork directly, use these settings on
each geometry stage. They also work for a standalone Nibe application.

```rust
let options = wgpu::PipelineCompilationOptions {
    constants: &constants,
    metal_strict_math: true,
    ..Default::default()
};
```

Keep workgroup zero-fill enabled for Nibe collectives. Include the
arithmetic options in the pipeline key if different modes share a cache.

The [fork](https://github.com/phayes/wgpu/commit/c8c8c36d8dc91df9a149e4778aeb366e16d62b3c)
compiles other Metal pipelines with relaxed math. For Naga-generated
Metal stages the option selects [safe arithmetic and precise FP32 functions](https://developer.apple.com/documentation/metal/mtlcompileoptions/mathmode).
Systems older than macOS 15 or iOS 18 have no such modes, and `fastMathEnabled`
is off there with or without the option. A Metal passthrough
module has already been compiled, so requesting the option fails pipeline
validation. Other backends ignore the flag. Treat those backends as
unverified for arithmetic-sensitive decisions until tested separately.
A standalone compiler or test runner must configure its own backend.

[WGSL permits reassociation and fusion](https://www.w3.org/TR/WGSL/#reassociation-and-fusion).
A shader-local variable or helper function cannot enforce evaluation order.
This host option controls the final Metal compilation. Conversion to f32,
rounding, contraction, representability, subnormal handling, evaluation
order in reductions and earlier translation passes can still affect results.
There is no promise of bitwise agreement between adapters.

## Which decisions can change a mesh?

Work on validated, non-overlapping layouts and finite, supported data.
Keep the original positions near a local origin, especially for survey
coordinates. Apply the translation in higher precision before conversion
to f32. From 2²³ to 2²⁴, adjacent f32 coordinates are one unit apart. No compiler option recovers a half-unit already lost
when uploading a vertex.

| Decision | Current protection | Limit of the claim |
|---|---|---|
| Topology, IDs, feature marks and budgets | Integer [validation](../shaders/topology/validate.wesl), [link tests](../shaders/edit/collapse.wesl), claims and row remapping | Applies to valid input, correct attribute transfer and exclusive writes. Connectivity alone says nothing about 3D intersections. |
| Planar orientation and incircle | [Grid predicates](../shaders/geom/grid.wesl) check the span and use wide integers. | Exact for supplied grid coordinates within the stated domain. Quantization can change the original geometry. |
| 3D orientation and degeneracy | [Triangle frames](../shaders/geom/triangle_frame.wesl) filter unsupported scales and thin faces. A normal dot product must clear an uncertainty margin. [Split, collapse and flip](../shaders/remeshing/select.wesl) and [motion](../shaders/remeshing/motion.wesl) share the filter. | Conservative local test. Reject ambiguous turns. The current margin is not a certified predicate for arbitrary f32 expressions. |
| Simplification cost | [Bounded grid quadrics](../shaders/simplification/qem.wesl) use exact integer sums under the documented caps. [3D quadrics](../shaders/simplification/quadric.wesl) use f32 sums on positions scaled to a unit box, added in a fixed order. | Cost ranks permitted contractions. A cheap placement cannot override a border, seam, lock or orientation check. |
| Closest points and shape | [Projection](projection.md) scans a bounded original surface. [Remeshing](uniform_remeshing.md) checks the resulting faces and optionally samples distances in both directions. | Rounding can change a near-tie. Closest points can cross sheets. Samples cannot certify a continuous error bound. |
| Length, quality and convergence | Compare the actual rounded midpoint and projected positions. Keep a finite round budget. | A threshold can move by rounding. A stationary mesh may still contain protected or otherwise uneditable violations. |

[CGAL’s filtered kernel](https://doc.cgal.org/Manual/latest/doc_html/cgal_manual/Kernel_23_ref/Class_Filtered_kernel.html)
illustrates the distinction between deciding a sign and constructing a
point. A new operation that depends on an unresolved sign must reject the
candidate or use an exact fallback. In particular, [mesh Booleans](mesh_booleans.md)
need robust intersection classifications and consistent shared cut points
before emitting topology.

### Ray searches

[`raycast`](../shaders/spatial/query.wesl) skips every box that a ray enters after
its best hit. Two steps keep rounding from hiding a better hit or a tie:

- **Move early hits back.** On a grazing ray, rounding can place a hit before the ray reaches the box around its triangle. The hit then moves to the start of that box.
- **Search a little further.** Nibe's box test starts each box no later than its exact start, and at most 2⁻¹⁹ earlier relative to that distance. The search continues 2⁻¹⁸ past the best hit, plus 10⁻³⁰ for distances near zero.

This makes the indexed search agree with a full scan. It does not make a grazing hit
itself more accurate.

Nibe's box test has one limit that carries over. Every distance `t` at which the ray crosses
the plane of a box face must be zero or at least 2⁻¹²⁶, about 10⁻³⁸. Smaller values can round to
zero, and the search can then miss a hit or a tie. This takes extreme input, such as a
direction of length 10⁹ and a surface 10⁻³⁰ away.

### Direct Boolean working precision

[Exact cut decisions](cut_constructions.md) and stored `f32` coordinates
have different precision. Rounding can change membership [near a
boundary](boolean_performance.md#correctness-and-limits). Zero tolerance
skips optional short-edge cleanup. [Seam matching](mesh_booleans.md#record-the-passes)
has its own motion budget. Recheck incidence, orientation and bounds
after moving points. Preserve the independent tests in Verified.

Niffer sets `metal_strict_math = true` for both setup and test dispatches in
this checkout. The [exact arithmetic](../tests/niffer/geom/integer_oracles.test.wesl),
[projection](../tests/niffer/geom/projection.test.wesl) and
[cut fixtures](../tests/niffer/geom/intersection.test.wesl) preserve
independent answers. Check other adapters separately before assuming
the same decisions near rounding boundaries.
