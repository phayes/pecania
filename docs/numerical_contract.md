# Numerical contract for geometry

Use safe arithmetic when compiling geometry on Metal. MOPMesh's Rust
compute pipelines opt in automatically. A WESL caller controls the
pipeline that compiles the linked shader. The setting covers all linked
functions in that stage, including Nibe calls.

## Compile a custom pipeline

Use the same [wgpu fork revision](https://github.com/phayes/wgpu/commit/ba116ff27b49ae2f2a50069fc5096b26d9cca651)
as [Cargo.toml](../Cargo.toml). With either Rust GPU feature enabled,
pass the specialization constants to the same helper as the runtime.

```rust
use mopmesh::{geometry_pipeline_options, wgpu};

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

Keep workgroup zero-fill enabled for Nibe collectives. The [legacy patch
runtime](patch_runtime.md) retains its existing zero-fill exceptions.
If you cache both modes, include the option in the pipeline key. The
MOPMesh runtime always uses one mode.

The [fork](https://github.com/phayes/wgpu/commit/ba116ff27b49ae2f2a50069fc5096b26d9cca651)
leaves unrelated pipelines at platform defaults. For Naga-generated
Metal stages the option selects [safe arithmetic and precise FP32 functions](https://developer.apple.com/documentation/metal/mtlcompileoptions/mathmode).
On older systems it disables `fastMathEnabled`. A Metal passthrough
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
| Topology, IDs, feature marks and budgets | Integer [validation](../shaders/workgroup/validate.wesl), [link tests](../shaders/workgroup/collapse.wesl), claims and row remapping | Applies to valid input, correct attribute transfer and exclusive writes. Connectivity alone says nothing about 3D intersections. |
| Planar orientation and incircle | [Grid predicates](../shaders/workgroup/grid.wesl) check the span and use wide integers. | Exact for supplied grid coordinates within the stated domain. Quantization can change the original geometry. |
| 3D orientation and degeneracy | [Triangle frames](../shaders/workgroup/triangle.wesl) filter unsupported scales and thin faces. A normal dot product must clear an uncertainty margin. [Contraction](../shaders/workgroup/endpoint.wesl), [split and flip](../shaders/workgroup/remesh.wesl) and [motion](../shaders/workgroup/remesh_motion.wesl) share the filter. | Conservative local test. Reject ambiguous turns. The current margin is not a certified predicate for arbitrary f32 expressions. |
| Simplification cost | [Bounded grid quadrics](../shaders/workgroup/qem.wesl) use exact integer sums under the documented caps. [3D endpoint quadrics](../shaders/workgroup/endpoint.wesl) use a local floating-point factorization. | Cost ranks permitted contractions. A cheap placement cannot override a failed link, seam, pin or orientation check. |
| Closest points and shape | [Projection](projection.md) scans a bounded original surface. [Remeshing](uniform_remeshing.md) checks the resulting faces and optionally samples distances in both directions. | Rounding can change a near-tie. Closest points can cross sheets. Samples cannot certify a continuous error bound. |
| Length, quality and convergence | Compare the actual rounded midpoint and projected positions. Keep a finite round budget. | A threshold can move by rounding. A stationary mesh may still contain protected or otherwise uneditable violations. |

[CGAL’s filtered kernel](https://doc.cgal.org/Manual/latest/doc_html/cgal_manual/Kernel_23_ref/Class_Filtered_kernel.html)
illustrates the distinction between deciding a sign and constructing a
point. A new operation that depends on an unresolved sign must reject the
candidate or use an exact fallback. In particular, [mesh Booleans](prepared_geometry.md)
need robust intersection classifications and consistent shared cut points
before emitting topology.

### Direct Boolean working precision

The [Boolean precision policy](boolean_precision.md) permits automatic
resolution of numerical ties and local seam repair at `f32` scale,
including when the caller requests zero extra cleanup. A repair changes
the geometry on which the next decision is made. Recheck affected
incidence, orientation and bounds. Do not guess a predicate sign or
relax an independent validation test. Exact cut queries retain their
own arithmetic contracts. The 3.7 baseline predates automatic repair.

[Phase 3.8e](roadmap_boolean_corefinement.md#38e-filtered-predicates-and-nibe)
proposes a bounded filter between floating estimates and exact rational
decisions on the chosen geometry. Software wide floats are experimental.
Check the stored children separately after rounding or repair.

## Verification sweep

Keep this sweep separate from implementing the operations. Compare identical
inputs with safe arithmetic and platform defaults, using the CPU references
as the oracle. Record compiler settings, device, input scale and lane count.
Check topology and hard constraints exactly. Compare distances and accepted
signs independently of the winning edit order. Include translated fans,
thin and near-perpendicular triangles, closely spaced sheets, failure
rollback, mixed batches, capacity changes and reused output buffers.
Measure GPU time separately with warmed pipelines, equal work and exclusive
access to the adapter. Revisit earlier throughput results before applying
them to the strict configuration.
