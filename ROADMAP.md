# MOPMesh roadmap

MOPMesh is a WESL package. Keep the algorithms, mesh edits and their correctness tests in WESL. The optional Rust bindings own buffer setup, dispatch and report decoding. Start with the [calling conventions](docs/calling.md) and [host guide](docs/host.md).

## What to work on next

1. **Measure Boolean recovery.** The [previous profile](https://github.com/phayes/mopmesh/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/roadmap_boolean_corefinement.md) recorded 5.44 ms for one warm bunny minus teapot subtraction with attribute donors on an M1 Max. The target remains 3.5 ms. Separate direct success, early routing and late recovery, then compare mixed batches with four selections from one retained pair. Report GPU time, allocation, submission and readback separately.
2. **Check fidelity before changing precision.** A successful Fast result can represent the wrong region. Compare region membership, projection quality, recapture and [requested checks](docs/mesh_validation.md). Preserve independent decisions in Verified. Keep the [strict math requirements](docs/numerical_contract.md) visible to callers.
3. **Expand regression coverage where it matters.** Add small reproducible shader cases for seam matching, repeated cuts, large mixed batches and multi-patch rollback. The [retained fixtures](tests/fixtures/README.md) sample some of the former corpora. The full parameter sweeps, CPU differential harnesses and timing experiments are historical.
4. **Test another backend.** Repeat the arithmetic and edit tests at every required lane count. Record the device, backend and compiler settings before claiming portability.
5. **Revisit multiple writers only after profiling.** Keep one writer workgroup per mesh for now. Use the [pair](examples/shaders/patch_pair.wesl) and [junction](examples/shaders/patch_junction_edit.wesl) experiments to evaluate coordination costs if a single large mesh dominates a measured workload.

## Verification

- Put executable shader regressions in [tests/niffer](tests/niffer). Use [Niffer variants](niffer.toml) for consumer feature flags and subgroup specializations. Compilation of a consumer does not exercise its dispatch.
- Keep Rust tests for package linking and reflection, checked allocation, binding and submission errors, render integration and mapped report bytes. The [GPU integration tests](tests/gpu.rs) exercise both direct Boolean construction and a reusable pair on small meshes.
- Run [the verification suites](README.md#test-shaders) before changing public contracts. The WESL checkout resolves sibling projects and the Rust package resolves Cargo dependencies.

The [previous roadmap](https://github.com/phayes/mopmesh/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/ROADMAP.md), [design assessment](https://github.com/phayes/mopmesh/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/MOPMesh_Technical_Design.md) and [experimental reports](https://github.com/phayes/mopmesh/tree/530c591e800ca2d48ffa13793ec75b6e2917f971/docs) preserve the earlier decisions, measurements and retired implementations.
