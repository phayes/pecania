# Pecania roadmap

## What to work on next

1. **[Reduce the cost per Boolean in a batch](#optimize-boolean-batches).** Fit more independent jobs in a fixed memory budget and keep the GPU busy when some jobs need recovery.
2. **Reduce single-operation latency.** Target 3.5 ms for one warm Fast subtraction of the prepared teapot from the bunny on the M1 Max, including fresh storage and attribute donors. Focus on [assembling and triangulating the selected rows](docs/boolean_performance.md#where-the-time-goes). Check the [experiment log](docs/failed_experiments.md) before repeating a trial.
3. **Resolve near-surface errors.** Turn the [near-surface membership failures](docs/boolean_performance.md#correctness-and-limits) into minimal fixtures. Determine which errors come from rounding a stored boundary and which come from selecting the wrong region. Preserve independent checks in Verified and the caller's [motion budget](docs/mesh_booleans.md#choose-construction-work).
4. **Add [shader regressions](tests/niffer).** Cover seam matching with protected attributes, successive cuts on the same mesh, mixed batches spanning submissions and rollback after a failed multi-patch edit. Check geometry and publication as well as status.
5. **Test a second GPU backend.** Run the [shader and GPU suites](docs/contributing.md#check-your-change), including the 1, 3, 64, 128 and 256 lane variants. Record the device, compiler settings and any differences in [arithmetic](docs/numerical_contract.md) or edit results.

## Faster searches and large meshes

Follow the [performance plan](docs/roadmap_performance.md). It starts from a comparison
with [Crater](https://github.com/UverseLabs/crater), which was up to five times as fast
at searches and is still 14 times as fast at large welds.

Search trees now group nearby triangles, which made [searches up to 5.7 times as fast](docs/roadmap_performance.md#results-of-steps-2-and-3).
Next, stop rays at the first hit and give nearest-point searches a stack. Then spread
welding, tree building and simplification of one large mesh across the whole GPU.

## Optimize Boolean batches

Reduce wall time per **indexed result** across a stream of independent jobs.
Use [one and two reusable workspaces](docs/boolean_performance.md#batch-throughput)
as controls. Benchmark [multiple selections from one pair](docs/mesh_booleans.md#record-the-passes)
separately because they reuse the same cuts.

- **Workspace memory.** Measure peak live bytes separately for scratch, retained donors and outputs. Try grouping jobs by capacity and reusing temporary ranges after their last consumer. Keep room for a complete retry without overwriting earlier results.
- **Recovery scheduling.** Compare mixed dispatches with a separate queue for expensive retries. Include the cost of detecting failures, moving jobs and restoring output order. Compare with complete staged Fast when retries cluster together and when they are spread across the batch. The scheduler must work without knowing the recovery rate in advance.
- **GPU utilization.** Vary jobs per submission and submissions in flight under the same memory cap. Overlap recording and report readback with execution. Measure gaps between GPU passes and the cost of filling and draining the queue.

Test [batches of 8, 32, 128 and 512 requests](docs/boolean_batches.csv).
Report median and p95 batch time, indexed results per second, peak bytes and
refusals by reason. Accept a change that improves throughput at the same
memory budget or lowers memory at the same throughput. Verify each slot
against an isolated run. Check job order, stale inputs, geometry and donor
data, including results held across workspace reuse.

## Large chained Booleans

**Aspirational goal.** Where practical, use Pecania’s general-purpose GPU
Boolean API to run the same three subtractions as
[BoolMesh’s depth-4 Menger sponge example](https://github.com/komietty/boolmesh/blob/951372ea556fd5418e7087dc6f728cb3f4bb4768/examples/menger_sponge.rs#L97-L118).
Start with the same cube and
subtract the full cutter meshes in order (`holes_z`, `holes_x`, `holes_y`).
Feed each GPU result into the next subtraction. Use no Menger-specific
tiling, assembly or other optimizations.

Investigate how to reuse results above 65,536 triangles, handle dense cuts
on individual faces and bound memory for candidate pairs. Check the final
mesh for closure, winding, volume and surface area. Record peak memory and
elapsed time, or the first limit that prevents completion.

Keep the API simple, keep the algorithms maintainable and preserve
[existing Boolean benchmark performance](docs/boolean_performance.md).
Allow at most a 1% regression on each benchmark under comparable conditions.
If reaching depth 4 would compromise any of these goals, document the
remaining limit and stop there.

## Phase 4. Large render meshes and meshlets

Pecania can split a mesh of a million triangles into [meshlets](docs/meshlets.md),
build all levels of detail without cracks, and compress the result. The
[simplifier](docs/surface_simplification.md) behind it works on index lists, so
irregular input needs no cleanup and attributes stay with their vertices. Its output
is a set of plain tables. Writing Bevy's file format is not planned.

| Step | Work remaining | Acceptance check |
|---|---|---|
| Faster small meshes | Spend less time on the coarse levels, where a few groups leave most of the GPU idle. | Beat the recorded time for a [20,000-triangle mesh](docs/meshlets.md#speed), without slowing down the larger one. |
| 4.1 [Partition mesh graphs](docs/roadmap_graph_partitioning.md) | Connect spatial partitioning and capped refinement to patches of a large mesh. Meshlets have their own partitioner. | Respect every cap at all lane counts and compare cut weight and fill with METIS. |
| 4.2 [Process large meshes](docs/roadmap_large_meshes.md) | Weld across workgroups and build adjacency, then smooth, remesh or otherwise edit patches with locked borders. | Edit and merge a million-triangle mesh without cracks. A later round can change former borders. |
| 4.3 [Handle general triangle input](docs/roadmap_general_input.md) | For operations that need clean topology, separate irregular geometry into oriented manifold pieces and retain source maps. | Pass the strict validator on pinches, irregular edges and duplicate, degenerate or misoriented faces. |
| 4.4 [Carry corner attributes](docs/roadmap_attributes.md) | For edits that create vertices, keep positions, topological vertices and render vertices distinct. | Round-trip each corner value bit for bit. |

The plans for [the simplifier](docs/roadmap_simplifier.md) and
[meshlets](docs/roadmap_meshlets.md) are finished or replaced. They remain for their
notes on other work.
Follow the [source and porting guidance](prior_art/REFERENCES.md#large-render-meshes-and-meshlets)
when adapting the reference algorithms.

Keep one writer per patch. Revisit [edits across patches](docs/roadmap_large_meshes.md#patches)
only if a measured workload justifies coordinating several writers.
