# Performance: searches and large meshes

**Status:** not started. Steps are in the order to do them.

[Crater](https://github.com/UverseLabs/crater/tree/0d1ff8bb104cde9a50d7bc0fb4cfb14b7dd96da3)
is a mesh library for the CPU and GPU. It beats Pecania at searching large meshes and at
work on one large mesh. This plan closes those gaps, using Crater's ideas where they fit
and faults of our own that the comparison exposed.

The biggest gain comes first and is our own: **Pecania's search trees ignore where
triangles are.** In a simulation of 12 mesh files, fixing that and moving to the current
Nibe let a ray read about seven times fewer tree nodes. We have not timed it yet.

| Step | Change | Helps | Evidence |
|---|---|---|---|
| [1](#1-keep-the-benchmark) | Keep the comparison as a tool | Every later step | |
| [2](#2-update-nibe) | Use Nibe's stack for ray and box searches | Rays, box overlaps, Boolean candidates | Measured on an RTX 3050 |
| [3](#3-sort-triangles-by-position) | Sort triangles by position before building the tree | Every search | Simulated |
| [4](#4-stop-rays-at-the-best-hit) | Skip boxes behind the best hit | Rays | Counted and simulated |
| [5](#5-search-for-the-nearest-point-with-a-stack) | Search for the nearest point with a stack | Nearest point | Simulated, mixed results on an RTX 3050 |
| [6](#6-weld-across-workgroups) | Weld with every workgroup | Large welds | 14 times slower than Crater today |
| [7](#7-build-large-trees-across-workgroups) | Build one large tree with every workgroup | Preparing large meshes | Not measured |
| [8](#8-simplify-one-large-mesh-in-patches) | Simplify one large mesh in patches | Large simplifications | 3 to 17 times slower than Crater today |
| [9](#9-build-better-trees) | Build better trees | Every search | Simulated |
| [10](#10-smaller-gains) | Share lanes, shrink results, skip a copy | Small batches, readback | Crater's measurements |

## Where we stand

Median milliseconds on an M1 Max with Metal, on 23 December 2026. Pecania was at `cc1970c`
and Crater at `0d1ff8b`. Results stayed on the GPU for the GPU columns. The CPU column uses all cores
unless marked.

| Task | Pecania | Crater GPU | Crater CPU |
|---|---:|---:|---:|
| Nearest point, 262,144 points, 4,900 triangles | 31.4 | 26.4 | 46.7 |
| Nearest point, 99,856 triangles | 107 | 85.9 | 126 |
| Nearest point, 1,000,000 triangles | 377 | 109 | 297 |
| First hit, 262,144 rays, 4,900 triangles | 15.1 | 14.9 | 22.0 |
| First hit, 99,856 triangles | 44.8 | 20.0 | 27.4 |
| First hit, 1,000,000 triangles | 121 | 24.3 | 40.0 |
| Weld 5,808 vertices | 1.13 | 0.53 | 0.43 |
| Weld 299,568 vertices | 18.1 | 1.25 | 18.8 |
| Simplify 4,900 triangles to a quarter | 17.8 | | 10.0 |
| Simplify 99,856 triangles to a quarter | 358 | | 21.1 |
| Simplify 64 meshes of 1,936 triangles | 17.1 | | 10.3 |
| One Boolean, 900 and 1,250 triangles | 4.95 | 1.74 | 1.26 |
| 64 Booleans | 50.3 | | 16.1, or 78.7 on one core |

The simplification rows use Crater's surface-fitting method, which moves vertices to new
positions. Pecania keeps original vertices, and its results were 24 to 39% closer to the
original surface on average. Crater's own GPU simplifiers were not timed. On the largest
mesh, its other two CPU methods took 63.9 and 114 ms.

The search mesh is a bumpy torus generated in rows, so its neighboring triangles are
already near each other in memory. That flatters Pecania, as the next section shows.

## Why searches are slow

A search tree groups triangles into nested boxes. The fewer boxes a query opens, the
faster it runs. Three things make our queries open too many.

**The tree follows the file.** [`gather_surface`](../shaders/spatial/prepare.wesl) gives every triangle
the sort key 0. Nibe then groups triangles that are next to each other in the index list,
wherever they are in space. Reordering a mesh's triangles changes nothing but the speed:

| Triangle order, 99,856 triangles | Nodes read per nearest point | Nodes read per ray |
|---|---:|---:|
| As generated, in rows | 659 | 314 |
| Shuffled | 55,348 | 72,327 |

These are counts from Pecania's own reports, averaged over 16,384 queries. Results were identical in every
order. With a million shuffled triangles, macOS stopped the search for disrupting the
display. A repeat of the shuffled 99,856-triangle run also failed.

**Searches climb back up.** The pinned Nibe revision, `ee8b009`, has no stack. A
search returns to each parent node and reads it again.

**Rays don't stop at the first hit.** [`raycast`](../shaders/spatial/query.wesl) tests every
box along the whole ray, including those behind the best hit found so far.

A CPU simulation shows what each fix is worth. It covers the 12 meshes in the Boolean test
corpus, which have 144 to 1,250 triangles in their original file order. Each number is how many
times fewer nodes a query reads than with today's tree, as a geometric mean with the
range in brackets.

| Tree | Nearest point | Nearest point, with a stack | Rays | Rays, with a stack |
|---|---:|---:|---:|---:|
| Today | 1 | 2.0 | 1 | 2.0 |
| Sorted by position, keys still 0 | 1.4 (0.7–3.9) | 2.7 | 1.8 (0.9–5.8) | 3.5 |
| **Sorted with position keys** | **2.7 (1.3–7.3)** | **5.3** | **3.5 (1.3–12.3)** | **6.8** |
| Split by surface area | 3.2 (1.3–8.7) | 6.3 | 4.2 (1.4–15.7) | 8.1 |
| Split by surface area, up to 4 triangles per leaf | 5.4 (3.0–13.9) | 10.4 | 6.1 (3.1–20.3) | 11.6 |

On the million-triangle torus, sorting with keys reads 2.3 times fewer nodes for nearest
points and 5.9 times fewer for rays, before adding a stack.

The simulation ran 4,096 points and 4,096 rays on each mesh. Its rays already stop at the
best hit, in every row, so step 4 comes on top. Fewer reads don't
translate directly into time, because a stack uses memory and large leaves test more
triangles. Every step below needs a timed check.

## Steps

### 1. Keep the benchmark

The comparison ran from a temporary program. Add it to `tools/` as a standalone crate, like the
[meshoptimizer reference](../tools/meshopt_reference/README.md), so Crater never
becomes a dependency of Pecania.

- Time nearest points, rays, box overlaps, welds, simplification and tree preparation.
- Report nodes read and triangles tested per query. These counts don't depend on how busy the machine is.
- Test three orders: as generated, in file order and shuffled. Keep shuffled meshes at or below 5,000 triangles until step 3 lands. Larger ones can run so long that macOS stops them.
- Include the CPU tree simulation, to judge a tree before writing its shader.
- Check that results agree with Crater, as the first comparison did.

**Done when** one command reproduces the table above.

### 2. Update Nibe

Nibe [`c015cdd`](https://github.com/phayes/nibe/commit/c015cdd7) gave ray and box searches a stack of 32 entries. Existing loops need no
change. On an RTX 3050 with 262,000 triangles, rays ran 1.3 times as fast and box
overlaps 1.9 times, using the `_step` functions Pecania calls. The `_next` functions reached 1.8 and 2.0.

1. Move both `nibe_gpu` entries in `Cargo.toml` to a revision with the stack. Run the full checks.
2. Compare `_step` with `_next` in `raycast` and `overlaps`. `_next` hides each node read, so keep a way to count visits and to stop on a damaged tree.
3. Time the one-dispatch Boolean on its own. A ray query grows from 96 to 384 bytes and an overlap query from 64 to 240. A 16-entry stack once [slowed that shader](failed_experiments.md#removed-switches-and-their-production-counterparts). If this one does too, use `bvh_cursor` there.
4. Check compile time. Nibe's search shaders took about twice as long to compile, and the one-dispatch Boolean is already [slow to compile on NVIDIA](known_issues.md).

**Done when** rays and overlaps are faster on Metal and the Boolean benchmarks lose no
more than 1%.

### 3. Sort triangles by position

Give each triangle a key from its position along a Morton curve, which keeps nearby
points close together in a list. Sort by that key, then build the tree from the keys.

Both halves matter. Sorting but leaving the keys at 0 made some meshes *slower* to search,
because the tree then splits by count instead of at gaps in space.

1. **Key.** Reduce the bounds of the usable triangles, then call Nibe's `bvh_item`.
2. **Sort.** Sort rows by key, with the face ID breaking ties. [`sort_edits`](../shaders/edit/order.wesl) already sorts within one workgroup. Reserve its scratch in the Rust plan.
3. **Fit all levels.** Today's equal keys need `ceil(log2(count))` passes. Position keys can need up to 64, one dispatch each. For a mesh with one workgroup, run all passes in one dispatch with a storage barrier between them. Crater does this for small levels in [`refit_level_run`](https://github.com/UverseLabs/crater/blob/0d1ff8bb104cde9a50d7bc0fb4cfb14b7dd96da3/crates/crater/src/shaders/gpu_mesh_refit.wgsl).
4. **Refit.** A refit must write each new box to its sorted row. Keep the order from the last full build, and rebuild when the set of usable faces changes.
5. **Document.** Update [prepared geometry](prepared_geometry.md), which describes face order and the number of passes.

Results must not change. Nearest points and rays break ties by the lowest face ID, and
box overlaps promise no order. Boolean candidates may arrive in another order, so compare
complete Boolean outputs, not just counts.

This may also speed up Booleans. The bunny is one of the worst cases: a nearest query reads
575 nodes today and would read 79. Finding candidates takes [0.88 ms of a 4.70 ms Boolean](boolean_performance.md#where-the-time-goes),
which caps the saving.

**Done when**

- counts on the corpus fall to within 10% of the simulation;
- a shuffled mesh needs the same number of reads as the original, within 5%;
- every query returns the same bits as the full scan, at 1, 3, 64, 128 and 256 lanes;
- preparing a 1,000-triangle mesh and then casting 1,000 rays is no slower than today.

### 4. Stop rays at the best hit

Crater stores the distance to each waiting box and drops those behind the best hit. On
the 99,856-triangle torus, Pecania reads 314 nodes per ray and tests 6.0 triangles. A
simulated search that stops at the best hit reads 168 and tests 2.8.

Pecania keeps the full ray on purpose: rounding could hide a triangle that ties with
the best hit. Shorten the ray to the best hit **plus a margin** that covers the error of
both the triangle test and the box test. Then a tie can never be dropped.

1. Work out the margin for the supported coordinate range, including the shifted origin used for distant faces. Record it in the [numerical contract](numerical_contract.md).
2. Add a way to shorten the interval to Nibe's ray query. `bvh_ray_accept` also picks the winner, and Pecania needs its own tie rule.
3. Keep the full interval for parity rays, which need every crossing.

If no margin can be proven for far-away rays, shorten only the rays where it can.

**Done when** rays match the full scan bit for bit on shared edges, coplanar duplicates,
grazing hits and distant origins, and tests per ray fall by at least 40% on the torus.

### 5. Search for the nearest point with a stack

Nearest-point searches gain the most from a stack in the simulation, but not yet in
practice. On an RTX 3050, Nibe's trial was 1.14 times as fast through `_next` and only 0.77
times through `_step`. It was never timed on Apple hardware, so Nibe kept the old search.

After step 3, time these on Metal and NVIDIA:

1. Nibe's trial stack through `_next`.
2. Crater's layout: a stack of node and distance pairs that skips an entry when its distance exceeds the best so far. See [`gpu_mesh_query.wgsl`](https://github.com/UverseLabs/crater/blob/0d1ff8bb104cde9a50d7bc0fb4cfb14b7dd96da3/crates/crater/src/shaders/gpu_mesh_query.wgsl).
3. A starting limit from the last result, for points that move a little between calls. `PointJob` already takes a limit, so this needs only a retry when nothing is found.

Test the [Metal endpoint fault](https://github.com/phayes/nibe/blob/db9e421b/docs/known_issues.md#metal-bvh-endpoint-hits)
again with each version. It affects this search.

**Done when** nearest points on a million triangles take at most 120 ms for the
benchmark's 262,144 points, with no loss at 4,900 triangles.

### 6. Weld across workgroups

[`weld_vertices`](../shaders/mesh/weld.wesl) runs in a single workgroup, so most of the
GPU sits idle on a large mesh. Crater uses the same kind of hash table from every workgroup
and takes 1.25 ms where Pecania takes 18.1.

[Phase 4.2](roadmap_large_meshes.md#welding) planned a sort instead. Three key columns need 24 sorting passes.
The table needs one, and returns the same first-occurrence order. Build the table version.

1. **Insert.** Claim a slot by compare and exchange, compare full keys, and keep the lowest row number with an atomic minimum. `insert` already does this.
2. **Resolve.** Replace each row's slot with its owner, in a second dispatch.
3. **Number.** Count owners per block, scan the counts, then write the unique rows in input order. Use Nibe's [device-wide compaction](https://github.com/phayes/nibe/blob/db9e421b/shaders/device/compact.wesl) or scan.
4. **Finish.** Write the remap and the report.

Keep the single-workgroup version for WESL callers and small jobs, and let Rust choose by size.
Sums and minimums make the result independent of timing. The probe limit does not: a crowded table
could fail on one run and pass on another. Set the limit by table size, and report a
full table as today.

Removing duplicate triangles works the same way in Crater. Add it later if
[general input](roadmap_general_input.md) needs it.

**Done when** both versions return the same three buffers on every existing test, with
all three ways to compare keys, and 299,568 vertices take at most 2 ms.

### 7. Build large trees across workgroups

Preparing a mesh uses one workgroup for each step, so a single workgroup captures a
million triangles and fits their tree. Step 3 adds a sort. We have not measured the cost.

1. Time each preparation pass at 5,000, 100,000 and 1,000,000 triangles. Stop here if queries dominate in every realistic use.
2. Capture triangles and write keys from every workgroup.
3. Sort with Nibe's [device-wide sort](https://github.com/phayes/nibe/blob/db9e421b/docs/tutorial/sort.md), which the meshlet builder already uses.
4. Run `bvh_build_plan` and `bvh_refit` with one lane per node. They already allow it.

On an RTX 3050, Nibe built a tree of 262,650 triangles in 2.5 ms, after 0.8 ms for boxes and
sorting. That is the figure to aim for.

**Done when** the tree is identical to the single-workgroup tree, and preparing a
million triangles takes less time than 262,144 nearest-point queries on it.

### 8. Simplify one large mesh in patches

The simplifier gives each mesh one workgroup. Many small meshes fill the GPU, but one
mesh of 99,856 triangles takes 358 ms.

Crater's GPU simplifiers are not worth copying. They reproduce a CPU algorithm that takes
one step at a time, and its authors found that [no GPU version could reach five times](https://github.com/UverseLabs/crater/blob/0d1ff8bb104cde9a50d7bc0fb4cfb14b7dd96da3/benchmarks/reports/GPU_SIMPLIFY_SCREEN.md)
the CPU's speed. The method to take is its fastest CPU one, in
[`simplify_surface.rs`](https://github.com/UverseLabs/crater/blob/0d1ff8bb104cde9a50d7bc0fb4cfb14b7dd96da3/crates/crater/src/simplify_surface.rs):

- Sort vertices along a Morton curve and cut the list into patches.
- Number the patches. A vertex may move only if no neighbor belongs to a **later** patch.
- No triangle then has movable corners in two patches, so all patches can run at once.

Locking both sides of every border would freeze more vertices. Here one side stays free.

1. Assign patches and mark locked vertices from every workgroup. Pass the locks to the existing simplifier as [`VERTEX_LOCKED`](../shaders/simplification/simplify.wesl) tags.
2. Give each patch a goal. Start with an equal share of the triangles to remove, then compare with goals from a shared cost limit, which protects detailed regions.
3. Run the existing simplifier once per patch.
4. Merge, then repeat with new borders until the mesh reaches its goal.

This is the [patch scheme](roadmap_large_meshes.md#patches) of Phase 4.2 with a better
border rule. Build it there, so other operations can use it.

**Done when** 99,856 triangles reach a quarter in at most 40 ms, a closed mesh stays
closed, and the mean distance to the original surface is no more than 10% worse than today.

### 9. Build better trees

Revisit once steps 2 to 5 are in and timed. Splitting by surface area would save about
16% of the remaining node reads on the corpus, and a third on the million-triangle torus. Crater builds its trees on the CPU and puts four to
six triangles in each leaf.

Don't assume larger leaves help. On an RTX 3050, Nibe found that leaves of four
triangles made rays slower than single-triangle leaves, 1.17 against 1.46 times the
old speed. Four children per node with a stack did best, at 1.79.
Its [layout benchmark](https://github.com/phayes/nibe/blob/b6164b74/misc/verification/bvh_layouts/README.md)
is the place to test changes, starting with a run on Apple hardware.

**Go ahead only if** a layout beats the step 5 result by at least 15% on both GPUs, build
time included for a mesh queried 262,144 times.

### 10. Smaller gains

Take these when an application needs them.

- **Many lanes per query.** Crater gives each query 8 or 32 lanes that share the best distance found so far. This helps when there are too few queries to fill the GPU. Test it below about 4,096 queries.
- **Smaller results.** Pecania writes 48 bytes per query. Crater's GPU rays write 16. Offer a short form with the distance and face. Our counters could then move to a debug option.
- **Skip the copy.** On devices with shared memory, wgpu can map a result buffer directly. Copying 262,144 results to the CPU cost us at most about 1 ms, so this matters only for small, frequent batches.

## What not to copy

- **Booleans.** Crater's GPU only finds candidate pairs and assembles buffers. The exact cutting runs on the CPU. Its lead on a single Boolean comes from the CPU, so it offers no GPU method for our cutting stage. Continue with the [Boolean plan](../ROADMAP.md#optimize-boolean-batches).
- **Emulated 64-bit arithmetic.** Crater uses it to match its CPU results bit for bit. Pecania has no such need, and it is slow.
- **A CPU path for small meshes.** Crater runs some small jobs on the CPU because the round trip to the GPU takes longer. Pecania's callers keep data on the GPU.

## How to measure

- Compare versions in alternating order in one process, after warming up. Report the median.
- Agree on a quiet period first. Other GPU programs on the machine change the results.
- Give every GPU run a time limit.
- Test Metal on the M1 Max and Vulkan on the RTX 3050. A stack helped one search and slowed another on NVIDIA, so one GPU is not enough.
- Record what fails in the [experiment log](failed_experiments.md).

## Investigations to run

None of these has been done. Each one settles a choice in the steps above. Do the first
two before writing any shader code.

| Question | How to find out | What it decides |
|---|---|---|
| Does Pecania work with the current Nibe unchanged? | Move the pinned revision and run the full checks. | Whether step 2 is only a version change. |
| Does a stack help on Apple GPUs? | Time rays, box overlaps and nearest points on the M1 Max with the old and new Nibe, through both `_step` and `_next`. Nibe's timings are all from an RTX 3050. | Steps 2 and 5. |
| Do fewer node reads mean less time? | After step 3, time the 12 corpus meshes and the torus, and compare with the simulated reads. | Whether the simulation can guide step 9. |
| What does sorting cost? | Time tree preparation with and without the sort, at 1,000, 5,000 and 100,000 triangles. Find how many queries repay it. | Whether small meshes should skip the sort. |
| Do sorted trees speed up Booleans? | Time the standard Boolean and batches of 64 before and after step 3. Compare complete outputs. | Whether to do step 3 ahead of other Boolean work. |
| How much margin does a shortened ray need? | Work out the error bound on paper, then test ties, grazing hits and distant origins against the full scan. | Whether step 4 is safe for every ray. |
| Where does preparation time go on large meshes? | Time each pass at 5,000, 100,000 and 1,000,000 triangles. | Whether step 7 is worth doing. |
| How large must a weld be to need several workgroups? | Time both versions from 1,000 to 1,000,000 vertices. | The size at which Rust switches in step 6. |
| Which patch size suits simplification? | Compare time, distance to the original and rounds needed for patches of 1,000, 4,000 and 16,000 triangles. | Patch size and goals in step 8. |
| What explains any gap that remains? | After step 5, change one thing at a time: node size, result size, triangles per leaf. | What to try in steps 9 and 10. |

**Run them safely.** A search that runs too long can make macOS restart the GPU, which
also disturbs other programs. Start small, split long work into several dispatches, and
stop at the first failure. Do not test large shuffled meshes until step 3 is in.

Two design questions need a decision, not a measurement:

- Should Pecania or Nibe own the sorted build? Nibe has every part except the single-dispatch refit.
- Should callers be able to limit the nodes a query reads? A very slow search can run until the system stops it, and its results are lost. A limit would report the problem instead, but could refuse valid work.

## Prior art

Labels follow the [partitioning plan](roadmap_graph_partitioning.md#prior-art).

| Source | Licence | Use | What to take |
|---|---|---|---|
| Crater [`gpu_mesh_query.wgsl`](https://github.com/UverseLabs/crater/blob/0d1ff8bb104cde9a50d7bc0fb4cfb14b7dd96da3/crates/crater/src/shaders/gpu_mesh_query.wgsl) and [`gpu_mesh_raycast.wgsl`](https://github.com/UverseLabs/crater/blob/0d1ff8bb104cde9a50d7bc0fb4cfb14b7dd96da3/crates/crater/src/shaders/gpu_mesh_raycast.wgsl) | MIT | Ideas | Stacks that hold distances, stopping at the best hit, starting from the last result, and several lanes per query. |
| Crater [`gpu_mesh_cleanup.wgsl`](https://github.com/UverseLabs/crater/blob/0d1ff8bb104cde9a50d7bc0fb4cfb14b7dd96da3/crates/crater/src/shaders/gpu_mesh_cleanup.wgsl) | MIT | Ideas | A hash table shared by every workgroup, with stable output. |
| Crater [`gpu_mesh_refit.wgsl`](https://github.com/UverseLabs/crater/blob/0d1ff8bb104cde9a50d7bc0fb4cfb14b7dd96da3/crates/crater/src/shaders/gpu_mesh_refit.wgsl) | MIT | Ideas | Several small refit levels in one dispatch. |
| Crater [`simplify_surface.rs`](https://github.com/UverseLabs/crater/blob/0d1ff8bb104cde9a50d7bc0fb4cfb14b7dd96da3/crates/crater/src/simplify_surface.rs) | MIT | Ideas | Numbered patches that leave one side of each border free. |
| Nibe [tree layout benchmark](https://github.com/phayes/nibe/blob/b6164b74/misc/verification/bvh_layouts/README.md) | MIT or Apache-2.0 | Use | Timings of 15 tree layouts on an RTX 3050, and a harness for new ones. |
