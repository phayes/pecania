# Performance: searches and large meshes

**Status:** steps 1 to 8 are done on Metal and still need a run on the RTX 3050. Step 9 was
measured and dropped. Step 10 waits for an application that needs it.

[Crater](https://github.com/UverseLabs/crater/tree/0d1ff8bb104cde9a50d7bc0fb4cfb14b7dd96da3)
is a mesh library for the CPU and GPU. It beats Pecania at searching large meshes and at
work on one large mesh. This plan closes those gaps, using Crater's ideas where they fit
and faults of our own that the comparison exposed.

[So far](#results-so-far), rays are 1.4 to 7.8 times as fast as at the start, nearest points
1.6 to 3.6 times and large welds 15 times. Preparing 100,000 triangles or more is 7 to 8 times
as fast, and simplifying them about 35 times. Pecania now matches or beats Crater's GPU
code on these searches and welds, and simplifies 1.5 to 3.6 times as fast as its CPU code.
Crater still finds nearest points faster on two million triangles, and for fewer than about
65,000 points on a large mesh.

| Step | Change | Helps | Evidence |
|---|---|---|---|
| [1](#1-keep-the-benchmark) | Keep the comparison as a tool | Every later step | Done |
| [2](#2-update-nibe) | Use Nibe's stack for ray and box searches | Rays, box overlaps | Done, measured on Metal |
| [3](#3-sort-triangles-by-position) | Sort triangles by position before building the tree | Every search | Done, measured on Metal |
| [4](#4-stop-rays-at-the-best-hit) | Skip boxes behind the best hit | Rays | Done, measured on Metal |
| [5](#5-search-for-the-nearest-point-with-a-stack) | Search for the nearest point with a stack | Nearest point | Done, measured on Metal |
| [6](#6-weld-across-workgroups) | Weld with every workgroup | Large welds | Done, measured on Metal |
| [7](#7-build-large-trees-across-workgroups) | Build one large tree with every workgroup | Preparing large meshes | Done, measured on Metal |
| [8](#8-simplify-one-large-mesh) | Simplify a whole mesh at once | Large simplifications | Done, measured on Metal |
| [9](#9-build-better-trees) | Build better trees | Every search | Measured on both GPUs. Not worth it |
| [10](#10-smaller-gains) | Share lanes, shrink results, skip a copy | Small batches, readback | Crater's measurements |

## Where we stand

This was the starting point, before any step. [Results so far](#results-so-far)
follow. Median milliseconds on an M1 Max with Metal, on 23 December 2026. Pecania was at `cc1970c`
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
positions. Pecania keeps original vertices, and its results are 14 to 45% further from the
original surface on average. Crater's own GPU simplifiers were not timed. On the largest
mesh, its other two CPU methods took 63.9 and 114 ms.

The search mesh is a bumpy torus generated in rows, so its neighboring triangles are
already near each other in memory. That flattered Pecania, as the section on
[slow searches](#why-searches-were-slow) shows.

### Results so far

#### Compared with Crater

Median milliseconds on the M1 Max on 26 December 2026. Each library ran
[back to back](../tools/crater_reference/README.md#compare-fairly), so the GPU never waited for
CPU code. A speedup below 1 means Pecania is slower. A range covers the medians of repeated runs.

| Task | Pecania | Crater | Speedup |
|---|---:|---:|---:|
| **Crater on the GPU** | | | |
| Nearest point, bunny | 12.2 | 16.3 | **1.34** |
| Nearest point, 4,900 triangles | 18.5 | 26.0 | **1.41** |
| Nearest point, 99,856 triangles | 44.7 | 78.1 | **1.75** |
| Nearest point, 1,000,000 triangles | 102–107 | 104–107 | 1.0 |
| First hit, bunny | 9.2 | 11.8 | **1.28** |
| First hit, 4,900 triangles | 12.0 | 14.8 | **1.24** |
| First hit, 99,856 triangles | 15.3 | 20.5 | **1.34** |
| First hit, 1,000,000 triangles | 18.0–18.6 | 25.2–26.7 | **1.4** |
| Weld 5,808 vertices | 0.39–0.43 | 0.46–0.49 | **1.1–1.3** |
| Weld 299,568 vertices | 0.80–1.19 | 1.06–1.09 | 0.9–1.4 |
| **Crater on the CPU** | | | |
| Simplify 4,900 triangles to a quarter | 5.8 | 9.1 | **1.57** |
| Simplify 64 meshes of 4,900 triangles | 22.0 | 71.2 | **3.24** |
| Simplify 20,164 triangles | 6.3 | 22.5 | **3.57** |
| Simplify 99,856 triangles | 10.1 | 19.9 | **1.97** |
| Simplify 99,856 triangles, bumpy on one side | 15.1 | 22.9 | **1.52** |
| Simplify 300,304 triangles | 27.0 | 61.0 | **2.26** |
| 64 Booleans | 13.6 | 13.8 | 1.01 |
| 256 Booleans | 47.8 | 52.8 | **1.10** |
| 1,024 Booleans | 190 | 205 | **1.08** |
| **Crater on both** | | | |
| One Boolean, 900 and 1,250 triangles | 4.35 | 1.64 | 0.38 |

Searches use 262,144 points or rays. The bunny has 900 triangles, in the order of its file.
On the CPU, Crater uses all cores for Booleans and its fastest method for simplifying. That
method differs between meshes and is not always the [most accurate](#8-simplify-one-large-mesh).
For one Boolean, it does the cutting on the CPU.

#### Compared with the start

Median milliseconds on 23 December 2026. Each version ran two or three times in alternating
order. The libraries took turns, except on the million-triangle nearest points, so these are a
little slower than the times above.

| Task | Before | After step 3 | Now |
|---|---:|---:|---:|
| Nearest point, bunny | 44.8 | 16.8 | **12.6** |
| Nearest point, 4,900 triangles | 30.2 | 26.2 | **19.0** |
| Nearest point, 99,856 triangles | 102 | 63.7 | **44.8** |
| Nearest point, 1,000,000 triangles | 365 | 170 | **101** |
| First hit, bunny | 58.0 | 10.5 | **9.6** |
| First hit, 4,900 triangles | 16.8 | 14.0 | **12.3** |
| First hit, 99,856 triangles | 53.0 | 23.0 | **15.7** |
| First hit, 1,000,000 triangles | 143 | 31.8 | **18.3** |
| Weld 5,808 vertices | 1.13 | 1.13 | **0.41** |
| Weld 299,568 vertices | 18.4 | 18.4 | **1.25** |
| Prepare 1,024 triangles, then cast 1,000 rays | 1.36 | **1.17** | |
| Prepare 4,900 triangles | 3.06 | **1.91** | |
| Prepare 99,856 triangles | 51.2 | 45.2 | **7.4** |
| Prepare 1,000,000 triangles | 537 | 549 | **65** |
| Simplify 99,856 triangles to a quarter | 357 | | **10.1** |
| One Boolean, 900 and 1,250 triangles | 4.97 | **4.37** | |

The machine was less strictly idle for the last single Boolean figure. Box overlaps have no timing
yet.

#### Cleaning and connecting index lists

These [passes](index_lists.md) came after the steps above. The mesh has 1,000,000 triangles.
Median milliseconds, measured in turn with Crater:

| Task | Pecania | Crater GPU |
|---|---:|---:|
| Find the faces on each edge | 3.3 | **1.85** |
| Find the faces on each edge, triangles shuffled | 5.6 | **3.0** |
| Label loose pieces, edges already found | **2.0** | 2.5 |
| Find edges, then label loose pieces | 5.3 | **2.5** |
| Weld, then remove collapsed and repeated triangles | 7.0 | **4.7** |

At 20,164 triangles the two are within about 0.1 ms, except for the weld and cleanup, where
Pecania takes 1.0 ms and Crater 0.73.

Finding edges first used a sort on both vertices and took 12 ms. A hash table took 5.7 ms.
Trying slots near the lower vertex first brought it to 3.3 ms, because neighboring triangles
then use nearby memory. Crater groups edges by vertex and sorts within each group. It checks
the list on the CPU first and falls back to a full sort if one vertex has too many faces.
Pecania's list can already be on the GPU, so it uses one method that works for any list.

#### Making neighbors face the same way

This [flips triangles](index_lists.md#make-neighbors-face-the-same-way) after a third of them
were reversed. Crater does it on the CPU only and reports more detail about each piece.
Milliseconds, measured in turn with Crater, as median over two runs and fastest run:

| Triangles | Order | Pecania, edges already found | Pecania, with edges | Crater CPU |
|---:|---|---:|---:|---:|
| 20,164 | Original | **0.41 to 0.54** (0.37) | 0.59 to 0.78 (0.52) | 1.4 (1.3) |
| | Shuffled | **0.46** (0.39) | 0.61 to 0.63 (0.53) | 1.6 (1.4) |
| 1,000,000 | Original | **5.7 to 5.8** (3.4) | 10.5 to 12.1 (6.5) | 86 (84) |
| | Shuffled | **5.8 to 6.0** (3.6) | 11.8 to 12.2 (9.0) | 204 to 208 (197) |

A backup and a virus scanner were running. Both libraries flip the same triangles, apart from
which way the whole piece faces.

#### Normals, smoothing and curvature

These run on [neighbor lists](index_lists.md#compute-normals-smoothing-and-curvature) built
beforehand. The mesh has 1,000,000 triangles. Milliseconds, measured in turn with Crater, as
median and fastest run:

| Task | Pecania | Crater GPU | Crater CPU |
|---|---:|---:|---:|
| Vertex normals | **0.53** (0.50) | 1.32 (1.30) | |
| Ten Taubin pairs (20 rounds) | 3.1 (2.5) | **2.8** (2.2) | 9.8 (8.0) |
| Curvature | **1.9** (0.7) | 6.8 (2.8) | 196 (195) |
| Build the neighbor lists | **13** (8.0) | | 139 (133) |

The GPU slows down while a slow CPU task takes its turn, so medians vary by up to 40% between
runs. Crater's curvature also computes principal curvatures. It builds the lists on the CPU,
and the time here is for smoothing only.

Smoothing first took 5.4 ms. Reading four neighbors at a time and keeping the vertices that it
needs next to each other in memory brought it down.

#### Random points and distance between meshes

These [pick points on one mesh](index_lists.md#pick-random-points-and-compare-two-meshes) and
measure how far they are from another of the same size. There is one point per triangle.
Median milliseconds, measured in turn with Crater, over two runs:

| Task | Triangles | Pecania | Crater GPU | Crater CPU |
|---|---:|---:|---:|---:|
| Measure areas, once per mesh | 20,164 | **0.63 to 0.67** | | 1.7 |
| | 1,000,000 | **2.4 to 3.3** | | 49 |
| Pick points | 20,164 | **0.25 to 0.29** | 0.46 to 0.89 | |
| | 1,000,000 | **0.66** | 6.5 | |
| Distance to the other mesh | 20,164 | 1.8 | **1.7 to 1.8** | |
| | 1,000,000 | **153** | 203 | |

For the distance, Pecania starts from random points and Crater from the center of each triangle.
On this evenly divided mesh, their mean distances agree to within 0.1%.

#### Points inside a mesh

These find which of 262,144 random points [lie inside a closed mesh](prepared_geometry.md#test-which-points-are-inside).
Crater always finds the distance to the surface too. Median milliseconds, measured in turn with
Crater, over two runs:

| Triangles | Pecania, side only | Pecania, side and distance | Crater GPU, side and distance |
|---:|---:|---:|---:|
| 20,164 | **4.2** | **33 to 35** | 54 |
| 1,000,000 | **7.4** | **108 to 110** | 130 |

All answers match Crater's exact CPU test. Both meshes are closed rings.

#### Many Booleans at once

Each cut subtracts a teapot from a bunny. Pecania keeps every core of the GPU busy, and Crater
every core of the CPU. Median milliseconds:

| Booleans | Pecania, back to back | Crater CPU, back to back | Pecania, in turn | Crater CPU, in turn |
|---:|---:|---:|---:|---:|
| 64 | 13.6 | 13.8 | 21.8 | 14.3 |
| 256 | 47.8 | 52.8 | 58.3 | 54.1 |
| 1,024 | 190 | 205 | 250 | 223 |

Pecania is 1 to 10% faster when batches follow each other without a break. If the GPU has to
wait, it slows down, and the next batch pays for that. Taking turns with Crater's CPU code
makes Pecania 8 to 52% slower than Crater. Other GPU figures measured in turn with CPU
code may be too slow for the same reason.

At the start, 64 took 50.3 ms, in turn with Crater. The gain comes from
[larger batches and reused memory](boolean_performance.md#choose-a-batch-size), not from faster shaders.

Shuffling a mesh no longer makes searches read more nodes.

## Why searches were slow

A search tree groups triangles into nested boxes. The fewer boxes a query opens, the
faster it runs. Three things made our queries open too many. Steps 2 to 5 fixed them.

**The tree followed the file.** [`gather_surface`](../shaders/spatial/prepare.wesl) gave every triangle
the sort key 0. Nibe then grouped triangles that were next to each other in the index list,
wherever they were in space. Reordering a mesh's triangles changed nothing but the speed:

| Triangle order, 99,856 triangles | Nodes read per nearest point | Nodes read per ray |
|---|---:|---:|
| As generated, in rows | 659 | 314 |
| Shuffled | 55,348 | 72,327 |

These are counts from Pecania's own reports, averaged over 16,384 queries. Results were identical in every
order. With a million shuffled triangles, macOS stopped the search for disrupting the
display. A repeat of the shuffled 99,856-triangle run also failed.

**Searches climbed back up.** The old Nibe revision, `ee8b009`, had no stack. A
search returned to each parent node and read it again.

**Rays didn't stop at the first hit.** [`raycast`](../shaders/spatial/query.wesl) tested every
box along the whole ray, including those behind the best hit found so far.

A CPU simulation shows what each fix is worth. It covers the 12 meshes in the Boolean test
corpus, which have 144 to 1,250 triangles in their original file order. Each number is how many
times fewer nodes a query reads than before step 2, as a geometric mean with the
range in brackets. Pecania now builds the tree in bold, with a stack.

| Tree | Nearest point | Nearest point, with a stack | Rays | Rays, with a stack |
|---|---:|---:|---:|---:|
| File order | 1 | 2.2 | 1 | 2.1 |
| Sorted by position, keys still 0 | 1.3 (0.7–3.6) | 3.1 | 1.8 (0.9–5.7) | 3.9 |
| **Sorted with position keys** | **2.5 (1.2–6.4)** | **5.9** | **3.4 (1.2–11.5)** | **7.4** |
| Split by surface area | 2.9 (1.2–7.4) | 7.0 | 4.0 (1.3–14.6) | 8.9 |
| Split by surface area, up to 4 triangles per leaf | 5.1 (3.0–12.3) | 11.6 | 6.0 (3.1–19.1) | 12.7 |

On the million-triangle torus, sorting with keys reads 2.3 times fewer nodes for nearest
points and 5.9 times fewer for rays, before adding a stack.

The simulation ran 4,096 points and 4,096 rays on each mesh. Its rays already stop at the
best hit, in every row, so step 4 comes on top. Fewer reads don't
translate directly into time, because a stack uses memory and large leaves test more
triangles. Every step below needs a timed check.

## Steps

### 1. Keep the benchmark

**Done.** The [Crater reference](../tools/crater_reference/README.md) times searches, tree
preparation, welds, simplification and Booleans against Crater. It also counts nodes read
and simulates other trees. It is a separate crate, so Crater never becomes a dependency of
Pecania. It does not time box overlaps yet.

### 2. Update Nibe

Nibe [`c015cdd`](https://github.com/phayes/nibe/commit/c015cdd7) gave ray and box searches a stack of 32 entries. Existing loops need no
change. On an RTX 3050 with 262,000 triangles, rays ran 1.3 times as fast and box
overlaps 1.9 times, using the `_step` functions Pecania calls. The `_next` functions reached 1.8 and 2.0.

**Done on Metal.** Pecania now uses Nibe `802c773`. Rays took 6 to 14% less time. The stack made
the one-dispatch Boolean 18% slower, as a stack [did once before](failed_experiments.md#removed-switches-and-their-production-counterparts),
so that shader follows parent links with `bvh_cursor` instead.

Still to do:

1. Time Pecania's own box overlaps. In Nibe's benchmark on the M1 Max, the stack makes them 1.3 times as fast.
2. Compare `_step` with `_next` in `raycast` and `overlaps`. `_next` hides each node read, so keep a way to count visits and to stop on a damaged tree.
3. Check speed and compile time on the RTX 3050. Nibe's search shaders took about twice as long to compile, and the one-dispatch Boolean is already [slow to compile on NVIDIA](known_issues.md).

### 3. Sort triangles by position

Give each triangle a key from its position along a Morton curve, which keeps nearby
points close together in a list. Sort by that key, then build the tree from the keys.

Both halves matter. Sorting but leaving the keys at 0 made some meshes *slower* to search,
because the tree then splits by count instead of at gaps in space.

**Done on Metal.** [`sort_surface`](../shaders/spatial/prepare.wesl) computes the keys and sorts
the triangles, with the face ID breaking ties. One dispatch now fits the boxes of all
levels of the tree, an idea from Crater's [`refit_level_run`](https://github.com/UverseLabs/crater/blob/0d1ff8bb104cde9a50d7bc0fb4cfb14b7dd96da3/crates/crater/src/shaders/gpu_mesh_refit.wgsl).
A refit keeps the order of the last full build.

- Nearest-point counts on the corpus match the simulation within 11%. Pecania refuses two of the 12 meshes, `gear` and `oloid`, as it did before.
- Shuffling the measured meshes did not change the number of reads. It can change a little when several triangles share a key, because those keep their input order.
- Searches return the same results as the full scan.
- Preparing about 1,000 triangles and casting 1,000 rays takes 14% less time.

[Adaptive verification](mesh_booleans.md) relied on trees in file order and would have
refused valid Booleans. It now accepts any order.

### 4. Stop rays at the best hit

Pecania used to follow the whole ray on purpose: rounding could hide a triangle that ties
with the best hit, or one just in front of it.

**Done on Metal.** A ray now stops a small, [proven margin](numerical_contract.md#ray-searches)
past its best hit. No change to Nibe was needed.

- On the 99,856-triangle torus, each ray tests 62% fewer triangles, 2.5 instead of 6.5, and reads 34 nodes instead of 78.
- Hits match the full scan bit for bit on shared edges, coplanar duplicates, grazing hits and distant origins.
- The margin alone was not enough. On rare grazing rays, about one in ten thousand, a hit was computed in front of its own box and hid the right triangle. Such a hit now moves back to its box.

Parity rays use box overlaps and still see every crossing.

### 5. Search for the nearest point with a stack

**Done on Metal**, with 25 to 30% less time up to 99,856 triangles. A million triangles
take 101 ms, which meets the goal of 120 ms. The search now lives in
[`prepared.wesl`](../shaders/spatial/prepared.wesl). Four changes made the difference:

- **A stack with distances**, as in Crater. It reads 56% fewer nodes. Alone it helped small meshes by about 20% and large ones not at all.
- **Short walks.** GPU lanes run in groups, and a lane that reaches a triangle early waits for the others. Each lane now walks at most four nodes before testing a triangle.
- **Lanes that take more work.** The slowest 1% of searches read over three times as many nodes as the average. In large batches, a lane that finishes starts another point.
- **Points sorted by position**, for large batches on large meshes. Neighboring lanes then read the same parts of the tree.

The first three saved only 11% on a million triangles, where most of the time goes to
reading memory. We looked for the cause before sorting the points:

- Storing triangles in tree order made no difference.
- Skipping triangles by the distance to their plane made no difference.
- Crater's nodes and triangles take about 37 MB there, and ours 128 MB.

Median milliseconds for 262,144 random points, back to back without CPU code in between,
on 23 December 2026. The sort is included:

| Triangles | Unsorted | Sorted | Crater GPU |
|---:|---:|---:|---:|
| 300,304 | 63.5 | 63.6 | 99.0 |
| 399,424 | 75.0 | 70.6 | 90.8 |
| 550,564 | 90.8 | 79.5 | 105 |
| 749,956 | 114 | 89.6 | 97.0 |
| 1,000,000 | 143 | **101** | 104 |
| 1,999,396 | 246 | 151 | **123** |

The sort itself costs so little that points already in order take the same time with or
without it. It pays off from about 400,000 triangles and 32,768 points, so
`PreparedSurface::nearest` sorts from there on. The gain grows with the batch, but
Crater is faster for small ones. On a million triangles:

| Points | Unsorted | Sorted | Crater GPU |
|---:|---:|---:|---:|
| 8,192 | 9.5 | 10.3 | **3.7** |
| 16,384 | 16.5 | 14.9 | **6.9** |
| 32,768 | 26.4 | 21.1 | **13.2** |
| 65,536 | 43.0 | 35.0 | **27.6** |
| 262,144 | 143 | **101** | 104 |
| 1,048,576 | 529 | **328** | 408 |

Above 131,072 triangles, Crater puts 32 lanes on each point. **We tried the same and
dropped it.** The lanes shared a list of boxes and the best distance so far. The best of
seven versions took 175 ms on a million triangles and 139 ms on 300,304, slower than one lane
per point. It read about 1.7 times as many nodes, and the lanes kept waiting for each other.

Nibe's [Metal endpoint fault](https://github.com/phayes/nibe/blob/db9e421b/docs/known_issues.md#metal-bvh-endpoint-hits)
still occurs in Nibe's own search. Pecania no longer uses that code, and a test covers a
limit exactly equal to the distance.

Still to try:

- Find out why small batches on a large mesh are slow.
- Start from the last result, for points that move a little between calls. `PointJob` already takes a limit, so this needs only a retry when nothing is found.

### 6. Weld across workgroups

[`weld_vertices`](../shaders/mesh/weld.wesl) ran in a single workgroup, so most of the
GPU sat idle on a large mesh.

**Done on Metal.** Every workgroup now fills one shared hash table, as in Crater, and Nibe's
[device-wide compaction](https://github.com/phayes/nibe/blob/db9e421b/shaders/device/compact.wesl)
numbers the results. 299,568 vertices take 1.25 ms instead of 18.4, and 900,912 take 1.9 ms
instead of 59. The level-of-detail build uses the same weld.

Many workgroups win from about 1,000 vertices, so Rust switches at 1,024. Both versions
match a CPU weld exactly, for all three ways to compare keys. A row is still refused after
256 probes. The table is at most half full, so only input built to collide should reach that.

Removing duplicate triangles works the same way in Crater. Add it later if
[general input](roadmap_general_input.md) needs it.

### 7. Build large trees across workgroups

Preparing a mesh used one workgroup for each step, so a single workgroup sorted a
million triangles and fitted their tree. That took longer than searching the mesh 262,144
times, which takes 152 ms.

**Done on Metal.** Every workgroup now shares the sort, using Nibe's
[device-wide sort](https://github.com/phayes/nibe/blob/db9e421b/docs/tutorial/sort.md), and the
two steps that build the tree:

| Triangles | One workgroup | Many workgroups |
|---:|---:|---:|
| 10,000 | 3.6 ms | 1.6 to 2.1 ms |
| 20,000 | 7.4 ms | 2.2 ms |
| 99,856 | 45 ms | 7.4 ms |
| 1,000,000 | 549 ms | 65 ms |

The trees are identical, bit for bit, including after a refit. The sort borrows the node
buffer, so the build needs no more memory. Rust switches at 8,192 triangles, for a mesh
with at least an eighth of the batch. Smaller shares already keep the GPU busy.

Still to do:

1. Capture and gather triangles from every workgroup. One workgroup still does this, and it takes most of the 65 ms.
2. Time batches with a few large meshes, and try a lower limit than 8,192. Neither limit is tuned.

### 8. Simplify one large mesh

The simplifier used to give each mesh one workgroup. Many small meshes fill the GPU, but one
large mesh does not. A first answer cut the mesh into patches and simplified those at once,
with vertices on the cuts held in place.

**Done on Metal.** [`Runtime::simplify`](surface_simplification.md) now works on every vertex
of every mesh at once. Each position picks a cheap merge, the cheapest picks that do not disturb
each other go ahead together, and the next round starts from the result. There are no patches
and no cuts. Reducing to a quarter, in milliseconds, back to back:

| Mesh | One workgroup | In patches | At once | At once, fitted | Crater CPU, fastest |
|---|---:|---:|---:|---:|---:|
| 4,900 triangles | 16.6 | 11.9 | **5.8** | 6.2 | 9.1 |
| 20,164 | 65 | 16.8 | **6.3** | 6.6 | 22.5 |
| 99,856 | 359 | 24.0 | **10.1** | 10.8 | 19.9 |
| 99,856, bumpy on one side | 608 | 32.4 | **15.1** | 15.8 | 22.9 |
| 300,304 | 1,600 | 60.1 | **27.0** | 28.8 | 61.0 |
| 64 meshes of 4,900 | 38.4 | | **22.0** | | 71.2 |

The next table gives the mean distance to the original, at 262,144 points spread evenly over each surface.
It is relative to Crater's surface fit, its most accurate method. Lower is better.

| Mesh | In patches | At once | At once, fitted |
|---|---:|---:|---:|
| 4,900 triangles | 1.25 | 1.19 | **1.07** |
| 20,164 | 1.32 | 1.33 | **1.08** |
| 99,856 | 1.23 | 1.14 | **1.03** |
| 99,856, bumpy on one side | **0.98** | 1.54 | 1.10 |
| 300,304 | | 1.53 | **1.20** |

On the mesh that is bumpy on one side, patches were closer on average because each one had to
keep an equal share of the triangles. The new version ranks merges by cost across the whole
mesh, so no area has a share of its own.

Separate parts of a result could touch before, which left up to 11 edges with more than two
triangles. With `avoid_contacts`, no result has any. Crater's results have none either.

[Levels of detail](meshlets.md#build-levels-of-detail) use the same code. Their builds went from
503 to 422 ms for a ring of 518,000 triangles, and from 245 to 234 ms for 108,000 loose leaf triangles.

What the trials showed:

- **An unused round** costs about 0.2 ms at 99,856 triangles, so a tight limit on rounds pays off.
- **Listing the positions that are left** every second round saves time. Most lanes would otherwise find nothing to do in later rounds.
- **Keeping four merges per position** instead of one was slower.
- **In patches of 512 triangles**, the worst point could be twice as far off as with 1,024. Patches of 4,096 took about twice as long.

Crater's GPU simplifiers were not worth copying. They reproduce a CPU algorithm that takes
one step at a time, and its authors found that [no GPU version could reach five times](https://github.com/UverseLabs/crater/blob/0d1ff8bb104cde9a50d7bc0fb4cfb14b7dd96da3/benchmarks/reports/GPU_SIMPLIFY_SCREEN.md)
the CPU's speed.

Still to try: spread triangles more evenly over a mesh that is bumpy on one side.

### 9. Build better trees

**Decided: keep today's tree.** A new layout had to be at least 15% faster on both GPUs, and
none is. Nibe's [layout benchmark](https://github.com/phayes/nibe/blob/b6164b74/misc/verification/bvh_layouts/README.md)
gives these speeds relative to today's binary tree with a stack, on three meshes of 262,000 triangles
for the M1 Max and four for the RTX 3050. Higher is faster:

| Tree | Rays, M1 Max | Rays, RTX 3050 | Boxes, M1 Max | Boxes, RTX 3050 |
|---|---:|---:|---:|---:|
| Four children per node | 1.24 | 1.23 | 0.56 | 0.92 |
| The same, built on the GPU | 1.15 | 1.05 | 0.55 | 0.56 |
| Up to four triangles per leaf | 0.66 | 0.80 | 0.68 | 0.66 |
| Both | 0.86 | 0.97 | 0.49 | 0.67 |

- Four children help only rays, and most of the gain is lost when the GPU builds the tree.
- Larger leaves make searches slower, although they read fewer nodes. Crater uses four to six triangles per leaf.
- Splitting by surface area would save about 16% of node reads on the corpus and a third on the million-triangle torus. We know of no GPU build fast enough to make that pay, and fewer reads often save less time than they suggest.

The benchmark does not cover nearest points. If a million triangles must get faster, try a
smaller layout for that search alone.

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

Each one settles a choice in the steps above.

| Question | How to find out | What it decides |
|---|---|---|
| Do fewer node reads mean less time? | Time all corpus meshes and the torus, and compare with the simulated reads. On the bunny, reads fell 6.6 times for nearest points but time only 2.7. | Whether the simulation can guide later work on trees. |
| Do sorted trees speed up batches of Booleans? | Time 64 Booleans before and after step 3. | How much Boolean work remains worth doing. |
| Would rays gain from the nearest-point changes? | Try short walks and lanes that take more rays. Rays vary less in length, so expect less. | More speed for step 4. |
| What explains any gap that remains? | After step 5, change one thing at a time: node size, result size, triangles per leaf. | What to try for nearest points on a million triangles, and in step 10. |

**Run them safely.** A search that runs too long can make macOS restart the GPU, which
also disturbs other programs. Start small, split long work into several dispatches, and
stop at the first failure. Do not test large shuffled meshes on a version before step 3.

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
