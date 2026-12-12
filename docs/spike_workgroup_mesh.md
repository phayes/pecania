# Spike: one workgroup edits one whole mesh

Status: measured on 8 December 2026 on an Apple M1 Max through Metal. **No
other backend or GPU was measured.** The phase 1 library kernel was measured
against variant A on 9 December 2026; see
[Phase 1 benchmark gate (P1.7)](#phase-1-benchmark-gate-p17).

For the original commit IDs see [reproducing earlier measurements](workgroup_next.md#reproducing-earlier-measurements).

**The spike kernels were retired on 9 December 2026**, after the owner
accepted that gate's result. Variants A, B and B2, the pointer check, their
shaders (`runtime_shaders/spike_{a,b,b2,flat,pointers}.wesl`), their Rust
(`src/gpu/spike_{a,b,pointers}.rs`), their tests and `spike_export_wgsl` are
last present at commit `02de2f1`. This report is kept as measured; where it
names those files, tests or kernel rows, check out that commit to run them.
What remains: the benchmark (`spike_workgroup_mesh_benchmark` in
`src/gpu/spike_bench.rs`), which now times the legacy baseline and the
library kernel; the baseline (`src/gpu/spike_baseline.rs`); the inputs
(`src/workgroup/harness/spike_mesh.rs`); and the checks, in `src/workgroup/harness/validate.rs`.
`flat_export_wgsl` writes the WGSL for Tint, including the Nibe link kernel.

**The library kernel's benchmark-only variants were removed on 9 December
2026**, at the start of phase 2, which changes the layout they copy
(`runtime_shaders/flat_bench_*.wesl`, `runtime_shaders/flat_split/`,
`src/gpu/flat/variants.rs`, and the `pending`, `double`, `one-word`, `wg`
and `split` rows of the benchmark). They are last present at commit
`47b749f`. To rerun the P1.7 gate there, for example on a second backend,
check out Nibe at `795a0b4` beside it, since Nibe is a path dependency;
`Cargo.toml` at that commit already pins `phayes/wgpu` at `644baca`.

On current `master`, use `--all-features` for the benchmark that
compares both runtimes. The workgroup harness runs with the default
features. The original commands below apply to the measured revisions.

The agreed outer shape is one workgroup per small mesh, many meshes per
dispatch, and one dispatch per edit batch. This spike measures how the lanes
of that workgroup should share the work, with Delaunay edge flips on meshes
of about 8K faces as the workload.

## Bottom line

**Recommendation: variant A, the ribbon-free mesh with all lanes
cooperating.** Variant B should not be pursued for this consumer.

- **A beats today's flips by a wide margin.** One all-edges batch takes 8–9x
  less GPU time for one mesh and 17–23x less for 64 or 256 meshes. A full
  Delaunay settle takes 31–52x less for 1 or 8 meshes and 72–167x less for
  64 or 256. A batch is 1 dispatch instead of 155–156.
- **A holds a tenth of the memory:** 36 bytes of topology per face against
  359–411, and 32 bytes of scratch per face against about 250.
- **A settled every mesh to zero violations.** The baseline, at its default
  patch size and capacity, left 11–677 violations in three of the four
  inputs at 64 and 256 meshes because patches ran out of room.
- **B's fast part covers too little.** With 128 groups, 57–62% of interior
  edges have all four corners in one group; with 256 groups, 43–48%. Under
  real ribbon rules it would be 23–30% and 8–11%. Stage 1 alone leaves
  39–56% of the Delaunay violations.
- **A complete B is slower than A.** With stage 2 (the cheapest faithful
  design found), a settle takes 1.05–5.5x A's time and an all-edges batch
  1.5–9.7x at 64 and 256 meshes. It also carries A's whole state plus its
  own.
- **B waits for its slowest lane.** On the sphere in input order, one lane's
  group holds a pole and walks 768 edges; an all-edges batch takes 23 ms
  where A takes 1–2 ms.
- **256 lanes is the better workgroup size for A** at 1 mesh (1.7–1.9x
  faster than 128). At 256 meshes the two are within noise.

The numbers are for 8K-face meshes on one GPU and one backend. Whether A's
lead over B holds elsewhere is untested; its lead over the baseline is large
enough that the direction is unlikely to change.


## How to run

```bash
# Correctness of every kernel, the storage-pointer check, and the validator's own tests
cargo test --release --lib spike_ -- --include-ignored --nocapture
```

```bash
# The benchmark (about 9 minutes at the defaults; run it on AC power)
MOPMESH_BENCH=1 cargo test --release --lib spike_workgroup_mesh_benchmark -- --ignored --nocapture
```

Benchmark settings, all optional: `MOPMESH_BENCH_FACES` (faces per mesh,
default 8192), `SPIKE_BATCHES` (meshes per batch, default `1,8,64,256`),
`SPIKE_LANES` (workgroup sizes, default `128,256`), `SPIKE_KERNELS` (any of
`baseline,a,b,lib,pending,double,one-word,wg,split`, default all; `lib` is
the library's flip kernel and the last five its benchmark-only variants,
which need `lib`), `MOPMESH_BENCH_RUNS` (timed runs per row, default 5,
after one warm-up). Since the variants were removed, only `baseline` and
`lib` remain. The library and variant rows were added for the
[P1.7 gate](#phase-1-benchmark-gate-p17), whose runs used 9 runs per row
and never included `baseline` or `b`.

## Step 0: the toolchain

**It worked, with no source changes.** The worktree now builds on
`phayes/wgpu` at `644baca7df94cbb4f20115c440abb5247a1f211b` (wgpu and naga
31.0.0 with the Naga inline pass), the rev `/opt/nibe/Cargo.toml` pins.
Only `Cargo.toml` and `Cargo.lock` changed.

- The whole existing suite passes on the fork:
  `cargo test --release --all-targets -- --include-ignored`, 61 library
  tests (the spike's included) and every integration test.
- `src/gpu/spike_pointers.rs` runs a kernel whose functions take
  `ptr<storage, array<u32>, read_write>`, `ptr<storage, array<atomic<u32>>,
  read_write>` and a pointer to one atomic element, and call `arrayLength`
  through a pointer. It compiles through `wesl` 0.6.0 and the results read
  back from Metal are correct.
- `wesl` accepts `requires unrestricted_pointer_parameters;`, but only
  after the module's imports. The pointer kernel also compiled and ran
  without the directive, so the fork does not demand it; whether `wesl`
  writes it into the WGSL it emits was not checked. wgpu needed no flag:
  the kernels ran through an ordinary `create_shader_module`.
- Every spike kernel uses storage pointers (`spike_flat.wesl` declares no
  bindings at all), so the spike runs only on the fork. The baseline was
  measured on the same fork build.

## What was built

All three kernels get the same inputs and the same checks. A batch of N
meshes is N copies of one input, each copy with its vertices nudged
differently, so a kernel that read another mesh's rows would fail its checks.

### The flat layout (variants A and B)

`runtime_shaders/spike_flat.wesl`. A batch is one set of buffers; each mesh
is a range of every buffer, given by an 8-word descriptor (vertex, edge and
face base and count), and stores mesh-local IDs. One `u32` per entry, never
storage vectors:

| Relation | Words | Contents |
|---|---:|---|
| EV | 2 per edge | the edge's two vertices, in its stored order |
| FE | 3 per face | `edge << 1 \| reversed`, in winding order |
| EF | 2 per edge | the face running the edge forward, then the one running it reversed |

- Putting each face in the EF slot that matches its direction means a flip
  never searches for "the other face", and orientation errors show up as a
  slot collision.
- A flip rewrites 12 words: the edge's EV and EF rows, both faces' FE rows,
  and one EF word each of the two outer edges that change face.
- Whether the new edge c–d already exists is checked by walking the faces
  around c through EF. No vertex-to-edge relation is stored.
- Face vertices are not stored; they are read through FE and EV.

### Variant A: ribbon-free, all lanes cooperate

`runtime_shaders/spike_a.wesl`, `src/gpu/spike_a.rs`. One dispatch, one
workgroup per mesh:

1. Lanes, striped over vertices, zero the mesh's claim words.
2. Lanes, striped over edges, offer each edge to the rule. A wanted edge is
   appended to the mesh's candidate list in storage (its edge and four
   corners, 5 words) through one workgroup atomic counter.
3. Rounds, striped over the candidate list, two storage barriers each:
   - **Bid.** A candidate with a corner already taken is dropped. The others
     `atomicMax` their bid into their four corners' claim words.
   - **Resolve.** A candidate that holds all four corners walks around c; if
     c–d already exists it is dropped, otherwise it is selected and marks
     its corners taken.
   - The loop ends when no candidate is undecided (a workgroup counter read
     with `workgroupUniformLoad`) or at the round bound (48).
4. Selected candidates flip. They share no vertex, so their writes are
   disjoint.

A bid is `round + 1` in the top 6 bits, 10 hash bits, then the edge index in
the low 16. Later rounds outbid earlier ones, so the claim table is never
cleared between rounds, and the edge index makes every bid unique. This
limits a mesh to 65,535 edges and a batch to 61 rounds.

### Variant B, stage 1: one lane per vertex group

`runtime_shaders/spike_b.wesl`, `src/gpu/spike_b.rs`. This is **not** the
brief's "patches with ribbons"; it is a cheaper thing that keeps B's defining
property, and so bounds B's speed from above.

- The vertices are split on the CPU into at most LANES connected groups
  (`spike_mesh::partition`: farthest-point seeds, then every vertex joins its
  nearest seed by edge hops). The mesh is renumbered so each group is
  contiguous, to give lanes the locality real patches would have.
- Lane p owns group p. It walks, serially, a static list of the edges whose
  two ends are in its group, and flips each wanted edge whose other two
  corners are in its group too. A later edge sees the earlier flips.
- There are no claims, no rounds, and no barrier between flips.
- **Why no ribbons are needed.** Every row a flip reads or writes belongs to
  an edge or face that touches one of its four corners, and such a row is
  only ever rewritten by a flip that has that vertex as a corner. If all four
  corners are in group p, only lane p can touch those rows. Codex reviewed
  this argument and found no race.
- What it costs to hold: one label word per vertex and the lane table
  (two words per lane, then one word per walked edge).

Stage 1 leaves every edge whose quad spans two groups.

### Variant B, stage 2

`runtime_shaders/spike_b2.wesl`. Stage 1 was close enough to A on the easy
part of the work (see [Results](#results)) that stage 2 was built. Codex was
consulted on the design and chose the same one from four candidates:

| Candidate | Why not |
|---|---|
| Several vertex labelings, one serial phase each | A lane's edge list goes stale when another labeling flips, so each phase needs a parallel pass that re-buckets every edge; quads that span a border in every labeling never flip |
| The existing ownership-migration protocol | 14 words per vertex, 6 per request, 8 per patch, and about 154 host passes |
| Per-vertex locks, no barriers | WGSL orders plain storage writes between invocations only at `storageBarrier()`; taking a lock does not make the previous holder's EV, FE and EF writes visible. Not portable |
| **Claim rounds for the leftover edges (built)** | – |

The built design, in one dispatch: stage 1's serial phase, a storage
barrier, then variant A's whole machinery (claim table, candidate list,
rounds, apply) over the edges stage 1 cannot reach.

- **State:** everything B stage 1 holds, plus everything A holds, plus one
  "home lane" word per edge.
- **Phases:** one serial phase, then A's: 3 barriers plus 2 per round.
- **A trap found on the way.** A stage 2 flip can move an edge so that its
  whole quad lies inside a group whose lane's list does not hold it. With a
  "stage 2 takes edges that span groups" rule, neither phase ever offers
  that edge to the rule, and a settle ended with a real violation (0.043
  rad past the threshold) on one mesh. The fix is the home-lane word: stage
  2 takes every edge except those whose quad is wholly inside their home
  lane's group. The serial phase must also check all four corners, not
  two. Static per-lane lists are only safe while no flip crosses a group.

### Baseline

`src/gpu/spike_baseline.rs`. The N meshes of a batch are joined into one
`Mesh` of disconnected parts at the default patch size (512) and uploaded
as one `GpuEditableMesh` at the default `EditCapacity`, so the cross-patch
passes are paid once per batch. The settle uses the Delaunay example's own
shader (`examples/shaders/delaunay.wesl`) followed by `finish_pass`; the
all-edges batch uses `EdgeFlipQuery::encode`. The example's dispatch is
recorded through `pipeline::dispatch_grid_groups`, so it is timed like every
other pass.

## Inputs and method

- **Inputs** (`spike_mesh::inputs`): a 65x65 grid sheared and jittered as in
  the Delaunay example (8,192 faces, 12,416 edges, 4,096 violations), a UV
  sphere of 45 rings by 90 segments with valence-90 poles, twisted about its
  axis so its quads are sheared (7,920 faces, 11,880 edges, 3,870
  violations), and a copy of each with vertex IDs, face order and corner
  order shuffled.
- **Workloads:** one batch requesting every edge, and a Delaunay settle:
  batches until one flips nothing. The settle reads each batch's counts
  back; that readback is not timed.
- **Timing:** GPU timestamps around every compute pass, summed. Every run
  uses a fresh upload. Each row is 5 timed runs after one warm-up; tables
  give the smallest and largest run and the median.
- **Noise.** Small jobs on this GPU vary by up to 3x between runs (for
  example 1.3–4.0 ms for the same 8-mesh batch), and an 8-mesh batch can
  measure slower than a 64-mesh one. The likely cause is the GPU's power
  state; it was not investigated. Read the ranges, not single medians.

### Correctness checks

Run by `cargo test --release --lib spike_ -- --include-ignored`, and again
on the last run of every benchmark row:

- **Relations agree** (A and B): every face's edges chain head to tail, and
  EF holds exactly the faces that FE says run each edge, in the right slot.
- **Valid surface** (all three): no repeated corner, no directed edge used
  twice (so no duplicate edge and at most two faces per edge), the faces
  around every vertex form one fan, and the same vertices, face count, edge
  count and boundary-edge count as the input.
- **Delaunay violations** are recounted on the CPU from the positions.
- The checks are themselves tested: on hand-broken meshes, and on a build
  of variant A whose flip skips one EF write
  (`spike_checks_catch_a_flip_that_misses_one_relation`).
- The tests use mixed batches (grid, sphere and their shuffles together),
  so meshes in one batch differ in size.

## Results

One run of the whole matrix, 5 timed runs per row after one warm-up, at
commit `6324ea8` plus small edits that do not touch the timed kernels
(the baseline's scratch accounting and two test-code checks). The committed
code differs from the measured build in one more way: `flip_quad` now tests
a compile-time `FAULT` constant, which is 0 outside one test. A shorter run
at the final commit (batches of 1 and 64, 2 runs per row, AC power) fell
inside the ranges below. **Power:** AC, with
Low Power Mode off, checked with `pmset -g batt` and `pmset -g` before and
after the run; the system power log shows AC from 17:27 and the run started
after that. The complete output, with wall times and per-row notes, is in
[spike_workgroup_mesh_raw.md](spike_workgroup_mesh_raw.md).

Kernel names: `A 128` is variant A with 128 lanes. `B 128` is stage 1 only
and does not finish the job. `B2 128` is B with stage 2. "64 sweeps" lets
each lane repeat its walk until it flips nothing.

### One batch requesting every edge: GPU ms, median (min–max)

| input | kernel | 1 mesh | 8 meshes | 64 meshes | 256 meshes |
|---|---|---:|---:|---:|---:|
| skewed grid 65x65 | baseline | 8.91 (8.88–8.93) | 12.89 (12.85–14.09) | 54.74 (46.15–56.65) | 175.16 (169.83–178.62) |
|  | A 128 | 1.94 (1.90–1.99) | 3.78 (3.71–4.13) | 4.40 (2.50–6.99) | 10.28 (9.30–12.09) |
|  | A 256 | 1.08 (1.05–1.09) | 3.95 (1.30–4.01) | 2.38 (1.56–5.13) | 8.48 (7.89–10.22) |
|  | B 128, 1 sweep | 1.75 (1.75–1.76) | 3.21 (2.36–3.72) | 4.27 (2.71–7.63) | 12.47 (11.46–15.62) |
|  | B2 128, 1 sweep | 2.84 (2.81–2.88) | 3.69 (3.69–5.08) | 4.16 (4.14–5.93) | 19.82 (14.27–22.14) |
|  | B 256, 1 sweep | 0.70 (0.69–0.70) | 1.51 (1.46–1.63) | 2.92 (2.25–4.37) | 10.62 (9.77–11.63) |
|  | B2 256, 1 sweep | 1.44 (1.43–1.48) | 1.99 (1.97–3.22) | 4.56 (2.57–6.77) | 17.81 (13.30–19.44) |
| twisted sphere 45x90 | baseline | 9.80 (9.72–11.20) | 13.40 (13.37–14.18) | 55.75 (48.44–56.94) | 176.30 (175.27–179.37) |
|  | A 128 | 2.01 (2.00–2.05) | 3.28 (2.94–3.83) | 2.51 (2.48–3.80) | 12.90 (11.41–14.54) |
|  | A 256 | 1.08 (1.06–1.12) | 4.08 (3.83–4.13) | 2.80 (2.31–4.04) | 9.89 (6.89–14.81) |
|  | B 128, 1 sweep | 23.40 (23.03–23.74) | 24.61 (24.47–24.95) | 25.29 (25.22–25.32) | 54.30 (54.14–59.94) |
|  | B2 128, 1 sweep | 24.85 (24.47–25.02) | 26.15 (26.08–26.30) | 27.21 (27.03–27.23) | 57.16 (57.10–65.72) |
|  | B 256, 1 sweep | 13.33 (13.29–13.42) | 14.15 (14.07–14.22) | 14.63 (14.55–14.67) | 63.28 (62.19–65.74) |
|  | B2 256, 1 sweep | 14.22 (14.13–14.44) | 15.33 (15.28–15.41) | 15.99 (15.90–16.04) | 74.39 (62.25–89.12) |
| skewed grid 65x65 shuffled | baseline | 9.83 (9.81–9.86) | 14.96 (14.94–15.11) | 66.04 (56.78–68.21) | 204.70 (203.69–210.93) |
|  | A 128 | 2.34 (2.32–2.38) | 3.58 (2.81–4.28) | 3.40 (3.35–8.71) | 10.64 (9.84–11.82) |
|  | A 256 | 1.28 (1.28–1.29) | 1.72 (1.70–5.20) | 3.00 (2.34–3.92) | 12.09 (10.79–16.12) |
|  | B 128, 1 sweep | 1.26 (1.25–1.26) | 2.37 (1.87–2.85) | 3.46 (2.20–5.62) | 10.24 (7.86–13.17) |
|  | B2 128, 1 sweep | 2.31 (2.31–2.65) | 4.05 (3.17–4.46) | 4.92 (3.62–6.78) | 18.37 (14.09–21.13) |
|  | B 256, 1 sweep | 0.65 (0.65–1.34) | 1.45 (1.39–1.58) | 3.41 (1.83–3.79) | 7.58 (7.40–8.20) |
|  | B2 256, 1 sweep | 1.42 (1.40–1.45) | 1.98 (1.97–5.18) | 5.41 (2.98–7.62) | 19.24 (11.61–21.22) |
| twisted sphere 45x90 shuffled | baseline | 11.08 (11.04–11.11) | 17.54 (17.48–18.72) | 69.93 (67.35–72.25) | 223.13 (222.25–231.75) |
|  | A 128 | 2.24 (2.22–2.26) | 3.77 (2.78–4.31) | 3.37 (3.27–4.47) | 11.44 (9.79–12.26) |
|  | A 256 | 1.26 (1.23–1.26) | 2.51 (2.25–2.67) | 3.21 (2.36–3.95) | 9.77 (8.80–13.83) |
|  | B 128, 1 sweep | 1.16 (1.15–1.16) | 2.17 (2.13–2.60) | 3.73 (3.29–5.73) | 11.88 (7.04–13.54) |
|  | B2 128, 1 sweep | 2.34 (2.34–2.35) | 3.16 (3.13–4.53) | 5.07 (3.69–6.36) | 14.52 (12.75–15.54) |
|  | B 256, 1 sweep | 0.55 (0.55–0.55) | 1.77 (1.62–2.12) | 3.38 (2.36–3.88) | 7.13 (6.66–8.72) |
|  | B2 256, 1 sweep | 1.38 (1.36–2.00) | 2.26 (1.91–3.08) | 4.98 (3.51–7.61) | 20.21 (11.05–20.93) |

### One batch requesting every edge: median GPU time relative to A 256, range over the four inputs

| kernel | 1 mesh | 8 meshes | 64 meshes | 256 meshes |
|---|---:|---:|---:|---:|
| baseline | 7.68–9.07x | 3.26–8.70x | 19.91–23.00x | 16.93–22.84x |
| A 128 | 1.78–1.86x | 0.80–2.08x | 0.90–1.85x | 0.88–1.30x |
| A 256 | 1.00–1.00x | 1.00–1.00x | 1.00–1.00x | 1.00–1.00x |
| B 128, 1 sweep | 0.92–21.67x | 0.81–6.03x | 1.15–9.03x | 0.85–5.49x |
| B2 128, 1 sweep | 1.80–23.01x | 0.93–6.41x | 1.58–9.72x | 1.49–5.78x |
| B 256, 1 sweep | 0.44–12.34x | 0.38–3.47x | 1.05–5.23x | 0.63–6.40x |
| B2 256, 1 sweep | 1.10–13.17x | 0.50–3.76x | 1.55–5.71x | 1.59–7.52x |

- The baseline's 156 passes cost about 9–11 ms even for one mesh.
- A's time grows far slower than the batch: 256 meshes cost 5–10x one mesh.
- B stage 1 takes 0.4–1.6x A's time on the grids and the shuffled sphere
  while flipping 5–7x as many edges, because a lane may flip neighbouring
  edges one after another. On the input-order sphere it is 3–22x slower
  than A (see
  [B's lanes](#bs-lanes)).
- B2 is slower than A at 64 and 256 meshes on every input.

### One batch requesting every edge, 64 meshes: what happened

| input | kernel | batches | dispatches | A rounds | flips | flips per GPU ms | out of room | violations left |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| skewed grid 65x65 | baseline | 1 | 156 | – | 49680 | 908 | 0 | 212464 |
|  | A 128 | 1 | 1 | 6 | 50432 | 11465 | 0 | 211712 |
|  | A 256 | 1 | 1 | 6 | 50432 | 21219 | 0 | 211712 |
|  | B 128, 1 sweep | 1 | 1 | – | 345920 | 81025 | 0 | 196657 |
|  | B2 128, 1 sweep | 1 | 1 | 5 | 374976 | 90183 | 0 | 190220 |
|  | B 256, 1 sweep | 1 | 1 | – | 266816 | 91292 | 0 | 202817 |
|  | B2 256, 1 sweep | 1 | 1 | 6 | 304192 | 66725 | 0 | 189508 |
| twisted sphere 45x90 | baseline | 1 | 156 | – | 45686 | 820 | 0 | 203151 |
|  | A 128 | 1 | 1 | 6 | 48704 | 19421 | 0 | 200594 |
|  | A 256 | 1 | 1 | 6 | 48704 | 17400 | 0 | 200594 |
|  | B 128, 1 sweep | 1 | 1 | – | 336768 | 13318 | 0 | 187841 |
|  | B2 128, 1 sweep | 1 | 1 | 7 | 366464 | 13466 | 0 | 178314 |
|  | B 256, 1 sweep | 1 | 1 | – | 248832 | 17012 | 0 | 187641 |
|  | B2 256, 1 sweep | 1 | 1 | 6 | 285184 | 17840 | 0 | 174435 |
| skewed grid 65x65 shuffled | baseline | 1 | 156 | – | 48612 | 736 | 8 | 213532 |
|  | A 128 | 1 | 1 | 6 | 50048 | 14715 | 0 | 212096 |
|  | A 256 | 1 | 1 | 6 | 50048 | 16685 | 0 | 212096 |
|  | B 128, 1 sweep | 1 | 1 | – | 364352 | 105434 | 0 | 193267 |
|  | B2 128, 1 sweep | 1 | 1 | 5 | 393344 | 80018 | 0 | 183852 |
|  | B 256, 1 sweep | 1 | 1 | – | 280000 | 82109 | 0 | 196897 |
|  | B2 256, 1 sweep | 1 | 1 | 6 | 316800 | 58552 | 0 | 181653 |
| twisted sphere 45x90 shuffled | baseline | 1 | 156 | – | 44141 | 631 | 0 | 205227 |
|  | A 128 | 1 | 1 | 6 | 47360 | 14042 | 0 | 201943 |
|  | A 256 | 1 | 1 | 6 | 47360 | 14759 | 0 | 201943 |
|  | B 128, 1 sweep | 1 | 1 | – | 331136 | 88838 | 0 | 193808 |
|  | B2 128, 1 sweep | 1 | 1 | 6 | 361024 | 71140 | 0 | 185419 |
|  | B 256, 1 sweep | 1 | 1 | – | 246528 | 72977 | 0 | 194509 |
|  | B2 256, 1 sweep | 1 | 1 | 6 | 283520 | 56902 | 0 | 180912 |

An all-edges batch is not a like-for-like count: A and the baseline flip a
set of edges that share no vertex (about 6% of the edges), while B's lanes
flip most of their edges in sequence. "Violations left" has no meaning for
this workload beyond showing the meshes were recounted.

### Delaunay settle: total GPU ms, median (min–max)

| input | kernel | 1 mesh | 8 meshes | 64 meshes | 256 meshes |
|---|---|---:|---:|---:|---:|
| skewed grid 65x65 | baseline | 80.10 (79.91–81.33) | 118.12 (117.01–122.90) | 399.20 (394.18–402.04) | 1378.24 (1371.98–1379.15) |
|  | A 128 | 4.05 (4.02–4.13) | 4.37 (4.36–4.48) | 4.74 (4.73–5.11) | 16.73 (13.73–23.70) |
|  | A 256 | 2.22 (2.21–2.23) | 2.63 (2.63–3.85) | 3.07 (3.06–4.58) | 18.12 (12.51–19.34) |
|  | B 128, 1 sweep | 0.98 (0.98–0.99) | 3.09 (2.64–4.40) | 2.86 (2.33–3.88) | 9.64 (6.30–11.32) |
|  | B 128, 64 sweeps | 1.20 (1.19–1.21) | 2.45 (1.63–2.56) | 3.28 (2.76–4.53) | 12.05 (9.98–15.69) |
|  | B2 128, 1 sweep | 3.90 (3.89–3.92) | 5.05 (5.04–5.08) | 6.65 (6.59–14.64) | 30.23 (24.28–32.92) |
|  | B2 128, 64 sweeps | 4.14 (4.14–4.15) | 5.47 (5.44–5.64) | 7.11 (7.03–8.60) | 32.45 (28.34–36.09) |
|  | B 256, 1 sweep | 0.48 (0.48–0.48) | 0.83 (0.81–2.42) | 2.71 (1.58–3.66) | 8.66 (6.77–9.65) |
|  | B 256, 64 sweeps | 0.60 (0.59–0.60) | 1.28 (1.00–1.61) | 3.79 (2.17–4.85) | 9.38 (8.31–10.54) |
|  | B2 256, 1 sweep | 2.50 (2.49–2.97) | 3.92 (3.88–4.38) | 5.70 (5.68–7.71) | 28.31 (26.61–31.20) |
|  | B2 256, 64 sweeps | 2.62 (2.62–2.63) | 7.63 (6.17–9.89) | 6.23 (6.21–15.07) | 30.32 (25.70–35.09) |
| twisted sphere 45x90 | baseline | 166.63 (166.26–166.84) | 367.73 (364.70–373.31) | 1447.40 (1441.11–1450.00) | 4717.39 (4706.72–4946.06) |
|  | A 128 | 6.67 (6.51–6.70) | 12.42 (12.42–12.48) | 13.39 (13.07–13.57) | 39.75 (39.48–45.48) |
|  | A 256 | 3.68 (3.63–3.69) | 7.58 (7.43–7.61) | 8.67 (8.63–9.03) | 38.25 (37.35–44.07) |
|  | B 128, 1 sweep | 4.05 (4.05–4.06) | 5.87 (5.86–7.90) | 7.70 (7.68–7.73) | 22.37 (20.24–24.42) |
|  | B 128, 64 sweeps | 4.07 (4.07–4.08) | 6.64 (6.62–6.64) | 7.59 (7.58–8.09) | 21.25 (18.29–22.47) |
|  | B2 128, 1 sweep | 18.32 (18.09–18.64) | 20.83 (20.82–21.74) | 23.08 (22.87–23.24) | 66.59 (63.07–71.30) |
|  | B2 128, 64 sweeps | 20.20 (20.17–21.25) | 25.16 (25.11–25.18) | 28.42 (28.33–28.69) | 82.43 (76.02–91.47) |
|  | B 256, 1 sweep | 2.69 (2.69–2.69) | 4.23 (4.23–6.12) | 5.76 (5.75–12.33) | 23.73 (23.41–28.12) |
|  | B 256, 64 sweeps | 2.68 (2.68–2.69) | 5.08 (4.66–6.95) | 5.45 (5.44–5.70) | 21.02 (18.10–22.17) |
|  | B2 256, 1 sweep | 13.37 (13.33–13.48) | 16.22 (16.17–16.37) | 18.64 (18.58–19.07) | 84.09 (75.47–86.16) |
|  | B2 256, 64 sweeps | 14.40 (14.25–14.44) | 21.61 (21.58–21.87) | 25.38 (25.34–25.67) | 99.67 (91.72–103.84) |
| skewed grid 65x65 shuffled | baseline | 99.63 (98.25–101.10) | 140.78 (139.88–142.19) | 522.02 (518.62–526.25) | 1766.31 (1752.57–1846.73) |
|  | A 128 | 4.13 (4.12–4.15) | 5.33 (5.21–6.87) | 7.18 (7.15–7.19) | 25.14 (24.52–26.72) |
|  | A 256 | 2.42 (2.40–2.45) | 3.96 (3.89–4.80) | 5.96 (5.94–6.53) | 24.07 (23.05–24.85) |
|  | B 128, 1 sweep | 1.01 (1.01–1.01) | 2.11 (2.00–2.31) | 2.93 (1.94–4.77) | 10.42 (9.92–13.34) |
|  | B 128, 64 sweeps | 1.23 (1.23–1.24) | 2.32 (1.81–2.74) | 4.29 (2.40–6.93) | 15.35 (10.98–15.97) |
|  | B2 128, 1 sweep | 4.34 (4.34–4.35) | 6.10 (6.08–6.15) | 8.12 (8.11–8.16) | 31.07 (28.35–36.69) |
|  | B2 128, 64 sweeps | 4.60 (4.59–4.60) | 6.49 (6.48–6.88) | 8.74 (8.73–14.49) | 37.76 (31.18–41.43) |
|  | B 256, 1 sweep | 0.57 (0.56–0.57) | 2.84 (0.94–2.85) | 2.26 (1.75–3.51) | 8.27 (8.11–9.55) |
|  | B 256, 64 sweeps | 0.69 (0.69–0.70) | 1.16 (1.16–3.52) | 2.71 (2.33–4.27) | 11.74 (9.00–12.73) |
|  | B2 256, 1 sweep | 2.67 (2.65–2.67) | 4.26 (4.25–7.86) | 6.26 (6.23–13.67) | 33.38 (29.51–35.51) |
|  | B2 256, 64 sweeps | 2.81 (2.79–2.82) | 4.50 (4.50–5.48) | 9.05 (6.68–13.71) | 34.02 (29.18–35.47) |
| twisted sphere 45x90 shuffled | baseline | 221.75 (221.67–222.91) | 458.37 (452.10–460.70) | 2017.51 (1993.00–2097.33) | 6469.77 (6423.92–6654.21) |
|  | A 128 | 7.29 (7.18–7.58) | 16.57 (16.51–16.68) | 26.04 (25.97–26.29) | 98.42 (97.62–98.85) |
|  | A 256 | 4.27 (4.25–4.29) | 14.63 (14.56–14.73) | 23.60 (23.54–23.83) | 89.67 (89.33–91.67) |
|  | B 128, 1 sweep | 1.54 (1.54–1.55) | 3.15 (2.53–3.65) | 3.34 (3.33–4.53) | 14.59 (12.90–17.47) |
|  | B 128, 64 sweeps | 1.67 (1.66–1.67) | 2.51 (2.50–3.25) | 4.18 (3.15–7.76) | 15.86 (12.70–17.41) |
|  | B2 128, 1 sweep | 7.87 (7.81–7.91) | 26.90 (26.79–27.47) | 39.43 (39.28–39.90) | 148.02 (140.83–151.76) |
|  | B2 128, 64 sweeps | 8.93 (8.84–8.96) | 28.48 (28.42–28.56) | 41.54 (41.21–41.88) | 151.15 (149.23–154.47) |
|  | B 256, 1 sweep | 0.78 (0.77–0.78) | 1.55 (1.54–4.70) | 3.43 (2.31–6.92) | 14.54 (10.52–15.29) |
|  | B 256, 64 sweeps | 0.83 (0.83–0.84) | 2.72 (1.36–4.17) | 4.24 (2.65–5.10) | 12.31 (11.43–13.58) |
|  | B2 256, 1 sweep | 4.86 (4.85–4.90) | 19.68 (19.62–19.74) | 30.73 (30.64–31.33) | 127.53 (119.85–129.98) |
|  | B2 256, 64 sweeps | 5.32 (5.31–5.36) | 20.46 (20.44–20.64) | 31.77 (31.65–32.53) | 130.00 (124.88–132.83) |

### Delaunay settle: median GPU time relative to A 256, range over the four inputs

| kernel | 1 mesh | 8 meshes | 64 meshes | 256 meshes |
|---|---:|---:|---:|---:|
| baseline | 36.08–51.93x | 31.33–48.51x | 85.49–166.94x | 72.15–123.33x |
| A 128 | 1.71–1.82x | 1.13–1.66x | 1.10–1.54x | 0.92–1.10x |
| A 256 | 1.00–1.00x | 1.00–1.00x | 1.00–1.00x | 1.00–1.00x |
| B 128, 1 sweep | 0.36–1.10x | 0.22–1.17x | 0.14–0.93x | 0.16–0.58x |
| B 128, 64 sweeps | 0.39–1.11x | 0.17–0.93x | 0.18–1.07x | 0.18–0.67x |
| B2 128, 1 sweep | 1.76–4.98x | 1.54–2.75x | 1.36–2.66x | 1.29–1.74x |
| B2 128, 64 sweeps | 1.86–5.49x | 1.64–3.32x | 1.47–3.28x | 1.57–2.16x |
| B 256, 1 sweep | 0.18–0.73x | 0.11–0.72x | 0.15–0.88x | 0.16–0.62x |
| B 256, 64 sweeps | 0.19–0.73x | 0.19–0.67x | 0.18–1.23x | 0.14–0.55x |
| B2 256, 1 sweep | 1.10–3.63x | 1.08–2.14x | 1.05–2.15x | 1.39–2.20x |
| B2 256, 64 sweeps | 1.16–3.91x | 1.14–2.90x | 1.35–2.93x | 1.41–2.61x |

- **B stage 1 rows are not complete settles.** They stop with 39–56% of the
  violations left, and are the upper bound on B's speed for the part of
  the work it can do alone.
- B2 needs fewer batches than A (6–7 against 9 on the grid, 13–14 against
  16–17 on one sphere), because lanes settle their own groups serially. It
  is still slower: every batch pays the serial walk over all listed edges
  and A's full scan besides, and A's cost per batch falls as the mesh
  settles while B2's serial walk does not.
- Repeating the walk inside a dispatch (64 sweeps) did not pay: it saved a
  dispatch or two for B stage 1 and cost B2 5–35% in most rows.
- The sphere needs 50-odd batches in a batch of 64 or 256 because the
  settle runs until the slowest mesh finishes. With A, finished meshes cost
  almost nothing: their workgroups find no candidates and stop.

### Delaunay settle, 1 mesh: what happened

| input | kernel | batches | dispatches | A rounds | flips | flips per GPU ms | out of room | violations left |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| skewed grid 65x65 | baseline | 11 | 1705 | – | 4096 | 51 | 0 | 0 |
|  | A 128 | 9 | 9 | 28 | 4096 | 1011 | 0 | 0 |
|  | A 256 | 9 | 9 | 28 | 4096 | 1844 | 0 | 0 |
|  | B 128, 1 sweep | 2 | 2 | – | 2510 | 2566 | 0 | 1586 |
|  | B 128, 64 sweeps | 2 | 2 | – | 2510 | 2093 | 0 | 1586 |
|  | B2 128, 1 sweep | 6 | 6 | 14 | 4096 | 1050 | 0 | 0 |
|  | B2 128, 64 sweeps | 6 | 6 | 14 | 4096 | 989 | 0 | 0 |
|  | B 256, 1 sweep | 2 | 2 | – | 1957 | 4048 | 0 | 2139 |
|  | B 256, 64 sweeps | 2 | 2 | – | 1957 | 3285 | 0 | 2139 |
|  | B2 256, 1 sweep | 7 | 7 | 16 | 4096 | 1637 | 0 | 0 |
|  | B2 256, 64 sweeps | 7 | 7 | 16 | 4096 | 1563 | 0 | 0 |
| twisted sphere 45x90 | baseline | 20 | 3100 | – | 6120 | 37 | 0 | 0 |
|  | A 128 | 16 | 16 | 56 | 6120 | 918 | 0 | 0 |
|  | A 256 | 16 | 16 | 56 | 6120 | 1665 | 0 | 0 |
|  | B 128, 1 sweep | 3 | 3 | – | 3149 | 777 | 0 | 1630 |
|  | B 128, 64 sweeps | 2 | 2 | – | 3149 | 774 | 0 | 1630 |
|  | B2 128, 1 sweep | 13 | 13 | 34 | 6120 | 334 | 0 | 0 |
|  | B2 128, 64 sweeps | 13 | 13 | 34 | 6120 | 303 | 0 | 0 |
|  | B 256, 1 sweep | 3 | 3 | – | 2244 | 834 | 0 | 2146 |
|  | B 256, 64 sweeps | 2 | 2 | – | 2244 | 837 | 0 | 2146 |
|  | B2 256, 1 sweep | 14 | 14 | 41 | 6120 | 458 | 0 | 0 |
|  | B2 256, 64 sweeps | 14 | 14 | 41 | 6120 | 425 | 0 | 0 |
| skewed grid 65x65 shuffled | baseline | 11 | 1705 | – | 4096 | 41 | 6 | 0 |
|  | A 128 | 9 | 9 | 27 | 4096 | 991 | 0 | 0 |
|  | A 256 | 9 | 9 | 27 | 4096 | 1695 | 0 | 0 |
|  | B 128, 1 sweep | 2 | 2 | – | 2526 | 2492 | 0 | 1570 |
|  | B 128, 64 sweeps | 2 | 2 | – | 2526 | 2052 | 0 | 1570 |
|  | B2 128, 1 sweep | 7 | 7 | 16 | 4096 | 943 | 0 | 0 |
|  | B2 128, 64 sweeps | 7 | 7 | 16 | 4096 | 891 | 0 | 0 |
|  | B 256, 1 sweep | 2 | 2 | – | 1964 | 3472 | 0 | 2132 |
|  | B 256, 64 sweeps | 2 | 2 | – | 1964 | 2832 | 0 | 2132 |
|  | B2 256, 1 sweep | 7 | 7 | 16 | 4096 | 1537 | 0 | 0 |
|  | B2 256, 64 sweeps | 7 | 7 | 16 | 4096 | 1460 | 0 | 0 |
| twisted sphere 45x90 shuffled | baseline | 22 | 3410 | – | 6120 | 28 | 30 | 0 |
|  | A 128 | 17 | 17 | 59 | 6120 | 840 | 0 | 0 |
|  | A 256 | 17 | 17 | 59 | 6120 | 1432 | 0 | 0 |
|  | B 128, 1 sweep | 3 | 3 | – | 3143 | 2037 | 0 | 1606 |
|  | B 128, 64 sweeps | 2 | 2 | – | 3143 | 1884 | 0 | 1606 |
|  | B2 128, 1 sweep | 13 | 13 | 36 | 6120 | 778 | 0 | 0 |
|  | B2 128, 64 sweeps | 13 | 13 | 36 | 6120 | 686 | 0 | 0 |
|  | B 256, 1 sweep | 3 | 3 | – | 2212 | 2852 | 0 | 2159 |
|  | B 256, 64 sweeps | 2 | 2 | – | 2212 | 2653 | 0 | 2159 |
|  | B2 256, 1 sweep | 13 | 13 | 41 | 6120 | 1259 | 0 | 0 |
|  | B2 256, 64 sweeps | 13 | 13 | 41 | 6120 | 1150 | 0 | 0 |

### Delaunay settle, 64 meshes: what happened

| input | kernel | batches | dispatches | A rounds | flips | flips per GPU ms | out of room | violations left |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| skewed grid 65x65 | baseline | 12 | 1860 | – | 262144 | 657 | 0 | 0 |
|  | A 128 | 9 | 9 | 28 | 262144 | 55304 | 0 | 0 |
|  | A 256 | 9 | 9 | 28 | 262144 | 85395 | 0 | 0 |
|  | B 128, 1 sweep | 2 | 2 | – | 160640 | 56070 | 0 | 101504 |
|  | B 128, 64 sweeps | 2 | 2 | – | 160640 | 48973 | 0 | 101504 |
|  | B2 128, 1 sweep | 6 | 6 | 14 | 262144 | 39445 | 0 | 0 |
|  | B2 128, 64 sweeps | 6 | 6 | 14 | 262144 | 36872 | 0 | 0 |
|  | B 256, 1 sweep | 2 | 2 | – | 125248 | 46302 | 0 | 136896 |
|  | B 256, 64 sweeps | 2 | 2 | – | 125248 | 33041 | 0 | 136896 |
|  | B2 256, 1 sweep | 7 | 7 | 16 | 262144 | 46022 | 0 | 0 |
|  | B2 256, 64 sweeps | 7 | 7 | 16 | 262144 | 42077 | 0 | 0 |
| twisted sphere 45x90 | baseline | 55 | 8525 | – | 389761 | 269 | 373 | 16 |
|  | A 128 | 52 | 52 | 128 | 389790 | 29113 | 0 | 0 |
|  | A 256 | 52 | 52 | 128 | 389790 | 44939 | 0 | 0 |
|  | B 128, 1 sweep | 5 | 5 | – | 205835 | 26724 | 0 | 102943 |
|  | B 128, 64 sweeps | 2 | 2 | – | 205835 | 27111 | 0 | 102943 |
|  | B2 128, 1 sweep | 13 | 13 | 34 | 391413 | 16959 | 0 | 0 |
|  | B2 128, 64 sweeps | 13 | 13 | 34 | 391413 | 13774 | 0 | 0 |
|  | B 256, 1 sweep | 5 | 5 | – | 149190 | 25914 | 0 | 134260 |
|  | B 256, 64 sweeps | 2 | 2 | – | 149190 | 27349 | 0 | 134260 |
|  | B2 256, 1 sweep | 14 | 14 | 42 | 391682 | 21008 | 0 | 0 |
|  | B2 256, 64 sweeps | 14 | 14 | 42 | 391678 | 15435 | 0 | 0 |
| skewed grid 65x65 shuffled | baseline | 13 | 2015 | – | 262133 | 502 | 503 | 11 |
|  | A 128 | 9 | 9 | 27 | 262144 | 36505 | 0 | 0 |
|  | A 256 | 9 | 9 | 27 | 262144 | 43966 | 0 | 0 |
|  | B 128, 1 sweep | 2 | 2 | – | 161664 | 55160 | 0 | 100480 |
|  | B 128, 64 sweeps | 2 | 2 | – | 161664 | 37658 | 0 | 100480 |
|  | B2 128, 1 sweep | 7 | 7 | 16 | 262144 | 32266 | 0 | 0 |
|  | B2 128, 64 sweeps | 7 | 7 | 16 | 262144 | 30008 | 0 | 0 |
|  | B 256, 1 sweep | 2 | 2 | – | 125696 | 55619 | 0 | 136448 |
|  | B 256, 64 sweeps | 2 | 2 | – | 125696 | 46298 | 0 | 136448 |
|  | B2 256, 1 sweep | 7 | 7 | 16 | 262144 | 41890 | 0 | 0 |
|  | B2 256, 64 sweeps | 7 | 7 | 16 | 262144 | 28982 | 0 | 0 |
| twisted sphere 45x90 shuffled | baseline | 56 | 8680 | – | 390197 | 193 | 4165 | 183 |
|  | A 128 | 52 | 52 | 129 | 390403 | 14995 | 0 | 0 |
|  | A 256 | 52 | 52 | 129 | 390403 | 16544 | 0 | 0 |
|  | B 128, 1 sweep | 4 | 4 | – | 198745 | 59455 | 0 | 103674 |
|  | B 128, 64 sweeps | 2 | 2 | – | 198745 | 47603 | 0 | 103674 |
|  | B2 128, 1 sweep | 42 | 42 | 93 | 390778 | 9910 | 0 | 0 |
|  | B2 128, 64 sweeps | 42 | 42 | 93 | 390777 | 9407 | 0 | 0 |
|  | B 256, 1 sweep | 4 | 4 | – | 140438 | 40893 | 0 | 138891 |
|  | B 256, 64 sweeps | 2 | 2 | – | 140438 | 33154 | 0 | 138891 |
|  | B2 256, 1 sweep | 43 | 43 | 99 | 391454 | 12740 | 0 | 0 |
|  | B2 256, 64 sweeps | 43 | 43 | 99 | 391453 | 12323 | 0 | 0 |

### Delaunay settle, 256 meshes: what happened

| input | kernel | batches | dispatches | A rounds | flips | flips per GPU ms | out of room | violations left |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| skewed grid 65x65 | baseline | 12 | 1860 | – | 1048576 | 761 | 0 | 0 |
|  | A 128 | 9 | 9 | 28 | 1048576 | 62690 | 0 | 0 |
|  | A 256 | 9 | 9 | 28 | 1048576 | 57882 | 0 | 0 |
|  | B 128, 1 sweep | 2 | 2 | – | 642560 | 66666 | 0 | 406016 |
|  | B 128, 64 sweeps | 2 | 2 | – | 642560 | 53335 | 0 | 406016 |
|  | B2 128, 1 sweep | 6 | 6 | 14 | 1048576 | 34684 | 0 | 0 |
|  | B2 128, 64 sweeps | 6 | 6 | 14 | 1048576 | 32309 | 0 | 0 |
|  | B 256, 1 sweep | 2 | 2 | – | 500992 | 57834 | 0 | 547584 |
|  | B 256, 64 sweeps | 2 | 2 | – | 500992 | 53394 | 0 | 547584 |
|  | B2 256, 1 sweep | 7 | 7 | 16 | 1048576 | 37036 | 0 | 0 |
|  | B2 256, 64 sweeps | 7 | 7 | 16 | 1048576 | 34585 | 0 | 0 |
| twisted sphere 45x90 | baseline | 55 | 8525 | – | 1559053 | 330 | 2164 | 80 |
|  | A 128 | 52 | 52 | 128 | 1559151 | 39224 | 0 | 0 |
|  | A 256 | 52 | 52 | 128 | 1559151 | 40757 | 0 | 0 |
|  | B 128, 1 sweep | 5 | 5 | – | 823566 | 36817 | 0 | 411698 |
|  | B 128, 64 sweeps | 2 | 2 | – | 823566 | 38763 | 0 | 411698 |
|  | B2 128, 1 sweep | 13 | 13 | 34 | 1565707 | 23513 | 0 | 0 |
|  | B2 128, 64 sweeps | 13 | 13 | 34 | 1565707 | 18994 | 0 | 0 |
|  | B 256, 1 sweep | 5 | 5 | – | 597010 | 25155 | 0 | 536766 |
|  | B 256, 64 sweeps | 2 | 2 | – | 597010 | 28400 | 0 | 536766 |
|  | B2 256, 1 sweep | 14 | 14 | 42 | 1566703 | 18632 | 0 | 0 |
|  | B2 256, 64 sweeps | 14 | 14 | 42 | 1566687 | 15718 | 0 | 0 |
| skewed grid 65x65 shuffled | baseline | 13 | 2015 | – | 1048522 | 594 | 2000 | 54 |
|  | A 128 | 9 | 9 | 27 | 1048576 | 41707 | 0 | 0 |
|  | A 256 | 9 | 9 | 27 | 1048576 | 43555 | 0 | 0 |
|  | B 128, 1 sweep | 2 | 2 | – | 646656 | 62060 | 0 | 401920 |
|  | B 128, 64 sweeps | 2 | 2 | – | 646656 | 42119 | 0 | 401920 |
|  | B2 128, 1 sweep | 7 | 7 | 16 | 1048576 | 33747 | 0 | 0 |
|  | B2 128, 64 sweeps | 7 | 7 | 16 | 1048576 | 27768 | 0 | 0 |
|  | B 256, 1 sweep | 2 | 2 | – | 502784 | 60807 | 0 | 545792 |
|  | B 256, 64 sweeps | 2 | 2 | – | 502784 | 42823 | 0 | 545792 |
|  | B2 256, 1 sweep | 7 | 7 | 16 | 1048576 | 31411 | 0 | 0 |
|  | B2 256, 64 sweeps | 7 | 7 | 16 | 1048576 | 30824 | 0 | 0 |
| twisted sphere 45x90 shuffled | baseline | 57 | 8835 | – | 1560562 | 241 | 15450 | 677 |
|  | A 128 | 53 | 53 | 131 | 1561412 | 15865 | 0 | 0 |
|  | A 256 | 53 | 53 | 131 | 1561412 | 17414 | 0 | 0 |
|  | B 128, 1 sweep | 4 | 4 | – | 794757 | 54481 | 0 | 414773 |
|  | B 128, 64 sweeps | 2 | 2 | – | 794757 | 50112 | 0 | 414773 |
|  | B2 128, 1 sweep | 43 | 43 | 94 | 1563099 | 10560 | 0 | 0 |
|  | B2 128, 64 sweeps | 43 | 43 | 94 | 1563097 | 10342 | 0 | 0 |
|  | B 256, 1 sweep | 4 | 4 | – | 561662 | 38627 | 0 | 555615 |
|  | B 256, 64 sweeps | 2 | 2 | – | 561662 | 45617 | 0 | 555615 |
|  | B2 256, 1 sweep | 44 | 44 | 102 | 1565673 | 12277 | 0 | 0 |
|  | B2 256, 64 sweeps | 44 | 44 | 102 | 1565653 | 12044 | 0 | 0 |

### Flip counts and remaining violations across kernels

- On the grid every complete kernel makes exactly 4,096 flips per mesh.
- On the sphere the totals differ by under 0.5% (for 64 meshes: baseline
  389,761, A 389,790, B2 391,413–391,682). Flip order differs, and on a
  curved surface the order changes which later flips are needed.
- A and B2 end every settle with zero violations on every mesh. No
  violation was left blocked by an existing c–d edge after any settle.
- The baseline ends with violations in the rows that report "out of room":
  see [Bugs and findings in existing code](#bugs-and-findings-in-existing-code).

### B's lanes

| input | groups | notes |
|---|---|---|
| skewed grid 65x65 | 128 | 7434 of 12160 interior edges in one group (3665 under ribbon rules); lanes walk 26–146 edges, 0 idle |
| skewed grid 65x65 | 256 | 5789 of 12160 interior edges in one group (1189 under ribbon rules); lanes walk 7–68 edges, 0 idle |
| twisted sphere 45x90 | 128 | 6913 of 11880 interior edges in one group (2796 under ribbon rules); lanes walk 20–768 edges, 0 idle |
| twisted sphere 45x90 | 256 | 5351 of 11880 interior edges in one group (1090 under ribbon rules); lanes walk 12–552 edges, 0 idle |
| skewed grid 65x65 shuffled | 128 | 7511 of 12160 interior edges in one group (3433 under ribbon rules); lanes walk 9–138 edges, 0 idle |
| skewed grid 65x65 shuffled | 256 | 5775 of 12160 interior edges in one group (1295 under ribbon rules); lanes walk 4–75 edges, 0 idle |
| twisted sphere 45x90 shuffled | 128 | 6805 of 11880 interior edges in one group (2734 under ribbon rules); lanes walk 26–128 edges, 0 idle |
| twisted sphere 45x90 shuffled | 256 | 5161 of 11880 interior edges in one group (912 under ribbon rules); lanes walk 12–85 edges, 0 idle |

- "In one group" is what stage 1 can flip. "Under ribbon rules" counts the
  edges whose four corners are each surrounded only by faces of one patch,
  which is what a patch can flip alone with real ribbons. Ribbons cut the
  share by half at 128 patches and by about five at 256.
- No lane was idle at 8K faces. At 512 faces with 256 lanes, 241–256 lanes
  were idle and at most 9 edges were eligible.
- The partition is not balanced. Lanes walk 4–146 edges on the grids. On
  the input-order sphere the first seed is a pole, and a pole's whole first
  rings are one hop away, so its group walks 768 edges (552 at 256 lanes),
  about ten times the mean. The workgroup takes as long as that lane.
- The pole lane is slow for a second reason: checking for an existing c–d
  edge walks the faces around c, and around a pole that is 90 faces.

### Storage and workgroup memory

| Kernel | Resident topology, B/face | Scratch per batch, B/face | Declared workgroup memory |
|---|---:|---:|---|
| Baseline | 359–411 | about 250 | 4,104 B in the interior pass (`edge_faces`, 1,024 words, plus two words); the cross-patch kernels declare one word each |
| A | 36 | 32 | 20 B (five atomic counters) |
| B stage 1 | 49 | 0 | 12 B (three atomic counters) |
| B with stage 2 | 49 | 32 | 24 B (six atomic counters) |

- A's 36 B/face is EV, FE and EF at 3 words per face each. Its scratch is
  the claim word per vertex (2 B/face) and a candidate list with room for
  every edge (30 B/face).
- B adds a label per vertex (2 B/face) and the lane table: two words per
  lane, a home-lane word per edge and a word per walked edge (about 11
  B/face).
- The baseline's resident figure is the arena, masks and maps at the
  default capacity (2x slots and IDs). Its scratch is worked out from the
  buffer sizes its code allocates (`BaselineBatch::scratch_bytes`), not
  measured.
- Positions (8 B/face) are left out of every row.
- **Ribbons were not built.** Going by the baseline's own arena at patch
  size 128 (107 B/face at capacity 1 in the staging plan), real patches
  with ribbons would cost B roughly 70 B/face more than the flat layout.
  That is an estimate, not a measurement.

### Capacity failures

- A and B have none by construction: a flip reuses its own edge and face
  rows and needs no free slot.
- The baseline reports `OutOfCapacity` in the shuffled and sphere rows:
  for 256 meshes, 2,000–15,450 requests over a settle.

## Shortcuts taken

- **One mesh size, two shapes, one GPU, one backend.**
- **One run of the matrix.** Each row has 5 timed runs, but the whole
  matrix was not repeated on another day or after a reboot.
- **B is not "patches with ribbons".** It is vertex groups over the flat
  layout, which is cheaper and faster than ribbons would be.
- **B's partition is a simple CPU one**, not `src/mesh/build.rs`, and is
  unbalanced on high-valence meshes. A balanced partitioner would shrink
  the pole lane but not remove the fan walk.
- **B's meshes are renumbered by group; A's are not.** A ran on input order
  and on shuffled IDs as given.
- **B2 duplicates A's phases** instead of sharing code, and binds ten
  storage buffers, two more than WebGPU's default limit.
- **The c–d check walks only around c.** Walking around c and d in step
  would cap the cost at the smaller fan. This penalises B most.
- **The candidate list stores four corners per candidate** (30 B/face of
  scratch). Storing only the edge and re-reading its quad would cut scratch
  to about 8 B/face for more reads per round. Not measured.
- **Limits baked into A's bid word:** fewer than 65,536 edges per mesh and
  at most 61 rounds. No all-edges batch needed more than 7 rounds.
- **Whether A picks the same flips at every lane count was not checked
  directly.** Selection depends only on the bids, and flip counts were
  equal at 128 and 256 lanes in every row.
- **Uniformity was by construction when measured; Tint passed it later.**
  WGSL requires barriers to sit in uniform control flow. The kernels read
  their loop bounds from read-only storage, uniforms or
  `workgroupUniformLoad`. Refactor step 0.3 (8 December 2026) compiled every
  variant the tests and benchmark use (A at 128 and 256 lanes with and
  without `FAULT`, B and B2 at 128 and 256 lanes, and the pointer check)
  through Nibe's `tools/tint-check` (Chrome 158, SwiftShader) and a local
  `tint` build: no errors. As a control, the same tool rejected a copy of A
  whose candidate count was read with `atomicLoad` instead of
  `workgroupUniformLoad`. Reproduce with
  `MOPMESH_WGSL_EXPORT=target/wgsl-tint cargo test --release --lib
  spike_export_wgsl -- --ignored`, then
  `python3 /opt/nibe/tools/tint-check/check.py target/wgsl-tint`.
- **The baseline's rounds are fixed by its code, not counted:** 8
  cross-patch rounds per batch, and up to 64 selection rounds inside each
  patch's interior pass. The tables' "A rounds" column covers A and B2 only.
- **The baseline's scratch bytes are computed, not measured.**
- **Spike code has clippy warnings** (unused fields, argument counts).
- I edited three files with small Python scripts early on (`Cargo.toml`,
  module registration, one shader prefix) instead of the Edit tool, against
  the owner's standing instruction. Later edits used the Edit tool.

## What did not work

- **"Stage 2 takes the edges that span groups."** It left real violations;
  see [Variant B, stage 2](#variant-b-stage-2).
- **`requires` before imports** is a `wesl` parse error, and `target` is a
  reserved word in WGSL.
- **`cargo test --all-targets -- --include-ignored` in a debug build** did
  not finish in 25 minutes. One existing test,
  `cavity_migrate::tests::acting_patches_without_room_change_nothing`, is
  CPU-bound and takes 127 s even in release. The GPU-gated suite was
  therefore verified in release.
- **A first benchmark trial ran on battery** and was discarded.

## Bugs and findings in existing code

1. **The baseline cannot finish a Delaunay settle at its defaults on these
   inputs.** With the default patch size (512) and `EditCapacity`, batches
   of 64 and 256 meshes end with a batch that flips nothing while requests
   still report `OutOfCapacity`, leaving 11–677 violations (16 and 80 on
   the sphere, 11 and 54 on the shuffled grid, 183 and 677 on the shuffled
   sphere). Batches of 1 and 8 meshes also reported `OutOfCapacity`
   requests (6–148 over a settle) but did settle. **Likely cause, not
   proven:** the default split gives very uneven patches. One 8,192-face
   grid becomes 37 patches owning between 1 and 512 faces, and
   `EditCapacity`'s documentation says small patches fill up sooner (it
   names patch size 64 or less). So this is probably the partitioner
   leaving tiny patches rather than a fault in the capacity logic. Which
   patches ran out of room was not traced.
2. **The debug GPU suite is impractically slow** (see above). The README's
   suggested command, `cargo test --all-targets -- --include-ignored
   --nocapture`, runs it in debug.
3. **`tests/bench_delaunay.rs` cannot time its own interior pass on the
   GPU:** the example opens its compute pass itself, so
   `pipeline::instrument` never sees it. That benchmark reports wall time
   only.

Codex's review of the spike files found two robustness gaps in the spike's
own test code (an index before a range check, and unchecked label lengths);
both are fixed.

## Possible follow-ups

- **Settle inside one dispatch.** A's batch could loop "offer, select,
  flip" a bounded number of times before returning. A settle would then be
  one or a few dispatches instead of 9–53, with no readback between. Not
  built or measured.
- **A lazy candidate scan.** After the first batch only edges near a flip
  can become violations; a per-edge dirty bit would let later batches skip
  most of the scan.
- **Storage-pointer helpers for the main library.** `spike_flat.wesl`
  shows the binding-free style working end to end on the fork; the
  existing value-based accessor layer exists only because Naga used to
  reject it.
- **Measure A on another backend** before the refactor depends on its
  numbers.

## Phase 1 benchmark gate (P1.7)

Measured on 9 December 2026, on the same Apple M1 Max through Metal as the
spike. **Only Metal on this one GPU was measured; nothing below is known to
hold on another backend or GPU.** This section compares the library's flip
kernel (`runtime_shaders/flat_flip.wesl` over `shaders/flat/`, built in
phase 1 of the refactor) with the spike's variant A. It then compares five
variants of the library kernel, each changing one factor, against the
library kernel itself: the plan's four comparisons, plus a double clear
that measures what the clear pass and its barrier cost. It records the numbers and what they say. The tolerance and the API
questions are left to the owner (see
[what the owner has to decide](#what-the-owner-has-to-decide)).

### Bottom line of the gate

- **All edges, one batch:** the library kernel takes 0.70–1.65x A's time
  (median ratios over the inputs and batch sizes). Most of these pairs'
  run ranges overlap, so the run cannot tell them apart.
- **Delaunay settle run the way A is run** (one dispatch per batch, a
  readback between): the library kernel takes 1.07–1.52x A's time at 256
  lanes and 1.08–1.36x at 128 lanes, plus one noisy 1-mesh row at 2.94x.
  This is the clearest cost the gate found: roughly 10–35% more GPU time per
  batch. Both need about the same number of batches, within two.
- **The same settle in one dispatch** (the library's in-kernel loop): the
  library kernel takes 0.82–1.30x A's per-dispatch time. At 256 meshes it is
  0.82–1.08x, as fast or faster.
- **One clear of every claim plus its barrier, per round, costs about 2–3%
  of a settle.** A variant that runs them twice each round took 1.02–1.03x
  the library kernel's time in the 1-mesh settles whose runs were tight.
  With many meshes the difference is lost in noise. That is a small part of
  the 10–35% gap to A, so most of the gap comes from the library's other
  differences from A, which the gate does not separate.
- **Clearing only pending candidates' corners is not a win.** It was never
  clearly faster, and was up to 22% slower in the settle and up to 47%
  slower in an all-edges batch.
- **Packed and separate buffers cannot be told apart.**
- **One-word candidates** take about the same time (0.94–1.18x in a settle,
  mostly 2–8% slower). They cut storage scratch from 38.5 to 14.3 bytes per
  face.
- **Workgroup-memory claims** help a little and can hurt a lot:
  - For 1–8 meshes, mostly 1–10% faster in a settle, at every size, though
    some noisy cells go the other way.
  - At 7K vertices with 64–256 meshes, 1.07–2.0x slower.
  - At 1K vertices, mostly within noise.
  - Turning zero-fill on or off made no consistent difference.

### What was run

- **Library rows** (`L 128`, `L 256`): `flat_flip` on the spike's inputs and
  batch sizes, next to `A 128` and `A 256` in the same run.
  - *All edges:* one dispatch of one pass requesting every edge, seed 0.
  - *Settle, per dispatch* (`L 256`), run the way A is run:
    - one pass per dispatch;
    - the seed set to the batch's index;
    - the result blocks read back between dispatches (not timed);
    - until a batch flips nothing.
  - *Settle, in one dispatch* (`L 256, in-kernel`):
    - every pass in one dispatch;
    - seed 0 for every pass;
    - each workgroup stops when its own mesh settles.

    Its "batches" column is the most passes any mesh ran. Rounds per pass
    are not recorded for it.
  - All library rows allow at most 48 rounds per pass, A's limit. They
    assert that no request was left to retry, as A's rows assert that
    nothing was left undecided.
- **Variant rows**, each a copy of `flat_flip` changing one factor. They run
  on the same batch right after the library rows: all edges, or a settle in
  one dispatch. Each must leave the library kernel's meshes exactly, word
  for word, or the benchmark stops. Every row in the run passed that check.
  - `double clear` (`runtime_shaders/flat_bench_double_clear.wesl`, timed
    in a fourth run): each selection round clears every claim, with the
    barrier after it, twice.
  - `pending-corner clear` (`runtime_shaders/flat_bench_pending.wesl`):
    each selection round clears only the claim words at pending
    candidates' corners, instead of every vertex's.
  - `one-word candidates` (`flat_bench_one_word.wesl`): a candidate is its
    edge alone, and selection and apply re-read the quad from the mesh.
    Edit scratch shrinks from `16 + 6E` to `16 + 2E` words per mesh.
  - `workgroup claims` (`flat_bench_wg_claims.wesl`): claim words and taken
    bits live in a workgroup array sized for the batch's largest mesh,
    instead of the claim buffer. The storage barriers after the clear and
    after bidding become workgroup barriers. The storage barrier after the
    decide step is dropped, leaving the `workgroupUniformLoad` that follows
    it, so this variant runs one barrier fewer per round. Part of any gain
    may come from that. Timed with workgroup zero-fill off and on.
  - `separate buffers` (`flat_bench_split.wesl` over
    `runtime_shaders/flat_split/`): EV, FE and EF live in three storage
    buffers, and the packed buffer keeps only the header and descriptors.
    The quad, select and batch modules are byte-for-byte copies of the
    library's, kept so by a unit test; only the layout module differs.
- **Claim placement at three sizes.** The workgroup-claims comparison ran at
  three mesh sizes, each for 1, 8, 64 and 256 meshes:
  - the default inputs, about 4K vertices (4,225 on the grid, 3,962 on the
    sphere);
  - `MOPMESH_BENCH_FACES=2048`: 1,089 and 1,014 vertices;
  - `MOPMESH_BENCH_FACES=14336`: 7,396 and 7,082 vertices.

  The 4K inputs need 17,432 bytes of workgroup claims and the largest
  30,512. Both exceed WebGPU's default limit of 16 KB. They run only because
  this adapter allows 32 KB and the harness asks for the adapter's own
  limits.
- **The same pipeline setting everywhere.** A, the library kernel and its
  variants all skip wgpu's workgroup zero-fill, except the rows labelled
  `zero-fill`. The library's tests build `flat_flip` with zero-fill on; its
  workgroup state is 60 bytes.
- **Correctness.** Every row's last run is checked as the spike's rows were:
  - the relations agree;
  - the result is a valid surface with the input's vertices, faces and edge
    counts;
  - Delaunay violations are recounted on the CPU.

  Before the run, `variants_match_the_library_kernel` checked each variant
  against `flat_flip` from dirty scratch, at 128 and 256 lanes, with:
  - one pass requesting every edge;
  - a pass with only two rounds, so some requests are left to retry;
  - up to eight passes of the valence rule.
- **Timing and noise.** As in the spike: GPU timestamps around each compute
  pass, and a fresh upload per run. Each row has **9** timed runs after one
  warm-up; the spike used 5. Rows run one after another in a fixed order, so
  a slow GPU power state can favour or penalise whichever row runs then.
  - Ratios are of median GPU times.
  - The range is over the four inputs.
  - "(k/4 overlap)" means that for k of the four inputs the two rows' run
    ranges overlap, so the difference is not separable in this run.
- **Provenance.** The main, 1K and 7K runs were built at commit `f6e3a3b`.
  They took 9, 1 and 8 minutes. Before each, AC power and Low Power Mode
  off were checked; after them, AC power. The double-clear run was built at
  `749d9fe`, with both checked before and after. The commands and complete
  output are in
  [the raw file](spike_workgroup_mesh_raw.md#phase-1-benchmark-gate-p17--raw-output).

### Library kernel against variant A

#### One batch requesting every edge: GPU ms, median (min–max)

| input | kernel | 1 mesh | 8 meshes | 64 meshes | 256 meshes |
|---|---|---:|---:|---:|---:|
| skewed grid 65x65 | A 128 | 2.89 (2.51–3.23) | 2.31 (2.25–5.67) | 2.47 (2.42–7.39) | 12.10 (10.23–13.88) |
|  | A 256 | 1.98 (1.75–2.11) | 1.39 (1.30–2.15) | 2.81 (1.55–4.66) | 9.14 (5.31–14.48) |
|  | L 128 | 4.19 (3.25–5.10) | 2.89 (2.83–4.32) | 3.23 (3.19–4.47) | 10.93 (8.22–13.18) |
|  | L 256 | 1.38 (1.35–1.43) | 2.29 (1.63–2.57) | 2.48 (1.99–5.64) | 11.25 (9.16–16.45) |
| twisted sphere 45x90 | A 128 | 2.62 (1.98–3.27) | 2.32 (2.29–3.97) | 2.56 (2.49–5.18) | 11.96 (10.31–16.24) |
|  | A 256 | 1.10 (1.05–1.13) | 1.35 (1.32–4.14) | 2.85 (1.96–4.48) | 12.26 (10.75–15.20) |
|  | L 128 | 2.37 (2.34–2.42) | 2.73 (2.70–4.10) | 3.00 (2.99–6.78) | 9.46 (7.80–15.55) |
|  | L 256 | 1.30 (1.27–1.50) | 2.22 (1.57–2.50) | 2.39 (1.84–4.83) | 13.46 (10.41–17.65) |
| skewed grid 65x65 shuffled | A 128 | 2.36 (2.31–5.38) | 2.81 (2.80–2.87) | 3.36 (3.33–3.42) | 11.90 (9.91–15.95) |
|  | A 256 | 1.28 (1.25–1.34) | 1.74 (1.68–5.19) | 2.45 (2.35–5.29) | 12.09 (9.07–16.95) |
|  | L 128 | 2.80 (2.72–2.87) | 3.45 (3.35–4.54) | 3.94 (3.87–5.82) | 11.87 (10.40–18.41) |
|  | L 256 | 1.55 (1.48–1.59) | 2.10 (2.00–3.22) | 2.62 (2.57–4.31) | 12.63 (9.63–16.13) |
| twisted sphere 45x90 shuffled | A 128 | 2.27 (2.21–3.96) | 2.79 (2.74–3.60) | 3.30 (3.28–4.79) | 11.06 (10.17–13.54) |
|  | A 256 | 1.25 (1.20–1.28) | 1.74 (1.68–5.09) | 2.33 (2.29–6.41) | 11.54 (8.17–15.88) |
|  | L 128 | 2.67 (2.63–3.41) | 3.36 (3.28–4.71) | 4.69 (3.91–6.08) | 12.88 (11.50–15.04) |
|  | L 256 | 1.49 (1.47–1.56) | 2.04 (2.01–5.82) | 2.63 (2.58–4.43) | 11.96 (10.29–17.10) |

| ratio | 1 mesh | 8 meshes | 64 meshes | 256 meshes |
|---|---:|---:|---:|---:|
| L 128 / A 128 | 0.90–1.45x (3/4 overlap) | 1.18–1.25x (3/4 overlap) | 1.17–1.42x (3/4 overlap) | 0.79–1.16x (4/4 overlap) |
| L 256 / A 256 | 0.70–1.21x | 1.17–1.65x (4/4 overlap) | 0.84–1.13x (4/4 overlap) | 1.04–1.23x (4/4 overlap) |

- **A's own times moved since the spike's run.** `A 256` on the grid at 1
  mesh took 1.98 ms here and 1.08 ms on 8 December, with ranges that do not
  overlap. The library row beside it, at 1.38 ms, is faster. Treat these
  single-mesh all-edges rows as noise-limited too.
- **Both kernels do about the same work.** The library ran 5–6 rounds where
  A ran 6. It flipped within 5% as many edges: different selections, both
  valid.

#### Delaunay settle: total GPU ms, median (min–max)

| input | kernel | 1 mesh | 8 meshes | 64 meshes | 256 meshes |
|---|---|---:|---:|---:|---:|
| skewed grid 65x65 | A 128 | 4.11 (4.03–4.14) | 4.37 (4.36–4.89) | 4.86 (4.79–5.78) | 17.24 (15.13–20.40) |
|  | A 256 | 2.24 (2.21–2.46) | 2.65 (2.60–3.83) | 3.07 (3.05–8.66) | 18.82 (14.75–22.33) |
|  | L 128 | 12.07 (5.03–15.81) | 5.75 (5.66–6.06) | 6.22 (6.17–6.25) | 20.35 (18.16–26.93) |
|  | L 128, in-kernel | 4.69 (4.31–6.58) | 5.66 (5.56–8.22) | 6.13 (6.06–6.17) | 15.70 (15.52–16.48) |
|  | L 256 | 2.86 (2.84–3.03) | 3.96 (3.55–5.14) | 4.05 (4.02–4.05) | 21.38 (17.37–27.48) |
|  | L 256, in-kernel | 2.50 (2.48–2.53) | 3.32 (3.30–5.42) | 3.82 (3.80–3.86) | 15.63 (15.33–18.34) |
| twisted sphere 45x90 | A 128 | 6.95 (6.51–7.50) | 12.42 (12.10–16.29) | 16.84 (13.46–17.62) | 41.24 (39.92–42.08) |
|  | A 256 | 3.75 (3.67–3.77) | 7.55 (7.41–7.65) | 8.68 (8.60–8.92) | 39.59 (38.84–46.39) |
|  | L 128 | 8.62 (8.45–8.68) | 16.85 (16.65–17.88) | 18.28 (18.01–21.72) | 50.57 (48.43–59.28) |
|  | L 128, in-kernel | 6.96 (6.91–8.12) | 15.59 (15.25–15.69) | 17.71 (17.59–18.01) | 42.24 (42.09–43.82) |
|  | L 256 | 5.06 (4.88–5.48) | 10.28 (10.16–10.41) | 13.19 (11.83–14.56) | 53.21 (51.26–59.58) |
|  | L 256, in-kernel | 4.06 (4.03–4.79) | 9.55 (9.47–9.99) | 10.74 (10.65–11.35) | 42.85 (42.11–43.94) |
| skewed grid 65x65 shuffled | A 128 | 4.16 (4.11–4.50) | 5.33 (5.23–5.36) | 7.26 (7.21–8.20) | 26.13 (25.49–28.12) |
|  | A 256 | 2.41 (2.38–2.72) | 3.95 (3.89–4.50) | 5.95 (5.92–6.97) | 24.44 (22.42–29.52) |
|  | L 128 | 5.47 (5.28–5.99) | 6.87 (6.82–11.00) | 8.59 (8.46–9.33) | 28.50 (27.76–34.73) |
|  | L 128, in-kernel | 5.01 (4.85–5.23) | 6.67 (6.50–6.79) | 8.11 (8.04–8.93) | 25.33 (25.25–26.68) |
|  | L 256 | 3.11 (3.05–3.20) | 4.72 (4.58–6.37) | 7.15 (6.74–7.82) | 26.91 (25.59–29.70) |
|  | L 256, in-kernel | 2.83 (2.80–2.95) | 4.26 (4.19–4.54) | 6.03 (6.01–6.08) | 22.80 (22.59–24.54) |
| twisted sphere 45x90 shuffled | A 128 | 7.27 (7.17–7.32) | 16.77 (16.47–19.74) | 25.99 (25.95–26.48) | 103.56 (98.54–108.09) |
|  | A 256 | 4.28 (4.24–4.31) | 14.65 (14.59–15.01) | 23.53 (23.51–23.97) | 90.89 (89.58–91.88) |
|  | L 128 | 8.90 (8.79–8.94) | 19.48 (19.25–20.06) | 28.71 (28.57–28.73) | 111.49 (106.39–115.26) |
|  | L 128, in-kernel | 7.91 (7.89–8.63) | 18.28 (18.03–18.39) | 24.85 (24.70–25.08) | 85.03 (82.33–95.80) |
|  | L 256 | 5.23 (5.17–5.27) | 15.70 (15.55–15.87) | 25.70 (25.61–25.81) | 97.62 (96.57–108.94) |
|  | L 256, in-kernel | 4.68 (4.65–4.74) | 13.78 (13.47–14.19) | 21.27 (20.68–23.93) | 87.62 (77.89–107.81) |

| ratio | 1 mesh | 8 meshes | 64 meshes | 256 meshes |
|---|---:|---:|---:|---:|
| L 128 / A 128 | 1.22–2.94x | 1.16–1.36x (1/4 overlap) | 1.09–1.28x | 1.08–1.23x (3/4 overlap) |
| L 128, in-kernel / A 128 | 1.00–1.20x (1/4 overlap) | 1.09–1.30x (2/4 overlap) | 0.96–1.26x (2/4 overlap) | 0.82–1.02x (2/4 overlap) |
| L 256 / A 256 | 1.22–1.35x | 1.07–1.49x (1/4 overlap) | 1.09–1.52x (2/4 overlap) | 1.07–1.34x (2/4 overlap) |
| L 256, in-kernel / A 256 | 1.08–1.17x | 0.94–1.26x (2/4 overlap) | 0.90–1.24x (3/4 overlap) | 0.83–1.08x (4/4 overlap) |

- **About the same batches, fewer rounds.** All three schedules settled the
  grids in 9 batches or passes. On the spheres they took 16–17 at 1 mesh
  and 48–53 for 8 to 256 meshes (the batch waits for its slowest mesh).
  Within any one row the schedules differ by at most two. Summed over
  batches, the library needed slightly fewer selection rounds than A: 26
  against 28 on the grid.
- **Every library row left zero unblocked violations, as A did.**
- **The 2.94x** is `L 128` on the grid at 1 mesh, whose runs spread from
  5.03 to 15.81 ms; it is noise. Without it, the per-dispatch library settle
  costs 1.07–1.52x A.
- **Memory.** Resident topology is the same, 36.0–36.3 bytes per face.
  Storage scratch is 38.5 bytes per face against A's 32.4, for the status
  word per edge, the taken bits and the 16-word result block.
- **What the gap measures.** The per-dispatch gap is every difference from A
  at once: the extra barrier and clear pass per round, status words, a
  separate taken bitset, the bounded two-fan existing-edge check, the range
  checks added in review, and the packed layout. The variants below put
  the clear pass with its barrier at about 2–3% of a settle, and find no
  measurable cost from the packing. The rest of the gap is not separated.

### Variants against the library kernel

Median-ratio ranges against the library kernel at the same lane count, on
the default inputs (about 4K vertices).

#### One batch requesting every edge

| variant / library | 1 mesh | 8 meshes | 64 meshes | 256 meshes |
|---|---:|---:|---:|---:|
| 128, pending-corner clear | 0.78–1.13x (2/4 overlap) | 1.15–1.22x (4/4 overlap) | 1.13–1.30x (4/4 overlap) | 0.91–1.47x (3/4 overlap) |
| 128, one-word candidates | 0.59–1.01x (4/4 overlap) | 1.05–1.09x (4/4 overlap) | 0.93–1.08x (4/4 overlap) | 0.88–1.05x (4/4 overlap) |
| 128, separate buffers | 0.70–1.01x (4/4 overlap) | 0.99–1.02x (4/4 overlap) | 0.85–1.35x (4/4 overlap) | 1.03–1.30x (4/4 overlap) |
| 128, workgroup claims | 0.58–0.97x (1/4 overlap) | 0.92–0.97x (4/4 overlap) | 0.75–0.96x (3/4 overlap) | 1.07–1.45x (3/4 overlap) |
| 128, workgroup claims, zero-fill | 0.61–0.99x (2/4 overlap) | 0.93–1.00x (4/4 overlap) | 0.72–0.98x (3/4 overlap) | 1.09–1.38x (4/4 overlap) |
| 256, pending-corner clear | 1.12–1.39x (1/4 overlap) | 0.84–1.28x (4/4 overlap) | 1.35–1.40x (4/4 overlap) | 0.90–1.14x (4/4 overlap) |
| 256, one-word candidates | 1.03–1.41x (4/4 overlap) | 0.75–1.08x (4/4 overlap) | 0.83–1.46x (4/4 overlap) | 0.65–1.07x (4/4 overlap) |
| 256, separate buffers | 0.99–1.02x (4/4 overlap) | 0.74–1.12x (4/4 overlap) | 1.24–1.45x (4/4 overlap) | 0.81–1.27x (4/4 overlap) |
| 256, workgroup claims | 0.93–1.43x (2/4 overlap) | 0.69–0.91x (4/4 overlap) | 0.84–1.24x (4/4 overlap) | 0.81–1.01x (4/4 overlap) |
| 256, workgroup claims, zero-fill | 0.95–1.27x (2/4 overlap) | 0.71–0.95x (4/4 overlap) | 0.82–1.18x (4/4 overlap) | 0.75–0.91x (4/4 overlap) |

#### Delaunay settle in one dispatch

| variant / library | 1 mesh | 8 meshes | 64 meshes | 256 meshes |
|---|---:|---:|---:|---:|
| 128, pending-corner clear | 0.98–1.05x (4/4 overlap) | 1.03–1.07x (1/4 overlap) | 0.99–1.22x (2/4 overlap) | 1.01–1.12x (3/4 overlap) |
| 128, one-word candidates | 0.96–1.04x (4/4 overlap) | 1.02–1.04x (2/4 overlap) | 1.02–1.05x (2/4 overlap) | 1.01–1.08x (3/4 overlap) |
| 128, separate buffers | 0.94–1.02x (4/4 overlap) | 1.00–1.11x (4/4 overlap) | 0.98–1.02x (4/4 overlap) | 1.04–1.31x (3/4 overlap) |
| 128, workgroup claims | 0.90–0.97x (1/4 overlap) | 0.95–1.01x (3/4 overlap) | 0.93–0.98x (2/4 overlap) | 1.06–1.63x (1/4 overlap) |
| 128, workgroup claims, zero-fill | 0.93–0.97x (3/4 overlap) | 0.98–1.01x (4/4 overlap) | 0.96–1.06x (3/4 overlap) | 1.10–1.55x (1/4 overlap) |
| 256, pending-corner clear | 1.05–1.06x (1/4 overlap) | 1.03–1.17x (4/4 overlap) | 1.04–1.13x (2/4 overlap) | 0.97–1.11x (3/4 overlap) |
| 256, one-word candidates | 1.02–1.04x (3/4 overlap) | 1.02–1.14x (4/4 overlap) | 1.04–1.18x (2/4 overlap) | 0.94–1.11x (3/4 overlap) |
| 256, separate buffers | 1.00–1.01x (4/4 overlap) | 0.98–1.64x (4/4 overlap) | 1.02–1.07x (4/4 overlap) | 0.92–1.11x (4/4 overlap) |
| 256, workgroup claims | 0.93–0.96x | 0.95–1.45x (3/4 overlap) | 0.97–1.10x (3/4 overlap) | 0.85–0.99x (3/4 overlap) |
| 256, workgroup claims, zero-fill | 0.94–1.02x (2/4 overlap) | 0.95–1.05x (3/4 overlap) | 0.96–1.02x (4/4 overlap) | 0.84–1.09x (3/4 overlap) |

#### The clear and its barrier, run twice

A fourth run, at commit `749d9fe` (04:45–04:48, AC power and Low Power Mode
off before and after), timed only the library kernel and a `double clear`
variant on the default grid. That variant runs each round's clear of every
claim, and the barrier after it, twice. Its time over the library's is the
cost of one clear and one barrier per round. Its output matched the
library's in every row.

| variant / library | 1 mesh | 8 meshes | 64 meshes | 256 meshes |
|---|---:|---:|---:|---:|
| all edges, 128 | 0.99–1.01x (4/4 overlap) | 0.82–1.01x (4/4 overlap) | 0.67–1.01x (4/4 overlap) | 0.97–1.08x (4/4 overlap) |
| all edges, 256 | 1.00–1.27x (4/4 overlap) | 1.04–1.77x (4/4 overlap) | 0.75–1.18x (4/4 overlap) | 0.85–1.07x (4/4 overlap) |
| settle in one dispatch, 128 | 1.02–1.03x (2/4 overlap) | 1.02–1.04x (4/4 overlap) | 0.89–1.02x (3/4 overlap) | 1.00–1.03x (4/4 overlap) |
| settle in one dispatch, 256 | 1.02–1.55x | 1.01–1.47x (4/4 overlap) | 0.90–1.10x (3/4 overlap) | 0.92–1.03x (3/4 overlap) |

In the 1-mesh settle at 256 lanes, three inputs have tight runs and give
1.02–1.03x: 2.47 against 2.55 ms, 2.80 against 2.86, and 4.68 against 4.78.
The fourth, the input-order sphere, gives 1.55x from a row whose own runs
spread 5.36–11.37 ms.

What each comparison says:

- **The clear pass and its barrier.** One clear of every claim plus one
  barrier per round costs about 2–3% of a settle on one mesh. With more
  meshes it is lost in noise. That is a small part of the library's 10–35%
  per-dispatch gap to A, so a round-stamped-bid fast path, which removes
  exactly these, would recover little on this GPU.
- **Clearing all claims against clearing pending corners only.** Clearing
  only pending corners is not a win. It is never clearly faster: its cells
  run from 3% faster to 22% slower in the settle, and up to 47% slower in
  the all-edges batch. The two do different work: the full clear stores one
  word per vertex, while the pending clear reads every candidate's status
  and corners and stores four words per pending candidate. With every edge
  requested, that is about 12K candidates against 4.2K vertices.
- **Five-word against one-word candidates.**
  - *Time:* the same within noise, or a few percent slower. In the settle
    the one-word variant is 2–8% slower in most cells. Re-reading the quad
    from the mesh costs about what reading four words from the candidate
    list saves.
  - *Memory:* storage scratch falls from 38.5 to 14.3 bytes per face, 16
    bytes per edge.
- **Packed layout against separate buffers.** No difference that this run
  can separate. The settle's 1-mesh rows, the least noisy, are 0.94–1.02x.
  The packed buffer costs one binding instead of three and nothing
  measurable in time.
- **Storage against workgroup-memory claims** are covered in the next
  section, at three sizes. Turning zero-fill on or off made no consistent
  difference; the cells move both ways within the noise.

### Storage against workgroup-memory claims at three sizes

Median-ratio ranges, workgroup claims against the library kernel at the
same lane count, zero-fill off. "All" is one batch requesting every edge;
"settle" is the Delaunay settle in one dispatch. The zero-fill rows are in
the raw file and differ from these by no consistent amount.

| vertices per mesh | rows | 1 mesh | 8 meshes | 64 meshes | 256 meshes |
|---|---|---:|---:|---:|---:|
| about 1K (4,496 B) | all, 128 | 0.30–0.98x (2/4 overlap) | 0.97–2.86x (3/4 overlap) | 0.96–2.53x (4/4 overlap) | 0.82–1.22x (4/4 overlap) |
|  | all, 256 | 0.87–2.95x (4/4 overlap) | 0.49–2.98x (2/4 overlap) | 0.99–2.63x (4/4 overlap) | 0.80–1.17x (4/4 overlap) |
|  | settle, 128 | 0.96–0.98x (3/4 overlap) | 0.99–1.23x (4/4 overlap) | 0.93–0.98x (4/4 overlap) | 0.92–1.14x (3/4 overlap) |
|  | settle, 256 | 0.95–0.99x (2/4 overlap) | 0.96–0.99x (4/4 overlap) | 0.76–0.97x (4/4 overlap) | 0.97–1.15x (3/4 overlap) |
| about 4K (17,432 B) | all, 128 | 0.58–0.97x (1/4 overlap) | 0.92–0.97x (4/4 overlap) | 0.75–0.96x (3/4 overlap) | 1.07–1.45x (3/4 overlap) |
|  | all, 256 | 0.93–1.43x (2/4 overlap) | 0.69–0.91x (4/4 overlap) | 0.84–1.24x (4/4 overlap) | 0.81–1.01x (4/4 overlap) |
|  | settle, 128 | 0.90–0.97x (1/4 overlap) | 0.95–1.01x (3/4 overlap) | 0.93–0.98x (2/4 overlap) | 1.06–1.63x (1/4 overlap) |
|  | settle, 256 | 0.93–0.96x | 0.95–1.45x (3/4 overlap) | 0.97–1.10x (3/4 overlap) | 0.85–0.99x (3/4 overlap) |
| about 7K (30,512 B) | all, 128 | 0.95–0.96x (3/4 overlap) | 0.92–0.98x (2/4 overlap) | 1.51–1.68x (1/4 overlap) | 1.58–1.92x |
|  | all, 256 | 0.93–0.99x (4/4 overlap) | 0.48–0.98x (3/4 overlap) | 0.80–1.37x (4/4 overlap) | 1.09–1.21x (4/4 overlap) |
|  | settle, 128 | 0.95–0.99x (2/4 overlap) | 0.96–0.98x (1/4 overlap) | 1.29–1.74x | 1.14–2.03x |
|  | settle, 256 | 0.96–0.97x (2/4 overlap) | 0.95–0.99x (3/4 overlap) | 1.07–1.53x (1/4 overlap) | 0.99–1.24x (3/4 overlap) |

The bytes are the largest input's workgroup claims at that size.

- **For 1 or 8 meshes, workgroup claims are mostly 1–10% faster in the
  settle**, at every size. The run ranges often overlap, and two noisy cells
  go the other way (up to 1.45x).
- **At about 7K vertices with 64 or 256 meshes they are 1.07–2.0x slower**,
  worst at 128 lanes. A plausible cause, not measured: 30 KB of workgroup
  memory per workgroup leaves room for only one workgroup at a time on each
  GPU core.
- **At about 4K vertices with 256 meshes the result splits by lane count:**
  slower at 128 lanes, slightly faster at 256.
- **The 1K all-edges rows are too noisy to read.** Their ratios run from
  0.3x to 3x, and most cells overlap.
- **Zero-fill.** The default `wgpu` zero-fill of the 30 KB array did not
  cost a consistent amount.
- **Portability.** Above 16 KB this placement needs an adapter whose limit
  is higher than WebGPU's default. A shader that declares the array pays for
  it whether a mesh uses it or not, as the plan noted.

### What the owner has to decide

The gate measured; it decided nothing. These are the open questions it
informs.

1. **The tolerance for "library kernel against variant A".** The plan
   replaced "within noise of A" with a tolerance to be agreed once this cost
   was known. Measured on Metal:
   - all edges: 0.70–1.65x, mostly not separable;
   - per-dispatch settle: about 1.07–1.52x;
   - in-kernel settle: 0.82–1.30x.

   Whether that is acceptable, and which schedule the tolerance applies to,
   is the owner's call.
   - *Decided on 9 December 2026:* the owner accepted the measured cost,
     and the spike kernels were retired. No numeric tolerance was set.
2. **Whether to build a round-stamped-bid fast path** for meshes under
   65,536 edges, as the plan allows if the cost is large. The clear and its
   barrier, which such a path removes, cost about 2–3% of a settle on this
   GPU. Most of the per-dispatch gap to A has other causes, which the gate
   did not separate.
3. **Candidate width.** Five words (the plan's default) or one word. One
   word saves 16 bytes per edge of scratch for a few percent of settle time.
4. **Layout.** The packed buffer showed no measurable cost against separate
   buffers. Whether that settles the plan's "packing into one topology
   buffer" recommendation is the owner's call.
5. **A workgroup-memory claim specialisation.** It is worth offering only for
   batches of few meshes, where it gains 1–10%. It loses up to 2x on many
   large meshes, and above 16 KB it needs a non-default limit. Whether a
   second pipeline is worth that is open.
6. **Settling in one dispatch as the documented way to settle.** It was the
   fastest library schedule at 64 and 256 meshes. It uses one seed for every
   pass, which this gate did not find to slow convergence.
7. **Another backend.** Every number here is Metal on one M1 Max. Measuring
   another backend before the API is treated as settled remains open, as in
   the spike's follow-ups.
