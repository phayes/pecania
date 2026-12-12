# Comparing edge flips on shared inputs

**G2 on Apple M1 Max, Metal, 12 December 2026.** One writer group per
mesh works well for independent surfaces. For a large connected surface,
the answer depends on whether we want a single conflict-free set or a
mesh with no violations of the angle test.

## What the comparison measures

The [harness](../src/gpu/spike_bench.rs) runs the [workgroup flip
kernel](../runtime_shaders/flat_flip.wesl) and the [frozen patch
runtime](../src/gpu/spike_baseline.rs). Both get fresh copies of the
same [positions and triangles](../src/workgroup/harness/spike_mesh.rs)
for every warmup and sample. A batch contains independent meshes with
small repeatable position changes. The patch upload joins them as
disconnected components. Topology construction, partitioning, pipeline
creation and initial uploads happen outside the timed interval. An empty
submission flushes pending upload copies before we start the timer.

- **Mesh** uses 256 lanes, one group per mesh, with no spare topology
  rows. It allows 48 selection rounds per pass and 4,096 steps per fan.
  Both paths disable implicit workgroup memory initialization in
  their flip kernels. The workgroup kernel initializes its state explicitly.
- **Patch** uses the default partition and reserves twice the slots and
  global IDs. A pass gives priority to local flips before eight rounds
  of cross-patch coordination. Its interior shader uses 128 lanes.
  The CSV uses zero for the lane count of this multi-kernel path.
- **All edges** offers every edge once. Each method chooses a compatible
  set. A batch includes all internal selection rounds. This tests
  throughput and connectivity. It can make the geometry worse.
- **Settle** starts again from the original mesh. Both rules request an
  edge when the two opposite angles sum to more than π + 0.001 radians.
  This is an approximate test on the supplied 3D positions. It differs
  from the exact planar integer grid operation in the public Rust API.

Mesh and Patch each submit one batch at a time, stopping after a batch
with no flips or retries, or at 400 batches. Patch also continues if
there are lost claims, since its next seed could pick different winners.
**Fused** uses the same workgroup kernel and seed (zero) as Mesh,
looping inside one dispatch.
Each mesh can stop independently. Patch changes its priority seed each
batch. Edge numbering, priorities and winners can differ across runtimes.

Every run checks the resulting oriented surface, used vertices and
counts independently for each mesh. It also checks the packed header,
descriptors and relations or the legacy owners, copies, maps and ribbons.
For one batch, the number of removed diagonals must match the reported
flips. Across multiple batches this count is a lower bound, since a
later flip can undo an earlier one. For settling, the [CPU check](../src/workgroup/harness/validate.rs)
recounts violations, including those blocked by an existing diagonal.
Rounding close to the angle threshold can cause disagreement.

## Reading the numbers

The [raw CSV](flip_comparison.csv) contains 240 measured runs in execution
order. Each table row summarizes six samples after one warmup. Each
pair of repetitions reverses the method order, and the starting method
rotates between pairs. Each method occupies every position equally often.
The tables give medians, including the median of per-run throughput.
Small jobs showed substantial variation.

- **GPU** sums each submission's span from earliest pass start to latest
  end. It includes intervening gaps and copies. The CSV also reports
  summed pass durations, which can double-count overlap.
- **Wall** includes recording, dynamic buffers and bindings, timestamp
  resolution, submission and waiting. The **through readback** column
  gives the longer wall interval, including timestamp mapping, all status
  transfers and the host stopping decision. Patch reads one status per
  edge ID. Mesh and Fused read a 16-word result block per mesh. Both wall
  intervals exclude reading topology and validating it.
- **Outstanding** counts eligible requests that did not flip in the
  final pass. This includes lost claims, explicit retries, existing
  diagonals, fan limits and capacity refusals. A lost claim is a final
  decision for this batch. Only an explicit retry is still waiting for
  selection. A subsequent pass evaluates candidates again.

## One batch requesting every edge

Each Mesh submission records one compute pass. Patch builds a request
mask on the CPU and records 156 compute passes, including a check for
unused IDs against that mask and indirect passes that may launch no
workgroups. No method hit the fan limit or reported a capacity refusal
in these single batches. All outstanding requests except those in the
Retry column lost a claim.

| Input | Method | GPU ms (range) | Wall ms | Through readback ms | Flips | Flips/GPU ms | Outstanding | Retry | Violations |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 × 2,048 | Mesh | 0.52 (0.35–0.85) | 0.99 | 1.24 | 192 | 375.1 | 2,816 | 0 | 832 |
| 1 × 2,048 | Patch | 12.70 (7.78–17.80) | 16.09 | 16.43 | 199 | 15.8 | 2,809 | 0 | 825 |
| 64 × 512 | Mesh | 0.42 (0.27–0.43) | 0.87 | 1.21 | 3,072 | 7,278.7 | 44,032 | 0 | 13,312 |
| 64 × 512 | Patch | 7.40 (7.34–9.50) | 11.12 | 11.66 | 3,363 | 454.4 | 43,741 | 0 | 13,021 |
| 1 × 32,768 | Mesh | 12.53 (10.86–17.16) | 13.03 | 13.40 | 3,147 | 251.3 | 45,749 | 0 | 13,237 |
| 1 × 32,768 | Patch | 23.97 (21.39–27.64) | 27.57 | 28.10 | 3,001 | 125.2 | 45,895 | 1,180 | 13,383 |
| Shuffled 32,768 | Mesh | 14.56 (11.89–15.49) | 15.06 | 15.40 | 3,128 | 214.9 | 45,768 | 0 | 13,256 |
| Shuffled 32,768 | Patch | 26.10 (22.31–28.44) | 30.10 | 30.67 | 2,950 | 113.1 | 45,946 | 1,616 | 13,434 |
| Sphere 32,760 | Mesh | 15.31 (12.54–17.08) | 15.88 | 16.68 | 3,100 | 202.6 | 46,040 | 0 | 13,101 |
| Sphere 32,760 | Patch | 24.69 (22.79–26.03) | 28.39 | 28.91 | 2,868 | 116.2 | 46,272 | 2,148 | 13,333 |
| 16 × 8,192 | Mesh | 4.71 (4.41–5.79) | 5.22 | 5.58 | 12,512 | 2,657.4 | 182,048 | 0 | 53,024 |
| 16 × 8,192 | Patch | 31.25 (29.39–32.55) | 36.04 | 37.04 | 12,457 | 398.6 | 182,103 | 2,174 | 53,079 |
| 1 × 131,072 | Mesh | 31.59 (30.08–32.93) | 32.11 | 32.48 | 12,458 | 394.4 | 183,638 | 0 | 53,078 |
| 1 × 131,072 | Patch | 31.49 (29.17–32.40) | 37.72 | 38.75 | 11,899 | 377.9 | 184,197 | 4,857 | 53,637 |
| 1 × 524,288 | Mesh | 111.93 (109.79–115.09) | 115.94 | 116.33 | 49,894 | 445.8 | 735,514 | 0 | 212,250 |
| 1 × 524,288 | Patch | 61.54 (55.56–63.41) | 75.20 | 78.53 | 47,126 | 765.7 | 738,282 | 20,487 | 215,018 |

## Settle from the original triangles

All measured runs finished with no outstanding requests and no remaining
violations by the CPU angle test. The table counts every capacity refusal
over the run. These are events and can include the same edge more than
once. Each Patch batch records 155 compute passes. Mesh records one per
batch. Fused records one pass in total, and its batch count is the
maximum over the meshes, including the last check for progress.

| Input | Method | GPU ms (range) | Wall ms | Through readback ms | Flips | Flips/GPU ms | Batches | Capacity refusals | Violations |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 × 2,048 | Mesh | 0.92 (0.89–1.09) | 3.72 | 5.74 | 1,024 | 1,110.4 | 8 | 0 | 0 |
| 1 × 2,048 | Fused | 0.77 (0.66–0.95) | 1.12 | 1.44 | 1,024 | 1,352.9 | 8 | 0 | 0 |
| 1 × 2,048 | Patch | 79.50 (75.67–85.77) | 107.61 | 111.06 | 1,024 | 12.9 | 9 | 0 | 0 |
| 64 × 512 | Mesh | 1.39 (1.39–1.41) | 4.20 | 6.68 | 16,384 | 11,801.2 | 8 | 0 | 0 |
| 64 × 512 | Fused | 1.11 (1.11–1.12) | 1.55 | 1.92 | 16,384 | 14,723.3 | 8 | 0 | 0 |
| 64 × 512 | Patch | 61.39 (57.29–68.12) | 91.15 | 96.25 | 16,384 | 266.9 | 9 | 0 | 0 |
| 1 × 32,768 | Mesh | 19.25 (14.86–22.92) | 23.29 | 26.15 | 16,384 | 851.9 | 9 | 0 | 0 |
| 1 × 32,768 | Fused | 18.31 (12.25–24.01) | 18.76 | 19.15 | 16,384 | 895.7 | 9 | 0 | 0 |
| 1 × 32,768 | Patch | 183.07 (177.47–188.61) | 229.68 | 236.99 | 16,384 | 89.5 | 14 | 0 | 0 |
| Shuffled 32,768 | Mesh | 21.87 (15.23–28.59) | 25.19 | 28.02 | 16,384 | 764.5 | 9 | 0 | 0 |
| Shuffled 32,768 | Fused | 19.44 (16.50–25.49) | 20.06 | 20.62 | 16,384 | 844.9 | 9 | 0 | 0 |
| Shuffled 32,768 | Patch | 199.41 (193.68–204.56) | 245.11 | 252.52 | 16,384 | 82.2 | 14 | 0 | 0 |
| Sphere 32,760 | Mesh | 24.90 (19.20–30.72) | 31.49 | 36.51 | 25,116 | 1,012.6 | 17 | 0 | 0 |
| Sphere 32,760 | Fused | 24.83 (19.34–28.31) | 25.31 | 25.65 | 25,116 | 1,013.7 | 17 | 0 | 0 |
| Sphere 32,760 | Patch | 325.81 (322.13–332.37) | 400.70 | 412.60 | 25,116 | 77.1 | 22 | 46 | 0 |
| 16 × 8,192 | Mesh | 9.81 (9.52–10.48) | 13.26 | 16.04 | 65,536 | 6,678.0 | 9 | 0 | 0 |
| 16 × 8,192 | Fused | 7.76 (5.01–9.50) | 8.41 | 8.98 | 65,536 | 8,704.4 | 9 | 0 | 0 |
| 16 × 8,192 | Patch | 225.86 (217.54–230.68) | 277.43 | 289.59 | 65,536 | 290.2 | 12 | 0 | 0 |
| 1 × 131,072 | Mesh | 52.30 (50.15–56.78) | 56.69 | 59.38 | 65,536 | 1,253.1 | 9 | 0 | 0 |
| 1 × 131,072 | Fused | 53.67 (47.57–58.24) | 54.21 | 54.63 | 65,536 | 1,221.4 | 9 | 0 | 0 |
| 1 × 131,072 | Patch | 254.22 (247.68–258.41) | 311.20 | 324.54 | 65,536 | 257.8 | 13 | 0 | 0 |
| 1 × 524,288 | Mesh | 201.08 (192.49–206.95) | 209.50 | 212.94 | 262,144 | 1,303.7 | 9 | 0 | 0 |
| 1 × 524,288 | Fused | 202.01 (200.94–203.50) | 206.45 | 206.87 | 262,144 | 1,297.7 | 9 | 0 | 0 |
| 1 × 524,288 | Patch | 577.10 (572.89–587.65) | 674.60 | 715.77 | 262,144 | 454.2 | 14 | 2 | 0 |

## What changes with size

**Keep independent meshes separate.** Fused settled 64 grids of 512
faces in 1.11 ms of GPU time. One grid with the same total of 32,768
faces needed 18.31 ms. Both completed 16,384 flips. Splitting a connected
surface introduces ownership, boundary and synchronization costs that
the independent grids avoid.

**Choose the measurement that matches the application.** Around 131,072
faces on one grid the GPU time ranges for one batch overlap. At 524,288
faces Patch completed 765.7 flips per GPU ms against 445.8 for Mesh,
even though Patch finished fewer flips. For the full settle Mesh took
201.08 ms and Patch took 577.10 ms for the same 262,144 flips. Patch
records its coordination passes even as requests become scarce.
The comparison includes different scheduling policies, storage and
implementation overhead. It cannot isolate the cost of
partitioning or establish a portable threshold for switching runtimes.

**Keep long jobs bounded.** On 64 small grids the host loop takes
6.68 ms through readback, compared with 1.92 ms for Fused. On a large
surface the GPU ranges can overlap and a fused dispatch can occupy the
device for much longer. Give iterative algorithms a per-dispatch budget
and let applications choose how often they need progress.

One useful follow-up from [Dynamic Mesh Processing on the GPU, section
6.3](https://escholarship.org/content/qt1sm051d2/qt1sm051d2_noSplash_29b4474356c298d75bce47ae1ac1f7c7.pdf#page=15)
is to time a neighborhood query before and after edits. When revisiting
patches, compare that query on the edited layout and a fresh rebuild of
the same edited surface. This would distinguish changes in layout from
changes in connectivity.

## Reproduce

Run the correctness case without timestamp support and the optional
benchmark with both runtimes enabled.

```sh
cargo test --locked --release --all-features --lib gpu::spike_bench:: -- --include-ignored --skip _benchmark

compare_flips() {
  MOPMESH_BENCH=1 MOPMESH_BENCH_RUNS=6 SPIKE_LANES=256 \
    MOPMESH_BENCH_FACES="$1" SPIKE_BATCHES="$2" SPIKE_INPUTS="$3" \
    cargo test --locked --release --all-features --lib \
    gpu::spike_bench::spike_workgroup_mesh_benchmark -- --exact --ignored --nocapture
}
compare_flips 2048,32768 1 0
compare_flips 512 64 0
compare_flips 32768 1 1,2
compare_flips 8192 16 0
compare_flips 131072 1 0
compare_flips 524288 1 0
```

Input indices 0–3 select grid, sphere, shuffled grid and shuffled sphere.
Sizes are targets per mesh. Use `SPIKE_KERNELS=lib` or `baseline` to
select one runtime. The default run count is twice the number of methods
in each comparison. Unsupported lanes or device limits are printed as
skips. A validation failure fails the run.

The CSV distinguishes a single batch (`once`), reaching the batch limit
(`budget`), permanent rejection by existing diagonals (`blocked`),
other unresolved requests (`stalled`), a remaining CPU violation without
a GPU request (`residual`) and agreement on completion (`clean`).
Timeouts and unexpected GPU errors fail the run.

The CSV counts timed compute passes separately from algorithm batches.
It reports reserved topology bytes and estimated scratch per batch,
including the explicit patch request mask for All edges and the unused
valence binding for Mesh. These exclude positions, small parameters,
timing and readback storage. The adapter reported a 4,294,967,292-byte
storage binding limit and 65,535 workgroups per dimension. None of the
measured inputs reached either limit.
