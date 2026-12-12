# Gate A on Apple M1 Max

11 December 2026. Metal, AC power, release builds. All times below use
GPU pass timestamps on this adapter. CPU packing, linking, buffer creation,
submission overhead and readback are outside the timed region. Other
vendors and backends remain unmeasured.

## Flip comparison

The comparison uses three builds, all with the same Cargo lockfile, Nibe
0.2.0, workgroup 0.1.0 and wgpu revision `644baca7`. The baseline is a
source snapshot of `47b749f`, including its version 1 layout and Rust
builder. To build it with the new dependencies, use the Cargo manifests
and build script from `1100d16`. In the old shader sources and workgroup
override path replace `nibe_gpu::workgroup::` with `workgroup::` and
`lowbias32_u32` with `lowbias32`. Only the library kernel is timed.
The two version 2 builds both use `1100d16`. The control replaces
`shaders/flat/quad.wesl` with the file from `4e109d4`, reversing just
`1d166b1`. This comparison isolates the shared fan step. Comparing with
the baseline also includes VE, checked descriptors and other changes.

```sh
MOPMESH_BENCH=1 MOPMESH_BENCH_FACES=8192 MOPMESH_BENCH_RUNS=9 \
SPIKE_LANES=128,256 SPIKE_KERNELS=lib SPIKE_BATCHES=1,8,64,256 \
cargo test --release --locked --lib spike_workgroup_mesh_benchmark -- --ignored --nocapture
```

Run one batch size at a time and rotate the order of the three builds.
Each row takes the median of nine fresh runs after one warmup. Compare
matching rows for the sheared grid, twisted sphere, and shuffled copy of
each. Each row either requests every edge once, settles Delaunay with a
dispatch per pass or settles within one dispatch. The benchmark checks
each final mesh and rejects retries. Workgroup zero-fill is disabled for
flips in all builds.

Ratios below are current time divided by the comparison time. A value
below one is faster. For each row first divide the reported medians in
milliseconds, then take the median of those ratios across matching rows.
The last four lines regroup the same 96 observations by mesh count.

| Workload | Rows | Median vs control | Median vs baseline | Faster than control | Range vs control |
|---|---:|---:|---:|---:|---:|
| All | 96 | 0.943 | 0.953 | 84 | 0.732–1.444 |
| All edges | 32 | 0.928 | 0.943 | 24 | 0.732–1.444 |
| Settle across dispatches | 32 | 0.954 | 0.956 | 29 | 0.775–1.047 |
| Settle in one dispatch | 32 | 0.951 | 0.961 | 31 | 0.908–1.021 |
| 1 mesh | 24 | 0.938 | 0.951 | 22 | 0.921–1.095 |
| 8 meshes | 24 | 0.931 | 0.943 | 24 | 0.766–0.976 |
| 64 meshes | 24 | 0.956 | 0.961 | 21 | 0.732–1.100 |
| 256 meshes | 24 | 0.975 | 0.985 | 17 | 0.775–1.444 |

All 96 rows matched on flip counts, batches, dispatches, recorded rounds,
out-of-room counts and remaining Delaunay violations. The harness does
not record round totals for the in-kernel settle. All four 256-mesh
all-edge sphere cases were slower on the first run. The unshuffled sphere at 256 lanes
took 17.34 ms with the shared step versus 12.01 ms without it. The ranges
of 12.09–21.91 and 8.86–20.56 ms overlap.

I reran the four 256-mesh sphere rows with both pipelines on one device,
alternating which ran first. Each pair used fresh uploads, with two
warmup pairs and 20 timed pairs per row. The driver checked every mesh's
result block against its counterpart. All matched. Supply the control
build's linked `flat_flip.wgsl` to repeat the check.

```sh
MOPMESH_COMPARE_FLIP=/path/to/control/flat_flip.wgsl \
cargo test --release --locked --lib flat_paired_flip_benchmark -- --ignored --nocapture
```

| Twisted sphere | Lanes | Median of paired time ratios | Faster pairs |
|---|---:|---:|---:|
| Original | 128 | 0.985 | 12/20 |
| Original | 256 | 0.968 | 12/20 |
| Shuffled | 128 | 1.006 | 10/20 |
| Shuffled | 256 | 0.912 | 18/20 |

**Keep the shared fan step.** The largest slowdown did not repeat in
paired tests. The broader suite favors sharing most consistently when
settling. The fastest relative result (0.732) also came from a noisy
single-pass row. Small differences on these workloads are inconclusive.
This decision interprets the original gate as guarding against a reproducible
slowdown.

## Validator and reductions

```sh
MOPMESH_BENCH=1 cargo test --release --locked --lib \
  flat_validation_reductions_benchmark -- --ignored --nocapture
```

Median GPU microseconds per dispatch. Three pilots of eight dispatches
estimate the time per pass. Each sample then repeats the pass on the same
buffers to target 4 ms, capped at 256 passes. Two warmup samples precede
nine timed samples. Each group handles one mesh. The isolated reductions
use the same functions as the combined summary and include the checked
load, a uniform operation choice and output. Their sum need not equal the
combined time. All checks succeeded and the individual results matched
the combined output. Faces are totals for each batch.

- Small, medium and large each repeat a single sheared grid 64 times,
  respectively 128, 1,058 and 8,192 faces per grid.
- Poles repeats a 7,920-face twisted sphere 64 times. One uses one such
  sphere. Skewed combines 63 small grids with one sphere.

| Batch | Faces | Lanes | Validate | Summary | Counts | Area | Bounds | Lengths |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| small | 8192 | 128 | 50.1 | 35.8 | 22.5 | 23.3 | 20.3 | 19.6 |
| medium | 67712 | 128 | 165.8 | 63.1 | 22.9 | 30.0 | 24.2 | 23.5 |
| large | 524288 | 128 | 1055.3 | 259.4 | 66.3 | 116.3 | 36.2 | 66.9 |
| poles | 506880 | 128 | 1049.4 | 239.2 | 56.4 | 117.0 | 35.1 | 64.7 |
| one | 7920 | 128 | 815.8 | 233.0 | 77.1 | 124.9 | 45.5 | 76.6 |
| skewed | 15984 | 128 | 816.0 | 231.9 | 70.1 | 122.9 | 38.4 | 76.5 |
| small | 8192 | 256 | 65.7 | 39.4 | 22.7 | 23.3 | 23.9 | 19.3 |
| medium | 67712 | 256 | 134.1 | 54.6 | 23.0 | 29.5 | 28.4 | 22.4 |
| large | 524288 | 256 | 683.0 | 157.9 | 41.7 | 79.6 | 32.2 | 45.4 |
| poles | 506880 | 256 | 701.6 | 154.5 | 45.6 | 78.3 | 31.9 | 44.9 |
| one | 7920 | 256 | 463.0 | 135.9 | 46.7 | 72.4 | 33.6 | 48.6 |
| skewed | 15984 | 256 | 481.8 | 135.4 | 47.4 | 78.1 | 30.9 | 48.3 |

Validation uses one storage word per live vertex within the flip claim
allocation, plus 20 output words per mesh. The summary uses shared workgroup
scratch and writes 16 words per mesh. Neither needs edit scratch.

**Batch shape matters.** At 256 lanes the skewed batch takes 482 µs
to validate versus 463 µs for the sphere alone. Its summary takes 135 µs
versus 136 µs. This is consistent with the slowest group dominating the
batch. Repeating the sphere 64 times gives 702 µs for validation and
155 µs for the summary. These are whole-dispatch times. Some isolated
reductions on one sphere still took longer than on 64, even with calibrated
samples. Avoid extrapolating light-load timings to per-face costs or
claiming a specific speedup from batching.

**Keep lane count configurable.** Validation and summary both favor 256
lanes on large grids and the sphere workloads. The small case is
inconclusive. For example, the small validation ranges were 50–154 µs at
128 lanes and 65–148 µs at 256. An earlier fixed eight-dispatch sample
gave different small-case rankings. Keep one workgroup per mesh for
batched editing and measure a separate read-only strategy before adopting
it for a single large mesh.

## Review of the workgroup changes

I reviewed the changes from `47b749f` through `1100d16` around descriptor
loading, fan traversal, edits, validation and the test drivers.

- The packed end bit has the same meaning in EV, FE, EF and VE. The
  shared fan step follows the preceding face edge in the forward walk
  and reverses its end. This agrees with the CPU link construction. An
  open fan yields the last edge even when no face follows it. Keep the
  shared step and the stored VE seed.
- The host proves disjoint ranges. Checked descriptor loads independently
  guard counts and local offsets, but cannot detect another mesh's
  overlapping scratch or a short corner array. An application binding
  must be checked at its actual stride. The flip scratch range is larger
  than validation's one word per live vertex.
- A valid descriptor alone does not establish topology. Validation compares
  fan length with incident edge count and uses the smaller fan for duplicate
  detection. Both passes are bounded. The validator's fresh result slot is
  a useful contract for a public wrapper. The low-level flip and query
  kernels still intentionally leave outputs unchanged on refusal. Reusing
  an earlier success without a completion flag would be a caller error.
- The existing consumer proves that corner values can follow their vertex,
  but stores the same value on both sides of a shared vertex. It cannot
  establish that a discontinuous UV seam survives. Make that the next
  consumer test, before extending the format to growing edits.

**Follow-up.** The [workgroup consumer](workgroup_next.md#2-prove-the-gpu-boundary-with-a-consumer)
subsequently exercised a discontinuous seam before insertion and splitting.
The second-backend gate remains open.
