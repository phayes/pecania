# Skipping empty runs of Boolean candidates

**A compact index saved a median 2.1% of wall time on the 51
successful differences.** It is now the default in the
[workgroup splitter](../shaders/workgroup/corefine.wesl). It leaves
the geometric tests, limits and order of cuts unchanged. The
[134 placements](boolean_lookup.csv) returned exactly the same split
reports and face buffers. We still get 51 validated results, 59
precision refusals and 24 vertex-limit refusals. The single-pair
timings came from the experiment before making the index the default.
We repeated the [batches](#independent-pairs-in-batches) with the
new default.

## Why skipping rows is safe

Most candidate triangle pairs do not touch a particular source face.
Split the candidate array into at most 32 consecutive blocks of
`ceil(count / 32)` rows. Each lane marks both faces of every candidate
it owns, using atomic OR on one 32-bit mask per bucket. The key is
the combined face number (all of A, then all of B) modulo 1,024.
The entire index costs 4 KiB of workgroup memory. It adds no dispatch,
bindings or per-pair device buffers.

A candidate at position *k* sets bit `floor(k / stride)` before an
unconditional workgroup barrier. Each face visits the marked blocks in
ascending order and still checks the face ID on every row it reads.
Two faces sharing a bucket can only add work. Even invalid or unresolved
cuts keep their original checks. Visiting rows in order preserves corner
numbering and the first fault. Preflight still charges the full scan.

[Coverage masks](https://www.ea.com/technology/news/coverage-bitmasks)
and [tiled light culling](https://developer.arm.com/cfs-file/__key/communityserver-blogs-components-weblogfiles/00-00-00-20-66/3_2D00_mmg2020_2D00_deferred_2D00_unity_2D00_chang.pdf#page=35)
provide precedents for representing occupied regions in one word.
[Apple's Metal compute guidance](https://developer.apple.com/videos/play/tech-talks/10580/)
motivated checking the workgroup memory tradeoff on batches as well
as one pair at a time.

## Scheduling the affected faces

The Phase 3.8 deferred-quality splitter uses `packed_split`. For up
to 16,384 source faces, the upper half of the same 4 KiB holds one
bit per face. The lower half holds 512 candidate range masks.
Clear before marking. Skip only confirmed empty cuts with zero
vertices. Every other candidate marks the affected rows, including
point and area contacts. A barrier separates marking from reading.
For larger jobs retain the 1,024 original range masks and schedule.

The first pass over source rows checks the grid and vertex IDs and
writes just the three original corners and one triangle if the face
is unmarked. Its other payload is inactive. The remaining pass walks
the bitmap in source order. Lane i splits active face ordinals i,
i + W, i + 2W and so on for a group of width W. Each lane skips
whole words by their population count. The final reduction takes
the smallest failure from both passes. No successful prefix after a
failure is used. The adaptive retry requires its original lane
prefixes and therefore keeps the previous schedule.

See [the schedule measurements](boolean_performance.md#38d-schedule-only-affected-faces)
for the one-pair and batch tradeoff.

## Measurements

M1 Max, AC power, strict Metal math on, fast math off, one workgroup
per pair per stage. The two kernels both include [diagonal repair](boolean_diagonals.md).
The comparison switches only candidate lookup. Each sample starts with
the same prepared operands and includes fresh intersections through
output and report readback. We audited the geometry outside the timed
section. All successful meshes kept identical triangle indices and
position bits and passed the independent CPU integer contact test.
Refusals emitted zero faces.

For each placement we took four samples per version, alternating
which ran first. The two wall columns are medians of per-placement
medians, in milliseconds. Savings are paired. We subtracted the two
times for each placement before taking the median and quartiles.
Percentages are the median of individual percentage savings.

| Placements | Linear wall | Indexed wall | Faster | Saved ms, median (middle 50%) | Saved |
|---|---:|---:|---:|---:|---:|
| Original successes (20) | 133.52 | 130.79 | 19 | 2.45 (1.58–3.16) | 1.9% |
| Recovered by repair (31) | 184.76 | 181.56 | 31 | 5.04 (3.17–7.23) | 2.3% |
| All successes (51) | 170.18 | 166.68 | 50 | 3.35 (2.26–6.85) | 2.1% |
| Refused (83) | 65.66 | 59.59 | 83 | 6.52 (4.16–9.43) | 9.7% |

For the successful differences, the split stage alone saved 11.3%
in the full run. The median change in verification and classification
was below 0.03 ms apiece. Median verification still took 68.6 ms,
compared with 29.1 ms for splitting. The split times on the 20
original successes fell from 23.19 to 20.61 ms. This recovers part
of the cost of diagonal repair. The earlier 18.0 ms measurement with
repair disabled was a separate experiment.

An independent split-only comparison read both full output buffers
once per placement before timing and checked the reports again on
each repetition. GPU timestamps were lower in 133 of 134 cases. The
largest candidate list had 4,460 entries for 2,294 source faces
(Teapot minus Grille along z). Its isolated time fell from 210.59 to
187.34 ms. It still refused the operation. The smallest list, 92
entries, was the one wall-time loss in the full study, 0.07 ms.

### Independent pairs in batches

The [batch run](boolean_lookup_batches.csv) groups the same placements
in corpus order, sixteen groups of eight and one of six. Each pair
has its own workgroup and data. We check reports and returned meshes
against a full scan again, including nonzero base offsets. A separate
control uses 32 pairs of overlapping boxes with 12 faces per operand.

All 17 real batches ran faster. The median wall saving was 9.62 ms
per batch (3.3% paired, middle 50% from 6.17 to 15.60 ms). The box
control took 19.48 ms with linear scans and 19.17 ms with the index.
The current code compiles the linear scan with `bench_linear_scan`
for reproduction.

We [repeated the batch measurement](boolean_lookup_repeat.csv)
after changing the default. All 17 real batches were again faster,
with a paired median saving of 7.28 ms (2.1%, middle 50% from 4.52
to 9.73 ms). The boxes took 19.66 and 19.30 ms respectively.

These figures apply to this sample and device. Larger jobs may cause
more bucket collisions. Keep the existing work limits. A faster
refusal has no benefit for coverage.

## Reproduction

Prepare the [corpus](boolean_corpus.md#reproduce) and export its
environment variables. The published counts include the opt-in Bunny.
Run on AC power. Unset the repeat variables for untimed checks.
The script prints the paired statistics to standard error. It needs
four repeats of each timed comparison to write the two CSVs.

```sh
corpus_test() {
  cargo test --locked --release --features workgroup-bench --test flat_cuts -- \
    --ignored --nocapture --test-threads=1 "seam::batch::corpus::$1"
}
MOPMESH_BLOCKS=4 corpus_test trace::candidate_blocks > isolated.log 2>&1
MOPMESH_DIAGONALS=4 corpus_test diagonals::compare_lookup > lookup.log 2>&1
MOPMESH_DIAGONALS=4 corpus_test diagonals::batched_lookup > batches.log 2>&1
python3 tools/boolean_corpus/lookup.py isolated.log lookup.log batches.log batches.csv > lookup.csv
```

## Finer rows in the unused bitmap tail

The `fine_cut_ranges` feature borrows the last 384 words of the
packed bitmap when there are at most 4,096 source faces and 1,024
candidates. Up to 128 words suffice for the active faces at that size,
leaving words 640 through 1,023 free. Divide them into twelve banks
of 32 words each. Global source row *i* uses bank *i* modulo 12.
Each nonempty candidate *k* sets bit *k* modulo stride in word
*floor(k / stride)* in both endpoint banks. The longest possible
stride is 32. Preserve the original 512 coarse words and set the same
block bits as before.

At lookup, walk the coarse blocks in increasing order. Within a block
read the bank word and visit its set bits from least to most significant.
Every candidate marked for this face necessarily set both bits. Other
faces may set just the coarse bit, just the fine bit or both. An empty
bank word skips a whole block. A nonempty one still requires a full
face ID match. This preserves encounter order and the first failure.
Every bit represents a real index even in the final partial block.

The private offset is positive only for one indexed call and becomes
zero before leaving it. A direct split has no hint. The workgroup
clears the full 1,024 words before marking, synchronizes after marking
and keeps the table until the last indexed lookup. Larger pairs keep
the existing ranges. Face bands require those same words, so the two
schedules cannot be enabled together.
