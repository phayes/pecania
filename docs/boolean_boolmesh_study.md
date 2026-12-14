# BoolMesh in single precision

**The largest gap was one prepared subtraction.** On the M1 Max,
MopMesh Fast with subgroups took 5.67 ms, 2.55 times the 2.22 ms median
for BoolMesh with four Rayon threads. With a shared MopMesh pair,
four results took 9.52 ms against 8.65 ms for four independent BoolMesh
calls, a ratio of 1.10. The four-result ranges overlap.

The outputs have different costs. BoolMesh constructs a new manifold
including normals, connectivity and a collision tree for each result.
We also extract packed host arrays. MopMesh returns GPU buffers and a
host report. These are timings for the public workflows on one fixture.
They cannot isolate the cost of the Boolean algorithm or establish a
speed ranking for callers who need equivalent downstream data.

## Prepared bunny and teapot

14 December 2026. Wall medians in ms, with ranges for the reported
work. A is the bunny. Four means A minus B, B minus A, intersection
and union. The two input files matched the [original CPU
comparisons](boolean_trueform_study.md) byte for byte. Both have
`f32` coordinates. Together they contain 1,077 vertices and 2,150
triangles at placement `bunny,teapot,3,x`.

| Implementation | Prepare both | A minus B | All four |
|---|---:|---:|---:|
| BoolMesh serial | 0.81 | 2.57 (2.41–2.78) | 10.06 (9.71–10.32) |
| BoolMesh Rayon 1 | 0.90 | 2.96 (2.68–8.53) | 11.32 (10.70–17.80) |
| BoolMesh Rayon 2 | 0.89 | 2.23 (2.13–2.77) | 9.03 (8.50–11.15) |
| BoolMesh Rayon 4 | 1.04 | 2.22 (2.01–2.55) | 8.65 (7.95–10.40) |
| BoolMesh Rayon 6 | 1.14 | 2.27 (2.11–2.45) | 8.84 (8.53–10.26) |
| BoolMesh Rayon 8 | 1.29 | 2.40 (2.21–22.29) | 9.44 (9.07–11.51) |
| BoolMesh Rayon 10 | 1.32 | 2.54 (2.26–2.88) | 9.91 (9.27–10.66) |
| MopMesh Fast one-shot, portable | Excluded | 5.70 (5.39–7.95) | — |
| MopMesh Fast one-shot, 32-lane subgroups | Excluded | 5.67 (5.43–9.41) | — |
| MopMesh Fast, complete pair | Excluded | 8.10 (7.81–8.89) | 9.52 (9.12–10.33) |

- [BoolMesh 0.2.3](https://github.com/komietty/boolmesh/tree/951372ea556fd5418e7087dc6f728cb3f4bb4768),
  Rust 1.100.0, release, `f32` throughout Boolean evaluation. The
  constructor accepts only doubles, so widen the stored single-precision
  coordinates exactly before timing preparation. The driver statically
  checks the library's `Real` type. Prepare includes construction of both
  operand manifolds with their acceleration structures. No attributes.
- Start each timed Boolean with those operands. Include construction and disposal
  of the result manifold and extraction to packed host positions and
  indices. Keep all four indexed arrays alive together. Exclude input
  preparation, disk access, independent checks and destruction of
  the returned arrays. Five warmups, 21 timed samples per block, rotating
  preparation, one and four. Reverse configuration order for block two.
  Pool the 42 samples. Four-thread block medians were 2.16 and 2.29 ms
  for one, 8.43 and 8.87 ms for four. The difference medians for two and
  four threads were less than 0.01 ms apart. A separate check of the
  runner during other tests gave 2.22 and 8.44 ms at four threads.
  That repeat is excluded from the table.
- [MopMesh on strict Metal](boolean_performance.md#production-one-shot-fast),
  wide ranked Fast, commit `1e1bf4a`. The public one-shot call uses
  `encode_one`. Time through blocking report readback, leaving the
  geometry on the GPU. Two warmups and 24 timed samples interleaved
  with staged controls. The earlier two runs gave 5.68 ms with
  subgroups and 5.88–5.93 ms portable. The separate staged rerun used
  two blocks of five warmups and 21 samples. It builds a fresh pair per trial and shares it across
  four constructions. Four independent staged calls took 32.26 ms.

## What the implementations share

[BoolMesh's public entry](https://github.com/komietty/boolmesh/blob/951372ea556fd5418e7087dc6f728cb3f4bb4768/src/lib.rs)
takes the operation up front. The
[directional work](https://github.com/komietty/boolmesh/blob/951372ea556fd5418e7087dc6f728cb3f4bb4768/src/boolean03/mod.rs)
can run crossing and winding queries in both directions concurrently.
[Output construction](https://github.com/komietty/boolmesh/blob/951372ea556fd5418e7087dc6f728cb3f4bb4768/src/boolean45/mod.rs)
scans operation-specific counts, assigns vertices and assembles surviving
edges. Triangulation, simplification and rebuilding the result manifold
follow. This resembles [Manifold](boolean_manifold_study.md). There is
no public reusable pair in this revision. All four outputs require
independent calls.

For one-shot work, measure the time spent assembling retained edges and
building triangles separately. Check whether the two crossing directions
and the winding queries can overlap within a workgroup. The CPU thread
sweep alone cannot predict a GPU workgroup width. For repeated operations,
keep a reusable pair and look to [Trueform](boolean_trueform_study.md)
for cheaper extraction. Use BoolMesh for study and benchmarking only.

## Output checks

One untimed set of four per configuration per block gave 14 byte-identical
sets. The [native checker](../tests/support/seam/batch/corpus/exports.rs)
verified input identity and checked one unique set. All four passed the
seven GPU checks. The independent audit found no illegal contacts or
distant membership disagreements. Near the surface it found **18 of
778** sampled disagreements. The [earlier staged MopMesh
audit](boolean_performance.md#prepared-boolean-results) found 14 of 780.
The samples depend on the output. This is a diagnostic on one pair.

| Result | Vertices | Triangles | Far disagreements | Near disagreements |
|---|---:|---:|---:|---:|
| A minus B | 718 | 1,436 | 0 / 194 | 1 / 194 |
| B minus A | 679 | 1,354 | 0 / 194 | 5 / 194 |
| Intersection | 276 | 544 | 0 / 196 | 9 / 196 |
| Union | 1,121 | 2,246 | 0 / 194 | 3 / 194 |

## Reproduce

Use the [locked research corpus](boolean_corpus.md) with permission to
use the bunny. Run from the MopMesh root with the pinned BoolMesh
checkout in the sibling directory. The [driver](../tools/boolean_corpus/boolmesh/src/main.rs)
has its own manifest and lockfile.
The [runner](../tools/boolean_corpus/boolmesh/run.py) checks the Git
revision and clean checkout, prints the Rust version, verifies both
placed files against the original CPU hashes and builds both variants.
It checks 21 samples per block, compares all 14 sets of exports byte for
byte, validates one set and prints the path to the raw files. The
four-result audit requires all seven GPU checks and agreement at the
distant samples. Read the `NATIVE` rows for near-surface disagreements.

```sh
export MOPMESH_CORPUS=prior_art/boolean-corpus MOPMESH_STANFORD_RESEARCH=1
python3 tools/boolean_corpus/boolmesh/run.py
cargo test --locked --release --features workgroup-bench --test flat_cuts \
  -- --ignored --nocapture --test-threads=1 profile::prepared_totals production::production_cost
```
