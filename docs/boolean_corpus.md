# Real meshes for workgroup Booleans

**20 of 134 intersecting placements produced a validated difference.**
The direct Boolean and [shared verification](boolean_shared.md) agreed.
None of the real pairs produced a provisional partial weld, so the
conditional retry rate remains unknown. Keep partial welding experimental.

## What happened

The [test](../tests/support/seam/batch/corpus.rs) runs A minus B on
an Apple M1 Max with strict Metal math enabled and fast math disabled.
Each GPU stage uses one workgroup per pair or output. These are
correctness and coverage measurements. No timings were collected.

Of 12 models, 10 passed GPU preparation. The main comparison uses
one order of each of the 45 distinct pairs among those 10, with three
translations per pair. The longest extent is 3, snap distance is 0.1,
the short edge threshold is 1/64 and allowed normal change is 0°.
One placement (Blub and spacer, z) had no surface contacts. The other
134 had at least one intersecting triangle pair.

| Main comparison, intersecting surfaces only | Placements |
|---|---:|
| Validated result | 20 |
| Split refused with `Precision` | 102 |
| Split refused with `TooManyVertices` | 12 |
| Total | 134 |

Thirteen of the 45 model pairs succeeded on at least one intersecting
placement. All three Bunny minus Teapot placements reported `Precision`.
Bunny minus Blub succeeded on all three. Refusals published zero faces.

In 85 of the 134 cases, the graph of contacting faces had multiple
connected components. Such components can give the matcher separate
regions to weld and cut. They do not guarantee a usable boundary.
Across all 134 cases, the seam stage reported 124 `Incomplete` and
10 `Distortion`. No full or partial weld succeeded and none reached
combined verification. The ordinary cutter received every candidate.

### Coverage and controls

| Set | Placements | Input refusals | Valid | Precision | Too many vertices | Work limit |
|---|---:|---:|---:|---:|---:|---:|
| Distinct models, including the noncontact case | 198 | 63 | 21 | 102 | 12 | 0 |
| Near copies | 12 | 2 | 1 | 8 | 0 | 1 |

The first row held for each combination of extent 3 or 1.5 and normal
limit 0° or 30°. Halving the entire frame exactly preserves the
geometry relative to the floating-point grid. It changes the relative
snap budget but supplies no independent evidence for the cutter.
All four settings gave identical output statuses and fault categories
for each placement. The 102 precision refusals apply to these
tessellations, coordinate frame and translations.
The second row held for both turn limits at extent 3.
The 30° runs keep the other study settings. This is the default normal
limit in `BooleanCleanup`, while 0° is the setting in the earlier
welding study. Across the 816 real-model rows, no weld was accepted
or sent to combined verification. These repetitions of the same
pairs are correlated. The data cannot estimate how often users will
encounter a failure.

The [CSV](boolean_corpus_results.csv) starts with two synthetic
positive controls at 10°. One reached combined verification and passed.
The other got an `Intersection` fault there, retried the original
full cut and returned a valid result. Both controls are excluded
from the tables. Count retries among attempts sent to residual cutting
(`partial` plus `retry`). Separate filter refusals from attempts
and use `first_fault` to distinguish collision witnesses from other
reasons for retry.

**Next investigation.** Instrument the [splitter](../shaders/workgroup/split_face.wesl)
to separate rounding failure, coincident rounded points, unusable
child triangles and orientation failures. Each can surface as
`Precision`. The table counts the reported fault per job. A job may
have more than one problematic face. Investigate the [24-vertex cap](corefinement.md)
per source triangle separately. Keep all acceptance checks in place.
To measure partial-weld rejection, look for real components designed
to mate along one boundary and cut across another.

## Sources and preparation

The [Mesh Arrangements for Solid Geometry supplement](https://www.cs.columbia.edu/cg/mesh-arrangements/mesh-arrangements-for-solid-geometry-siggraph-2016-supplemental-zhou-et-al.pdf)
uses both pairwise Booleans and modified copies of a model. Here
we report translated copies separately to isolate the effect of
near-coincident surfaces.

The [prepared checksums](../tools/boolean_corpus/prepared.sha256) pin
the exact triangle meshes used here. Edge lengths are means over
triangle sides at extent 3. The originals retain their own units.
The source archives and generated OFF files live under the ignored
`prior_art/boolean-corpus/` directory. Only the modified Utah Teapot
is included as geometry in Git.

| Mesh in run order | Source | Vertices | Faces | Mean edge | GPU preparation |
|---|---|---:|---:|---:|---|
| Bunny | Stanford | 452 | 900 | 0.269 | Solid |
| Teapot | Utah | 625 | 1,250 | 0.229 | Solid |
| Spot | Crane | 452 | 900 | 0.234 | Solid |
| Bob | Crane | 450 | 900 | 0.222 | Solid |
| Blub | Crane | 452 | 900 | 0.177 | Solid |
| Oloid | Crane | 258 | 512 | 1.162 | Capture failed |
| Cable guide | Thingi10K 63769, watsdesign | 140 | 284 | 0.604 | Solid |
| Pin holder | Thingi10K 69883, chris | 497 | 1,010 | 0.224 | Solid |
| Roller | Thingi10K 69917, chris | 188 | 376 | 1.487 | Solid |
| Planet gear | Thingi10K 70561, aubenc | 526 | 1,052 | 0.703 | Capture failed |
| Fan grille | Thingi10K 1621241, jridley | 492 | 1,044 | 0.267 | Solid |
| Spacer | Thingi10K 1716285, tomburtonwood | 72 | 144 | 0.479 | Solid |

[Stanford University Computer Graphics Laboratory](https://graphics.stanford.edu/data/3Dscanrep/)
provides Greg Turk and Marc Levoy's Stanford Bunny for research
with acknowledgement. Commercial use requires permission. Both
download and inclusion in the test are opt-in. The original
`bun_zipper.ply` has 35,947 vertex records and 69,451 faces.
After removing unreferenced vertices, 34,834 remained. We filled
the five open boundaries to obtain 69,664 triangles before reduction.
The three smaller reconstructions in the archive had non-manifold
edges. The raw scan and its reduced derivative stay out of Git.

[Modified Utah Teapot](../tools/boolean_corpus/utah-teapot.off)
originated at the [University of Utah](https://graphics.cs.utah.edu/teapot/).
The university permits all uses including commercial use. This is
Cem Yuksel's 2026 version of Martin Newell's historic model. We
used the official triangle generator at resolution 3 with interior,
lid, handle, spout, symmetric triangulation and z up. We kept positions
and faces at the exporter's seven significant digits and merged four
duplicate positions at the spout. The body and lid are separate closed
components. Resolution 2 had self-intersections. The committed OFF
file has SHA-256 `ce1098928ae1c7a704ee0b8c4c5bfb2aeb630c362d05ffca4d133c0450eea9e8`.

[Keenan Crane's repository](https://www.cs.cmu.edu/~kmcrane/Projects/ModelRepository/index.html)
dedicates the four selected models to the public domain under CC0.
We used the triangulated versions of Spot, Bob and Blub, reduced
from 5,856, 10,688 and 14,208 triangles. Oloid uses the supplied
`oloid256_tri.obj`.

[Thingi10K](https://huggingface.co/datasets/Thingi10K/Thingi10K)
by Qingnan Zhou and Alec Jacobson has per-model terms. All six
selected [file IDs in the metadata](https://huggingface.co/datasets/Thingi10K/Thingi10K/blob/2d5d3b2f3cd3711028ad75b12788c13b25559ec6/metadata/input_summary.csv)
carry the Creative Commons public domain dedication. We indexed
identical positions in each ASCII STL without simplifying the parts.

### Checks

The offline [CGAL tool](../tools/boolean_corpus/reduce.cpp)
validates closed, oriented, manifold geometry bounding a volume
without self-intersections. Reductions use edge collapse with the
[default Lindstrom–Turk policies](https://doc.cgal.org/latest/Surface_mesh_simplification/)
and a bounded normal change filter.
It rechecks the result after simplification. All 12 passed.

We round centered vertices and translations separately on the
same binary grid. [CGAL documents](https://www.cgal.org/2025/06/13/autorefine-and-snap/)
how rounding can introduce new intersections. In the first CPU check,
rounding after translation invalidated nine small gear placements.
The final inputs
use exact translations in `f32` and an exact power-of-two change
in scale. A one-off CGAL check outside the test harness passed all
431 distinct placed operands. The [integer triangle test](../tests/support/sat.rs)
checks the actual inputs and all published outputs for unexpected
contacts. A pass establishes the checks on these meshes, without
proving the result represents the intended volume in every case.

The [GPU area test](../shaders/workgroup/triangle.wesl) requires
twice the area divided by the longest squared edge to exceed 1/4096.
Twenty-four Oloid triangles and 86 gear triangles failed that test.
The GPU rejected those inputs before attempting the Boolean. We
kept both models in the corpus and counted all affected placements
as input refusals.

### Placement and readback

We evaluate A minus B once per placement with A earlier in the
table. The principal axis cycles through x, y and z. Normalize
each model uniformly by its own longest bounding box extent. At
extent 3, center A at (12, 12, 12). Translate B from that center
by (0.47, 0.043, −0.029) times the half-sum of the operands' widths
in each axis, cyclically rotating the coefficients. Round positions
relative to the center and translations to multiples of 2⁻²⁰
independently. At extent 1.5, halve the whole arrangement. The
separate copy cases instead shift B by (0.037, 0.031, 0.019) on
the same grid. No rotation or mesh-specific alignment is applied.

An exhaustive CPU count of triangle box overlaps sizes the GPU
candidate buffer for each batch. The GPU discovers its own list.
The CPU also counts actual triangle contacts and components of the
bipartite graph joining contacting source faces (`strips`). These
numbers stay in the CSV even for rejected inputs. For eligible
pairs the GPU matched both counts of box overlaps and contacts.
Each output reserves the input face count of the largest pair
in the batch plus 1,400 faces. No output exhausted that capacity.

The `cut` column records the first cut status. `first_split` includes
subdivision and verification. `retry_cut` records the second cut
status. A masked cut reports `Resource`. A `NoPair` output supplies
no mesh. The final column is a separate direct Boolean on the same
captures without matching. On real inputs, output status, split
status, reported fault, triangle indices and position bits agreed
with that reference. The earlier [synthetic comparison](boolean_shared.md)
covers different schedules when there is a weld to verify.

## Reproduce

Run from the project root. The offline step needs Python 3.10+,
curl, CGAL 6.1.1, Boost, GMP and MPFR. These were the commands on
Apple silicon. No new Cargo dependencies are required.

```sh
mkdir -p target
clang++ -O1 -std=c++20 -ffp-contract=off -fno-fast-math \
  -I/opt/homebrew/include -I/opt/homebrew/include/eigen3 -L/opt/homebrew/lib \
  tools/boolean_corpus/reduce.cpp -lmpfr -lgmp -o target/boolean-reduce
python3 tools/boolean_corpus/prepare.py target/boolean-reduce
export MOPMESH_CORPUS=prior_art/boolean-corpus
```

This prepares 11 models by default. For the research run above,
include Stanford's Bunny explicitly before testing.

```sh
python3 tools/boolean_corpus/prepare.py target/boolean-reduce --stanford-research
export MOPMESH_STANFORD_RESEARCH=1
```

The CPU check is available independently. The second test requires
Metal. The [report script](../tools/boolean_corpus/report.py) checks
the fixture fingerprints, controls, test completion and placement
matrix before emitting the CSV. It expects 818 rows with the Bunny
and 684 without, including controls.

```sh
cargo test --locked --release --features workgroup-bench --test flat_cuts -- \
  --ignored --nocapture --test-threads=1 seam::batch::corpus::cpu_inputs
cargo test --locked --release --features workgroup-bench --test flat_cuts -- \
  --ignored --nocapture --test-threads=1 seam::batch::corpus::real_meshes > corpus.log 2>&1
python3 tools/boolean_corpus/report.py corpus.log > corpus.csv
```

Fixture preparation checks SHA-256 on the original files and
the resulting OFFs. A different simplification build can produce
different meshes. Keep those results separate from this study.
