# Phase 3.7. Boolean effort, geometric tolerance and optional validation

**BLUF.** Use the [direct Boolean API](mesh_booleans.md) for checked
solids or a preview that can be validated later. Keep the checked
compact path as the default. See [measurements](boolean_effort.md),
[sliver analysis](boolean_slivers.md) and
[the roadmap](../ROADMAP.md#phase-37-boolean-effort-and-optional-validation).

## What shipped

| Caller need | Decision |
|---|---|
| Show indexed geometry | `pair.preview(...)` stops before output topology and solid checks. Only `Indexed` rows can be displayed. Gate both XOR slots together. |
| Publish a checked result | `pair.select(...)` remains the default. For an existing candidate use `candidate.validate()` without repeating construction. Check for `Valid`. |
| Avoid repeated contact tests | `Runtime::with_contact_reuse` runs the scan and reuses proved pairs on the same immutable operand. It still checks every changed and cross-operand pair. |
| Keep a tiny intermediate triangle | Use `corefine_for_selection` with compact or wide rows. Require positive stored orientation on every child and the original quality policy on the published surface. |
| Permit motion | `preview_with_cleanup` and `select_with_cleanup` accept explicit mesh-unit limits. Preserve protected attributes and review changed features. |

The proposed numerical levels below became independent choices.
The most aggressive path lost existing results. A single quality
slider would also conflate drift with the cost of validation. Of 134
real differences, current compact checks accepted 51. Applying triangle
quality to the selected output raised this to 66 in compact storage
and 74 with wide storage. A separate limit of 1/256 at extent 3
raised the wide count to 92. The distance was chosen on this corpus.
Treat it as an experiment, never a universal tolerance.

The test harness reports detailed geometry diagnostics. The public
candidate supports complete validation. A public menu of individual
diagnostics, chains of unchecked previews, device-wide scheduling
and a general surface error guarantee remain outside this release.
The independent distance check covers a single tested cleanup step.
No broader Boolean fidelity claim follows from it.

## Original design and research questions

The remaining sections preserve the initial hypotheses. The illustrative
names, ordinal levels and diagnostic API below describe the proposal.
Use the shipped names above for implementation. All routes use direct
triangle mesh Booleans, one workgroup per job per stage and
[strict Metal math](numerical_contract.md) with fast math disabled.
Start with two checked, immutable input solids in the same coordinate
frame.

## What should a good f32 Boolean deliver?

Even if the input positions are exactly representable in `f32`, the
intersection of an edge and a triangle may fall between representable
points. Exact predicates can tell us which edges cross. Storing the
result still requires a rounding decision. If two distinct intersections
round to the same point, additional digits in the intermediate calculation
alone cannot keep them distinct in the output.

Evaluate the stored mesh on four separate questions.

| Property | What to check |
|---|---|
| Topology | Boundaries, manifold edges and vertex fans, consistent winding, component count and genus |
| Geometric validity | Nonzero area, orientation, no unintended contact or self-intersection, correct solid nesting |
| Fidelity | Does the mesh enclose the intended Boolean region within the requested error? Which thin features, gaps or components changed? |
| Numerical quality | Shortest edge, shortest altitude relative to longest edge, bad triangle count and suitability for the next operation |

A watertight mesh can enclose the wrong region. A skinny triangle can
belong to a perfectly embedded surface. A mesh that looks fine on screen
can still be a poor operand for a second cut. Report these separately.

## Three caller decisions

1. **Effort, 0–3.** How much work should construction spend on local
   repairs, intermediate checks and retries?
2. **Tolerance, in mesh units.** How much deliberate geometric change
   may construction introduce? Zero preserves the input and intersection
   constraints subject to ordinary representation error.
3. **Validation.** Which properties should be checked on the actual
   output, and when? A user can skip this for display, request specific
   diagnostics, or require a checked solid.

Effort does not encode a probability of success. A higher level can
return fewer meshes by catching a defect earlier. A lower level must
never silently increase the caller's tolerance. Validation examines
the geometry it receives and never changes it.

### Proposed effort presets

| Level | Construction and repair | Intermediate geometric checks | Starting use case |
|---|---|---|---|
| **0 Fast** | Keep the first usable triangulation. Try a preview path that accepts thin, positively oriented children. No discretionary repairs or retries. | Build the links needed for classification. Omit independent fragment contact predicates where safe to do so. | Interactive preview |
| **1 Standard** | Add inexpensive local diagonal flips and seam consistency checks. | Check cross-operand pairs and every pair involving a changed face. Reuse certified unchanged pairs where eligible. | Procedural rendering |
| **2 Robust** | Use the current strict triangle quality policy and constrained local repair. | Preserve the current full fragment checks as the reference. | Existing direct Boolean workflows |
| **3 Thorough** | Add bounded recovery for difficult faces, beginning with selective wider splitting when storage permits. | Recheck every changed region and retain the full reference checks. | Maximize validated yield under a stated work and storage budget |

Keep the presets provisional until measured. The compatibility baseline
is level 2 with zero deliberate drift, compact rows and full final
validation. Existing callers can already choose [split width](boolean_width.md)
and [verification traversal](boolean_adaptive.md) independently. Keep
those choices available. Report the effective policy, capacity and any
retry. Do not silently allocate wide storage for a compact request.

### What can actually be skipped?

The [fragment verifier](../shaders/workgroup/verify_split.wesl) currently
does two jobs. It constructs directed neighbor links and coincident
twins, and it checks for unwanted geometric contact. The
[classifier](classification.md) needs the links and consistent cut
barriers to determine which regions belong to each solid. Simply
removing the verification dispatch would break classification.

| Post-split work | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| Two unchanged faces from the same certified input | Skip | Reuse if proved | Check | Check |
| Changed against unchanged, or two changed faces | Skip | Check | Check | Check |
| Opposite operands, including apparently unchanged faces | Skip | Check | Check | Check |
| Keys, edge direction, required links, twins, cut consistency and classification | Keep | Keep | Keep | Keep |

The first three rows refer only to independent **post-split** contact
tests. Every level still discovers intersections and performs the
predicates needed to construct the result. Keep finite coordinates,
valid indices and counts, supported arithmetic ranges, buffer bounds,
epoch checks, complete writes and work limits. Refuse ambiguous
classification, collapsed or reversed children and unresolved required
links. Never drop a difficult triangle merely to finish a job.

### Tolerance and representability

For the first comparison, disable deliberate motion. Then sweep
tolerance independently at fixed effort. Record coordinate magnitudes,
local `f32` spacing, mesh scale and the smallest relevant feature. Include
translated and scaled versions of the same inputs. Report when a user
budget falls below resolvable spacing. Never round that budget up
without the caller's knowledge.

Try early snapping, merging close vertices, collapsing short edges and
replacing a narrow seam. Preserve protected creases, material groups,
UV seams, normal discontinuities, corner donors and cavity winding.
Charge cumulative motion against immutable originals, even across
rounds. Removing a feature or bridging a gap changes topology and
requires an explicit policy. A distance budget alone cannot tell a
decorative groove from a functional through-hole.

Measure displacement at donors and surface deviation in both directions.
A vertex travel cap alone cannot bound a new triangle's interior or
the surface removed by a collapse. Label sampled estimates as estimates.
Only advertise a surface error guarantee when the entire affected
surface has a conservative bound. Report fidelity separately from a
solid certificate.

## Optional output validation

Split the proposed interface at the point where indexed positions,
triangles and provenance are available. Let a preview stop there before
manifold construction and final solid checks. A caller that needs
connectivity can build it explicitly. Preserve the existing checked
path as a convenience that performs all required steps.

```rust,ignore
// Proposed API sketch. Record GPU work without intermediate host readback.
let options = BooleanOptions {
    effort: BooleanEffort::Fast,
    tolerance: 0.0,
};
let candidate = pair.construct(BooleanOp::Difference, options, &mut encoder)?;

// Optional, on the very same indexed buffers.
let diagnostics = candidate.validate(Checks::Topology, &mut encoder)?;
let solid = candidate.prepare_solid(&mut encoder)?;
```

Here `pair` denotes the prepared operands **before** the split. Effort
must be available before choosing the splitter and verifier. Retain a
shared subdivision and classification across union, intersection and
both differences when the construction policy permits it. If an
operation-specific seam gives a material improvement, measure the cost
of losing reuse and bind its result to that operation.

Use distinct Rust handles and matching WESL report states.

- **Candidate** exposes complete indexed triangles and positions for
  display or inspection. These may have holes or self-intersections.
  Never label them `BooleanStatus::Valid` based on construction alone.
- **Diagnostics** record passed, failed, unresolved and unrequested
  checks separately. Allow topology, orientation, self-contact and
  triangle quality reports. Include the first witness and the affected
  face IDs where available. Check prerequisites or report them missing.
- **Certified solid** requires the existing complete solid checks on
  the same immutable buffers and generation. Editing or recapturing
  invalidates the certificate. A successful solid check alone cannot
  establish that the chosen Boolean operation was correct.
- **Refusal** exposes no partial or stale output. Distinguish it from
  a legitimate empty Boolean. A failed optional check may leave the
  original candidate available for inspection, without granting it
  any new capabilities.

Keep unchecked candidates out of APIs requiring a prepared solid.
For [repeated cuts](repeated_booleans.md), compare validation after
every step with reusing a current certificate. A deferred-validation
chain is a separate experiment. First identify the invariants needed
by the next cut and measure error accumulation against the checked
chain. Keep the last certified state for restart. A final check cannot
recover geometry silently lost in an earlier operation.

## Experiments and delivery order

### 3.7a. Measure the fastest usable candidate

Start with the [134 intersecting placements](boolean_corpus.md#checks)
from ten GPU-accepted models. Keep input refusals and noncontact controls
separate. The [compact baseline](boolean_diagonals.md) produced 51
validated differences, 59 first precision refusals and 24 first width
refusals. All 59 first failed on thin children. Seventeen also had an
overfull face. The [wider policies](boolean_width.md#measurements)
recovered five more differences. Treat capacity and precision as
separate causes.

Run an aggressive level 0 trial first, then isolate the contributions
on identical placements. Change one item at a time and measure the
combined path as well.

1. Stop after indexing. Retain all existing intermediate checks.
2. Keep connectivity construction while skipping independent fragment
   contact tests. Audit the resulting links and classifications.
3. Measure greedy repair on and off, recording both work saved and
   new failures.
4. Sweep the relative altitude cutoff below the current
   [1/4096](../shaders/workgroup/triangle.wesl) in an isolated candidate
   path. Check the sign of the stored triangle independently. Audit
   every later use of its frame, barycentric weights and normals.
   Do not weaken the shared triangle predicate globally.
5. Repeat with wide capacity to expose failures hidden by an earlier
   refusal. Keep the coordinate frame, cuts and operation fixed.

There is substantial work worth measuring. In the [historical dense
pocket run](fragment_hybrid_timings.csv), fragment verification took
about 270 ms and final checks 222 ms of 639 ms wall time. An earlier
[isolated replay](fragment_verification.md) measured 15 ms for boxes
and links versus 104 ms for full verification on a 64-sided bore.
These runs used different schedules. Re-measure against current
production. Treat a 2–3× preview speedup as a hypothesis.

### 3.7b. Validate every candidate outside the construction timer

Run the ordinary solid checks and an independent audit on **every**
candidate, including previews. An audit that shares the strict altitude
cutoff cannot tell us whether rejected skinny triangles are geometrically
valid. Use independent topology and exact orientation/contact checks
on the stored `f32` coordinates, including adjacent-face overlap.
Use analytic volumes and independent inside/outside probes or reference
Booleans to detect a plausible closed mesh enclosing the wrong region.
Record inconclusive results explicitly. CPU reference work belongs in
the test harness only.

The [measured curve](boolean_effort.md#where-the-time-goes) compares
variants on common jobs and includes the cost of refusals. It replaces
the initial four-level table. The [operation matrix](boolean_slivers.md#outcomes)
separates indexed results from certified selections. Sample agreement
is weaker than a guarantee over the whole Boolean region.

Show success per attempted job and defect rates per returned candidate.
Separate legitimate empty outputs. Count all faults per job as well as
the first refusal. Report time to a validated result including optional
checks, failed attempts and retries, alongside time to first display.
Measure GPU stages, wall time, preparation, readback and storage
separately. Rotate execution order after warmup. Test singleton pairs,
mixed batches, repeated operations and adversarial inputs. Include
nearly coplanar cuts, slivers, narrow cavities, protected seams and
known collision cases. Preserve reproducible fixtures and raw results.

### 3.7c. Revisit unchanged-face contact reuse first

The [historical experiment](boolean_verification.md#what-prepared-geometry-can-save)
saved about 19% wall time on disjoint inputs, 11–12% on a local edit
and 4% on a 64-sided bore. It predates today's one-test-per-pair
verifier. Compare against the current scan and adaptive traversal with
the cost of establishing identity included.

Prove both faces came from the same certified operand and snapshot.
Compare source IDs, ordered position bits, incidence, cut flags and
opposite keys against immutable source rows. An epoch or producer
stamp alone is insufficient. Test stale, truncated and mismatched
buffers and compare input BVH traversal against exhaustive contacts.
If proof is unavailable, perform the ordinary test. Geometric tolerance
does not authorize inheriting a certificate for moved geometry.

### 3.7d. Revisit the remaining experiments under explicit drift

| Experiment | Decision and next test |
|---|---|
| [Shared partial welding](boolean_shared.md) | Synthetic all-partial batches saved about 16–20%. One collision added 28–42%. No real placement reached partial verification. First improve proposal coverage, then measure preview and certified costs separately, including collision retries. |
| [Adaptive boundary growth](boolean_boundary.md) | Growth cleared 63 pinched boundaries. No measurable pair of surviving rims fit the combined 0.20 travel budget. Try narrower bands, inserted counterparts, local simplification and operation-specific removal. Measure missing features as well as gap closure. |
| [Zippering and curve matching](boolean_whole.md) | Compare moving and remeshing a local boundary against the current independent matcher at equal tolerance. Allow bridging only when explicitly permitted. Measure normal changes, distortion and cost across four selections. |
| [Whole-face retriangulation](boolean_retile.md) | Seven repaired faces recovered no complete jobs. Keep the search as a diagnostic. Reconsider it if changed point sets or quality policies yield additional valid operations. |

### 3.7e. Decide what to ship

Keep only presets with a measurable benefit on representative workloads.
Require regression parity for the existing checked API, including stale
inputs, refusals, attributes and empty results. Demonstrate that no
unchecked result can acquire a solid certificate through reuse, skipped
work or failed validation. Publish the measured tradeoffs and examples
for Rust and WESL. Carry the cost of required checks and recapture into
Checkpoint B alongside preview throughput.
