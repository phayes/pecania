# Phase 1 plan: the workgroup-tier flip kernel

Status: agreed on 8 December 2026, with its forks decided. Tasks P1.0 to
P1.6 were built the same day. The P1.7 benchmark gate ran on 9 December
2026; the owner accepted the library kernel's cost against variant A the
same day, and its other questions await the owner. P1.8, retiring the
spike, was done on 9 December 2026. See
[what turned out differently](#what-turned-out-differently). This is the
detailed plan for Phase 1 of the [refactor plan](refactor_plan.md), which
turns the spike's variant A into supported library code, for edge flips only.

Codex was consulted on every design question below. Where this plan differs
from its advice, the difference is marked. Some of Codex's answer was cut
short in transit (the end of its proposed call sequence and of its
resumption design), so the call sequence in this plan is written here and
has not been reviewed by Codex.

## Bottom line

- **New modules.** A public, binding-free WESL module group for the flat
  mesh: the layout and its accessors, the edge quad and existing-edge check,
  a single flip, selection, and the batch functions a caller's kernel calls
  around its own rule. A crate-private CPU builder, validator, CPU model of
  selection and test harness in Rust. The legacy patch code is not touched.
- **Three storage buffers, owned by the caller.** One packed `array<u32>`
  holds every mesh's descriptor and relations. One `array<atomic<u32>>`
  holds vertex claims and "taken" bits. One `array<u32>` holds candidates
  and per-edge statuses. That leaves five of WebGPU's default eight for the
  caller's positions and attributes. The spike used all eight.
- **One-word bids with no size limit from the bid.** A bid is a bijective
  hash of the edge index and a seed, so every bid is distinct without
  spending bits on the index or the round. Claims are cleared each round and
  "taken" moves to a separate bitset. This removes the spike's limits of
  65,535 edges and 61 rounds, at the cost of one more barrier and a clear
  pass per round.
- **The caller's kernel drives the batch.** WGSL has no function pointers,
  so the caller writes the entry point: begin, offer each edge to its own
  rule, select, apply, end. The library functions that contain barriers are
  called by every lane from uniform control flow.
- **A simple retry contract first.** A dispatch applies what it selected and
  reports the undecided requests as "retry"; the next dispatch offers again.
  Nothing persists between dispatches except the mesh. Codex recommended a
  heavier design that freezes selection and persists cursors; this plan
  defers that as a later increment (see [forks](#forks-for-the-owner)).
- **Caller priorities are not in Phase 1.** They need a second claim word
  and another barrier; they become a measured option later.
- **One benchmark gate, run when the owner says.** Every "measure it" item
  is collected into a single run on AC power, placed before the API is
  treated as settled.
- **The done criterion changes.** "Within noise of the spike's variant A"
  may not survive the extra barrier and clear pass. The plan replaces it
  with a measured comparison and a stated tolerance the owner agrees to.

## Forks for the owner

All four were decided by the owner on 8 December 2026: storage scratch,
simple retry, c to d endpoint order together with the contract in
[what a flip does to caller data](#what-a-flip-does-to-caller-data), the
rename, and an in-repository consumer kernel.

1. **Scratch placement.** *Decided: storage for claims and candidates.*
   This goes against the original preference for hot scratch in workgroup
   memory. At 4,225 vertices, one claim word per vertex plus taken bits is
   about 17 KB; the spike's candidate list for a 12,416-edge mesh is about
   248 KB, far over a 32 KB budget. Storage does not tie mesh size to
   workgroup memory. Workgroup memory keeps only counters and small shared
   state. A workgroup-memory claim table for small meshes stays a
   measurement in the benchmark gate, and would be a separate pipeline
   specialisation if it wins, because a shader that declares a large
   workgroup array pays for it even when it does not use it.
2. **How much of step 1.6 (bounded, resumable batches) is in Phase 1.**
   - *Decided, simple:* a dispatch runs up to a round budget, applies
     what it selected, and marks undecided requests "retry". The caller
     dispatches again and the rule is asked again. No state persists. This
     is the contract the legacy `FLIP_RETRY` status already has, and the
     spike's shape.
   - *Codex's recommendation, heavier:* freeze the topology until the whole
     batch is selected, and persist candidates, stages, taken bits, cursors
     and a revision between dispatches, with every scan windowed. Its
     advantage is that splitting a batch over dispatches cannot change the
     result. Its cost is a state machine in the caller's kernel, retained
     scratch, and delayed visible edits.
   - With the simple contract, long scans inside one dispatch are still
     unbounded for a very large mesh. That is acceptable in Phase 1 because
     large meshes are what the device tier is for; windowing can be added
     later without changing the simple contract's results.
3. **Endpoint order after a flip.** The legacy `Flipped` status promises
   the flipped edge's endpoints in ascending order. The spike stores the new
   edge as c to d, whatever their order. *Decided: c to d, documented.*
   It needs no swap of the edge's orientation, face slots and reversal bits,
   and no compatibility with the legacy promise has been asked for.
4. **Two housekeeping items.**
   - Rename the legacy `compute_pipeline` helper so the short name is not
     the one that turns workgroup zero-fill off. *Decided: yes, as the
     first commit of Phase 1.* It is a mechanical rename across frozen
     legacy call sites with no behaviour change.
   - Step 1.9, the downstream linking test. Packaging was deferred.
     *Decided: keep a small in-repository consumer kernel with its own
     bindings (it is the only test of the "part of a larger pipeline" goal),
     and leave the packaging questions deferred.*

Taken as recommendations unless the owner objects: packing into one
topology buffer, one-word bijective bids, five-word candidates, and the
two-fan existing-edge check. Each is checked at the benchmark gate.

## Design

### Buffers and layout

The caller binds three storage buffers wherever it likes and passes
pointers. Every library function takes each buffer at most once, because
WGSL forbids passing one buffer to two pointer parameters when one is
written.

```wgsl
alias MeshWords   = ptr<storage, array<u32>, read_write>;
alias ClaimWords  = ptr<storage, array<atomic<u32>>, read_write>;
alias EditWords   = ptr<storage, array<u32>, read_write>;
```

The mesh buffer, in `u32` words:

```text
Header, 8 words:      magic, layout version, total words, mesh count,
                      descriptor base, descriptor stride, 2 reserved
Descriptor, 16 words: EV offset, FE offset, EF offset,
                      vertex count, edge count, face count,
                      vertex capacity, edge capacity, face capacity,
                      vertex / edge / face attribute base,
                      revision, 3 reserved
EV: 2 words per edge capacity     (the edge's two vertices)
FE: 3 words per face capacity     (edge << 1 | reversed, in winding order)
EF: 2 words per edge capacity     (forward face, reversed face, or INVALID)
```

- The relation encoding and mesh-local IDs are the spike's, unchanged.
- Counts and capacities are separate from the start, so Phase 2's growth
  does not change the layout. Phase 1 never changes a count. Capacity is
  never an iteration bound.
- Attribute bases are element indices into the caller's own arrays.
- Codex proposed 24 words with live-mask offsets and slot ends for holes.
  This plan keeps 16 with reserved words and leaves holes to Phase 2.8,
  where retirement of IDs is designed. The layout version covers a change.
- The claims buffer holds, per mesh, one word per vertex capacity, then one
  bit per vertex capacity rounded up to whole words. The edit buffer holds,
  per mesh, a small result block, five words per candidate and one status
  word per edge. A sizing function in Rust and in WESL reports the totals.

Read-only accessors for query kernels are Phase 2. A pointer to a read-only
buffer and a pointer to a writable one are different types and WESL has no
generics. Codex suggested one alias switched by a compile flag; a package
cannot set flags for its consumers, so that is noted, not settled. Until
then a query kernel may bind the mesh buffer writable.

### Quad, existing-edge check and flip

- `quad_of` as in the spike, but a face that does not hold the edge is
  reported as invalid topology instead of defaulting to slot 0.
- The existing-edge check walks the fan around c looking for d and the fan
  around d looking for c, one step each in turn. It answers "joined" as soon
  as either finds the other, and "not joined" as soon as either fan is
  walked completely, so the cost follows the smaller fan. An open fan is
  walked in both directions from its start. If neither answer comes within
  a step limit it returns "limit hit", and the request gets its own status.
  The spike walked one fan and silently blocked the flip at 4,096 steps.
- Many lanes may run the check at once: nothing writes the relations until
  every lane has finished selecting.
- `flip_quad` rewrites the same 12 words as the spike, through the one mesh
  pointer, and returns a `FlipDelta` by value. This is step 1.10's hook for
  attributes; the next section says what it holds and why.

### What a flip does to caller data

Agreed with fork 3. The library never reads or writes the
caller's attribute arrays in Phase 1. It tells the caller's kernel exactly
what changed, and the caller's own code runs at a defined point, in the
same way the caller's rule does.

What a flip of edge a-b, with faces a-b-c and b-a-d, changes:

| Element | ID | What changes |
|---|---|---|
| The edge | kept | It joined a and b; it now joins c and d, stored c to d. A value keyed by this ID describes a different edge afterwards. A signed or directed value has no natural carry-over. |
| The two faces | kept | a-b-c becomes a-d-c and b-a-d becomes d-b-c. Each new face covers part of both old ones. Values per face corner move: corner slots are rewritten. |
| The four outer edges | kept | Endpoints and direction unchanged. Edges c-a and d-b stay in the same face; edges b-c and a-d each move to the other face of the pair. All four have a new opposite corner on the flipped side, so values such as a dihedral angle or cotangent weight change. |
| The four vertices | kept | Positions untouched. a and b each lose one edge and c and d each gain one, so values derived from the fan (valence, normals, area weights) change at all four. |

`FlipDelta` therefore holds: the edge; its old endpoints (a, b) and new
endpoints (c, d) in stored order; the two faces, each with its old and new
corner order, so a per-corner value can be moved slot by slot; and the four
outer edges with the face each now belongs to.

When the caller's code runs:

1. *Before the write*, the caller may read old values for a selected flip
   (`flip_selected` gives the quad). Old values cannot be recovered after.
2. `flip_apply_one` rewrites the relations and returns the `FlipDelta`.
3. *After the write*, the caller writes new values.

What the caller may write without atomics: any value of the flip's own
edge, two faces, four outer edges and four vertices. Selected flips share
no vertex, so no two of them share any of those elements. Anything further
out (a neighbouring face's derived value, a per-mesh total, dirty bits that
share a word) needs atomics or a later pass.

The stored direction, c to d, is reported in the delta and can be read back
from the mesh, so a caller with directed edge values can apply its own sign
convention. Ascending order would make the direction independent of the
mesh's history, but would not remove the need for the caller's code, since
the edge is a different edge either way.

Phase 2.2 builds on this: ready-made policies (reset, copy from one side,
average, recompute from positions) as library helpers called from the same
two points, and the same contract for splits and insertions, which create
elements instead of only rewriting them.

### Selection

Per round, for the pending candidates of one mesh:

1. Clear the claim word of every vertex. `storageBarrier()`.
2. A candidate with a taken corner becomes "lost claim". Every other
   pending candidate raises the claim at its four corners to its bid with
   `atomicMax`. `storageBarrier()`.
3. A candidate whose bid equals the claim at all four corners runs the
   existing-edge check. Joined: rejected, taking nothing. Limit hit:
   rejected with that status. Otherwise selected, and it sets its four taken
   bits with atomic bit operations. `storageBarrier()`, then the undecided
   count is read with `workgroupUniformLoad` to decide on another round.

- The bid is `lowbias32(edge ^ seed)`, Nibe's `hash::integer` function,
  which is a permutation of the 32-bit values. Distinct edges get distinct
  bids. No value is reserved: an empty claim of zero is never read as an
  owner, only compared with a real candidate's bid.
- A request list must not name an edge twice; Phase 1 offers every edge
  once, so this holds by construction.
- Progress: the highest bid among the pending candidates holds all its
  corners, so each round decides at least one candidate.
- What can be promised: for the same topology, IDs, rule results and seed,
  the selected set is the same at any lane count and in any candidate
  order. It is not promised across a renumbering of edges.
- Step 3 must not let one lane's newly set taken bits change another lane's
  decision in the same round. Taken bits are read only in step 2.
- Clearing all vertices each round is the starting point. Clearing only the
  corners of pending candidates is the alternative for sparse late rounds,
  decided at the benchmark gate.

### The caller's kernel

The library declares no bindings and no entry point. The small shared state
(candidate count, undecided count, tallies) is a public struct of atomics
that the caller declares once in workgroup memory and passes by pointer.
Nibe already passes pointers to workgroup atomics on this toolchain; the
first task below confirms it for a struct.

```wgsl
var<workgroup> shared: FlipShared;

@compute @workgroup_size(WORKGROUP_SIZE)
fn flip(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let d = mesh_desc(&mesh, group.x);
    let s = flip_scratch(&mesh, group.x);

    flip_begin(&claims, &edits, d, s, &shared, ctx);        // barriers inside
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        let offer = flip_offer(&mesh, d, e);
        flip_request(&edits, s, offer, offer.ok && my_rule(offer), &shared);
    }
    flip_select(&mesh, &claims, &edits, d, s, params.rounds, params.seed,
                &shared, ctx);                              // barriers inside
    flip_apply(&mesh, &edits, d, s, &shared, ctx);          // barriers inside
    flip_end(&edits, s, &shared, ctx);
}
```

- `flip_begin`, `flip_select`, `flip_apply` and `flip_end` contain barriers.
  Every lane must call them, in uniform control flow, in this order.
  `flip_offer` and `flip_request` are per lane and contain none.
- A caller that updates attributes replaces `flip_apply` with its own loop
  over `flip_selected` and `flip_apply_one`, which returns the `FlipDelta`,
  followed by `flip_applied`, which holds the barrier.
- A settle inside one dispatch wraps the body in a loop with a uniform
  bound. The barrier after apply already separates it from the next offer.
- An explicit list of requested edges is the caller's rule reading its own
  buffer. Phase 1 has no separate request-list mode.
- The crate keeps one runtime kernel of this shape with the Delaunay rule
  and an all-edges rule, for the host harness and the benchmark.

### Statuses and results

One status per edge, written by the batch: not requested, flipped, boundary,
degenerate (the two faces do not form a four-sided region), joined (the new
edge already exists), lost claim (a selected flip uses one of its corners),
retry (undecided when the rounds ran out), fan limit hit, and invalid
topology. "Not interior" and "out of capacity" do not exist in this tier.

One result block per mesh: requested, flipped, retry, rejected by each
cause, rounds run, and whether a limit was hit. A batch in which the rule
requested nothing is converged. A batch that flipped anything is not, even
with no retries, because the rule has not seen the new mesh.

## Tasks

Each task ends with its tests passing and a small commit. Function-level
tests are niffer tests under `tests/niffer/`, run at lane counts 1, 3, 64,
128 and 256; whole-batch tests are Rust host tests against the CPU model.

**P1.0 Preliminaries.**
- The `compute_pipeline` rename, if agreed (fork 4).
- A niffer test that passes a pointer to a workgroup struct of atomics into
  a function. If it fails on Metal, the shared state becomes workgroup
  variables declared by the library module, and the plan says so before
  anything depends on it.

**P1.1 Layout, builder and validator.** (Refactor steps 1.1 and part of 1.8.)
- WESL: header and descriptor decoding, the three relation accessors, the
  sizing function. Niffer tests on literal buffers.
- Rust, crate-private: a builder that writes the packed layout from
  positions and triangles for a batch of meshes, checking ranges, overlap
  and manifold vertex fans; the spike's validator promoted to test support,
  with its fault-injection test kept.

**P1.2 Quad, existing-edge check, single flip.** (Steps 1.2 and 1.10.)
- Niffer tests: quad extraction; one flip compared word for word with a
  literal expected buffer; closed and open fans, uneven fan sizes, an
  existing c-d edge, completion exactly at the limit, limit hit.

**P1.3 Selection.** (Step 1.3.)
- Niffer tests on fixed footprints: conflicts, a joined candidate releasing
  its corners to others, taken bits sharing a word, the zero and maximum
  bid, scratch that starts dirty.
- Rust: a CPU model that selects over the conflict graph in bid order, and
  a test that the GPU's selected set equals it at 128 and 256 lanes.

**P1.4 The batch functions and the runtime kernel.** (Steps 1.4, 1.5, 1.7.)
- `flip_begin` to `flip_end`, statuses and the result block, on Nibe's
  `WorkgroupContext`, `WORKGROUP_SIZE` and hash. Workgroup zero-fill stays
  on for these pipelines.
- Rust host tests: mixed batches of meshes of different sizes, an empty
  mesh, a mesh with more than 65,535 edges, a high-valence vertex; every
  batch checked by the validator and against the CPU model; neighbouring
  meshes' words and padding unchanged.

**P1.5 Bounded rounds, retry and settle.** (Step 1.6, simple contract.)
- Round budget, retry status, convergence reporting, the in-dispatch settle
  loop, and a pre-recorded sequence of dispatches that becomes a no-op once
  a mesh has converged.
- Tests: a budget of one round still settles over repeated dispatches to
  the same final mesh as the CPU model's settle; meshes in one batch that
  finish at different times; reused scratch that is not zeroed.
- Tint check of every new kernel, as in step 0.3.

**P1.6 A consumer kernel.** (Step 1.9, as far as fork 4 allows.)
- A kernel under `tests/shaders/` with its own bindings in the same group,
  its own rule reading a caller buffer, and an attribute updated from
  `FlipDelta`. It shows the whole storage-buffer budget in use.

**P1.7 Benchmark gate.** Run on AC power when the owner says. One run
compares, on the spike's inputs:
- the library kernel against the spike's variant A (settle and all-edges);
- packed layout against separate buffers;
- clearing all claims against clearing pending corners only;
- five-word candidates against one-word candidates;
- storage claims against workgroup-memory claims at about 1K, 4K and 7K
  vertices, for one mesh and many.
The public API is treated as settled only after this run. Results go in a
new section of the spike report.
*Done 9 December 2026:* see the spike report's
[Phase 1 benchmark gate](spike_workgroup_mesh.md#phase-1-benchmark-gate-p17),
which ends with the questions the owner has to decide. The API is not yet
treated as settled; that waits for those decisions.

**P1.8 Retire the spike.** (Step 1.11.) Delete the `spike_*` kernels and
their Rust once P1.7 has its comparison. Keep the report, the benchmark
harness and the validator.
- *Done on 9 December 2026.* Deleted: variants A, B and B2 and the pointer
  check (`runtime_shaders/spike_{a,b,b2,flat,pointers}.wesl`,
  `src/gpu/spike_{a,b,pointers}.rs`), their five GPU tests, the spike's
  own mesh layout and variant B's grouping helpers in `spike_mesh.rs`, and
  `spike_export_wgsl`. They are last present at commit `02de2f1`.
- Kept: the benchmark, which now times the legacy baseline, the library
  kernel and its benchmark-only variants; the baseline; the benchmark
  inputs; and the checks, already in `flat/validate.rs`. The file, test and
  setting names still say "spike", so the report's commands for the kept
  rows still run.
- The benchmark-only variants (`flat_bench_*`, `flat_split/`,
  `flat/variants.rs`) stay until a second backend has been measured, since
  two of the gate's open questions depend on them. *Changed on 9 December
  2026:* the owner had them removed at the start of phase 2. They are last
  present at commit `47b749f`; the
  [spike report](spike_workgroup_mesh.md) says how to rerun the gate there.
- `flat_export_wgsl` now also writes the Nibe link kernel, which
  `spike_export_wgsl` used to write.

## What turned out differently

Recorded while building Phase 1 (from 8 December 2026).

- **P1.0.** The workgroup struct of atomics works on this toolchain: a
  niffer test (`tests/niffer/workgroup_pointers.test.wesl`) passes a
  `ptr<workgroup, Struct>` through two function levels, updates members
  atomically, and bounds a loop containing barriers with
  `workgroupUniformLoad` on a member. It passes on Metal at 1, 3, 64, 128
  and 256 lanes, and its exported WGSL passes a local `tint` and Nibe's
  `tools/tint-check`; a copy that reads the member with `atomicLoad` instead
  is rejected by `tint`. The shared state therefore stays a caller-declared
  struct. `shared` is a reserved word in WGSL, so the sample kernel's
  variable cannot have that name.
- **P1.0.** The legacy helper is now `pipeline::compute_pipeline_no_zero_fill`;
  no helper keeps the short name.
- **P1.1. Scratch bases live in the descriptor.** Two of the three reserved
  descriptor words hold `claim_base` and `edit_base`, the word where each
  mesh's scratch starts in the claim and edit buffers. The builder fills
  them as prefix sums of the per-mesh sizes; the kernel reads them with the
  rest of the descriptor, so it needs no separate per-mesh table. Word 15
  stays reserved. The layout check covers these ranges, and the caller's
  vertex, edge and face attribute ranges, for overlap.
- **P1.1. Module and names.** The WESL is `shaders/workgroup/layout.wesl`
  (`mopmesh::workgroup::layout`). The relation-size function takes only edge
  and face capacity, since vertices have no stored relation yet. An
  out-of-range mesh index reads as an empty descriptor rather than
  garbage. `revision` is written by the builder as 0 and never changed by
  Phase 1's functions.
- **P1.1. The Rust side is test-only for now.** The builder, layout check
  and validator are `src/workgroup/harness/` behind `#[cfg(test)]`, like the spike,
  because nothing outside the tests calls them yet; un-gating them is a
  Phase 3 question. The spike's checks moved there and `spike_mesh`
  re-exports them, so the spike tests (its GPU fault-injection test
  included) now run on the promoted validator.
- **P1.2. Quad and check.** `shaders/workgroup/quad.wesl` holds `quad_of`,
  `edge_joined` and `flip_quad`, and the per-edge status codes. `Quad`
  carries `ok` and a `status`: boundary, degenerate, or invalid topology,
  which covers a missing pair of faces, a face out of range, a face that
  does not hold the edge in the direction EF files it under, and repeated or
  out-of-range corners. `edge_joined(mesh, d, q, limit)` answers no, yes,
  limit hit or invalid; `limit` counts steps of each fan, and a fan with
  `k` edges, closed or open, finishes in exactly `k` steps. The fan walk
  also checks that each face it enters holds the crossed edge the other
  way round, which the spike did not.
- **P1.2. `FlipDelta`** holds the edge, its old and new ends, the two faces,
  each face's corners by slot before and after, and the four outer edges
  with the face each now belongs to (`outer_faces` is always second,
  first, first, second for b-c, c-a, a-d, d-b).
- **P1.2. Test meshes in niffer** are built in a setup step by a small WESL
  builder in `tests/niffer/flat_support.test.wesl`, which uses the Rust
  builder's edge numbering and has a test of its own against literal
  words. niffer imports only test files, so the helper lives in one.
  `target` and `from` are reserved words in WGSL, like `shared`.
- **P1.3. niffer needed a fix to test library code that uses Nibe.** wesl
  names Nibe imported from inside MOPMesh as package `mopmesh/nibe_gpu`;
  Cargo's package resolver collapses that onto the one Nibe instance, but
  niffer's directory mounts did not, so a test's `WorkgroupContext` and the
  library's were different types. At the owner's request niffer now maps
  nested package names onto the mounted package (`SharedPackages` in
  `/opt/niffer/src/compile.rs`), and `niffer` was reinstalled.
- **P1.3. Selection** is `shaders/workgroup/select.wesl`: `FlipScratch` (from
  the descriptor, rather than from the mesh buffer and mesh index),
  `FlipState`, `FlipCandidate`, `flip_bid`, the scratch sizes and
  `flip_select(mesh, claims, edits, d, s, rounds, seed, fan_limit, state,
  ctx)`; the fan step limit is a parameter. A candidate's state lives in
  its edge's status word (pending, selected, or a final status), so the
  candidate itself is just the edge and its four corners and there is no
  limit on edge IDs. The round loop ends on a uniform count of decided
  candidates, which never needs resetting within a pass. Candidates still
  pending when the rounds run out are marked retry inside `flip_select`.
- **P1.3. The GPU-against-model comparison** at 128 and 256 lanes runs
  through the P1.4 kernel (`src/workgroup/harness/tests.rs`), since selection needs
  the batch functions around it. The CPU model (`src/workgroup/harness/model.rs`)
  mirrors the WESL step by step, round budget included, and a test shows
  that its rounds pick the same set as greedy selection in bid order.
- **P1.4. Batch functions** are `shaders/workgroup/batch.wesl`. Differences
  from the sample kernel: `flip_begin` takes a `pass_index` (0 resets the
  dispatch's totals); `flip_select` lives in `select.wesl` and takes the
  fan limit (`FLIP_FAN_LIMIT` = 4,096 is the suggested value);
  `flip_candidate_count` gives callers with attributes their loop bound;
  `flip_settled` ends a settle loop. `pass` is also a reserved word. The
  result block is 16 words: requested, flipped, retry, boundary,
  degenerate, joined, lost, fan limit, invalid, rounds, passes, total
  flips, converged, settled, and two reserved.
- **P1.4. "Converged" keeps the plan's meaning**: the rule requested
  nothing. A separate "settled" means nothing was flipped and nothing is
  left to retry, so another pass would change nothing (requests may remain,
  all rejected as joined, fan limit or invalid). The settle loop stops on
  "settled". Nothing is read back from an earlier dispatch: a pre-recorded
  sequence becomes cheap once settled because the rule's requests are all
  rejected or absent, not because a flag says so.
- **P1.4. The runtime kernel** (`runtime_shaders/flat_flip.wesl`, built by
  the build script) has a third rule beside all-edges and Delaunay: valence
  balancing, which requests an edge when its ends have at least three more
  edges than c and d. It is exact integer arithmetic, so a settle can be
  compared with the CPU model word for word; the Delaunay rule's GPU `f32`
  angles cannot be. It counts valence into a sixth buffer each pass.
- **P1.4. Fault injection** moved out of the library: a test kernel
  (`runtime_shaders/flat_flip_fault.wesl`, compiled at test time) applies
  through `flip_selected` and `flip_apply_one` and, when asked, corrupts
  one EF word per flip. Without the fault it also checks the attribute path
  against the model.
- **P1.5. Settling.** The kernel's settle loop runs up to `passes` passes
  and stops after the first that settles; the result block reports passes
  and total flips for the whole dispatch and the counts of the last pass.
  Tests: one dispatch of up to 500 passes at 1, 3 and unlimited rounds
  matches the model's settle word for word, with meshes in the batch
  settling after 1 to 142 passes; 162 pre-recorded one-round dispatches
  (10 more than the slowest mesh needs) end on the model's mesh, the extra
  ones flipping nothing; scratch starts as garbage and is reused, unzeroed,
  by a later batch with another rule; a sheared Delaunay batch settles in
  one dispatch with no flippable violation left. Every new kernel passes a
  local `tint` and Nibe's `tools/tint-check` (`flat_export_wgsl` writes
  them).
- **P1.6. The consumer kernel** is `tests/shaders/flat_consumer.wesl`. It
  binds all eight default storage buffers and a uniform in group 0, flips
  edges whose bit is set in its own request buffer unless the new edge
  would touch a vertex it locks (a zero `w` in its positions), and keeps
  three attributes up to date from `FlipDelta`: a value per face corner
  moved to the new slots, a flip count per edge, and valence per vertex.
  Its GPU test links it as a downstream crate would, against MOPMesh's and
  Nibe's packages, but lives in the library's own tests
  (`src/workgroup/harness/tests.rs`), because it needs the crate-private builder to
  make its input. A test in a separate crate waits for the builder to be
  public (Phase 3).
- **P1.4. The result block has no "a limit was hit" word.** It follows
  from the counts: retry above zero means the round budget ran out, and
  fan limit above zero means the existing-edge check gave up.
- **P1.4. One workgroup per mesh, and no more, is a contract the kernel
  cannot check.** A workgroup past the mesh count reads an empty
  descriptor, whose scratch bases are zero, so its `flip_end` would
  overwrite mesh 0's result block. The batch module's header says so. A
  kernel can guard itself: the crate's `flat_flip` returns at once for a
  workgroup past the mesh count in its uniform parameters, and a test
  dispatches five spare workgroups.
- **Review fixes (9 December 2026).** `quad_of` now reports invalid
  topology when any of the four outer edges is past the edge count, so a
  flip never writes outside its mesh's rows; and a fan walk checks that the
  face it closes on holds the crossed edge the other way round before it
  accepts the closure. Other malformed input is still the caller's to rule
  out with the validator.
- **niffer version.** MOPMesh's niffer tests for `select.wesl` need niffer
  at commit `506cd15` or later, which links a package imported by both the
  library and a test once.
- **P1.4. Library imports use `super::`**, like the legacy modules, so the
  same files link as `mopmesh::workgroup::…` for consumers and niffer and as
  `package::shaders::workgroup::…` from `runtime_shaders`.
- **P1.7. Two settle schedules against A.** The library kernel's settle
  was timed two ways:
  - the way variant A runs: one dispatch per batch, the seed set to the
    batch's index;
  - the library's own way: every pass in one dispatch, with one seed.

  The plan named only "settle"; the second is the schedule the library
  offers.
- **P1.7. Variants are copies, checked for equality.** Each comparison is a
  benchmark-only copy of `flat_flip` that changes one factor
  (`runtime_shaders/flat_bench_*.wesl`, `src/gpu/flat/variants.rs`). The
  library's shaders are not changed. Every variant must leave the library
  kernel's meshes, statuses and result blocks exactly, in a GPU test and in
  every benchmark row.
  - The separate-buffers variant uses byte-identical copies of `quad`,
    `select` and `batch` under `runtime_shaders/flat_split/`, kept so by a
    unit test.
  - The one-word variant rebases each mesh's edit scratch to
    `16 + 2E` words.
- **P1.7. A double-clear variant measures the clear and its barrier.**
  Removing them would need the spike's round-stamped bids inside the
  library kernel, which the plan did not ask for. Instead, a variant runs
  the per-round clear and its barrier twice; its extra time is their cost,
  about 2–3% of a settle. The pending-corner variant does different work,
  so it cannot measure that cost: it only shows the alternative is not a
  win.
- **P1.7. Workgroup claims need raised limits.** At about 4K and 7K
  vertices they need 17 KB and 30 KB of workgroup memory, above WebGPU's
  default of 16 KB. The benchmark asks for the adapter's limits (32 KB on
  this M1 Max). The variant's GPU equality test uses the default limits and
  small meshes.
- **P1.7. Zero-fill.** A and every library and variant row skip wgpu's
  workgroup zero-fill. The workgroup-claims variant was timed with it both
  off and on. The library's tests still build `flat_flip` with zero-fill on;
  `FlipKernel::from_wgsl_with` chooses.
- **P1.7. Grid and runs.** The full default grid ran: four inputs, batches
  of 1, 8, 64 and 256 meshes, 128 and 256 lanes. It used 9 timed runs per
  row instead of 5, because the spike's runs varied up to 3x. The baseline
  and variant B were not rerun; their spike numbers stand. The 1K and 7K
  runs timed only the library kernel and the workgroup-claims variant.

## Done when

- The library kernel passes the validator and CPU-model tests on mixed
  batches at 128 and 256 lanes, and the Tint check.
- The benchmark gate has run, and the library kernel's times against the
  spike's variant A are recorded. The original criterion, "within noise of
  variant A", is replaced by a tolerance agreed with the owner once the
  cost of the extra barrier and clear pass is known. If the cost is large,
  the round-stamped bid of the spike remains available as a fast path for
  meshes under 65,536 edges, and that becomes a decision, not a default.
  - The owner accepted the measured cost on 9 December 2026 without
    setting a numeric tolerance. The fast path is still undecided.

## Risks

- **The extra barrier per round** may cost more than expected on some
  backends; only Metal has been measured.
- **One workgroup owns a mesh only by contract.** Overlapping descriptors,
  or dispatching one mesh from two workgroups, break every guarantee. The
  builder validates ranges; the kernel cannot.
- **Attribute writes can race even when flips do not.** Per-vertex values
  are safe for flips that share no vertex; shared totals and dirty bits that
  share a word need atomics or a later pass.
- **A rule that keeps asking for reversals never converges.** The settle
  loop is bounded, and the result says so.
- **Geometric validity is the caller's rule.** The library checks topology
  only.
- **The absolute Nibe path** in `Cargo.toml` and the deferred packaging
  questions still stand.
