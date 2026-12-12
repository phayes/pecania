# Phase 2 plan: queries and validators first

Agreed on 9 December 2026. Updated 11 December 2026. **P2.0 through
P2.6 are implemented.** See the [Gate A results](workgroup_gate_a.md)
and [next stages](workgroup_next.md). The Nibe 0.2
migration preserves these milestones. The [API assessment](workgroup_api_review.md)
proposes how to approach validation and the next consumer example.

The task numbers here differ from the [refactor plan](refactor_plan.md).
P2.1–P2.4 implement its queries (2.1), P2.5 covers the validator part of
the builder (2.6), and P2.6 is its GPU validator (2.9). The edit transaction
(roadmap 2.4) belongs to the second half, outlined below.

Codex was consulted on the four design questions the owner raised. Its
advice and this plan's own view are given separately under each fork. The
middle of Codex's prior-art answer was cut short in transit; the table
below marks what that lost.

## Bottom line

- **A fourth stored relation, VE.** One word per vertex: an edge at that
  vertex and which end of it the vertex is. A boundary vertex stores its
  boundary edge, so one walk in one direction visits its whole fan. An
  unused vertex stores `INVALID`. The layout version becomes 2. A flip
  repairs it with at most two conditional writes. This departs from RXMesh,
  which stores nothing per vertex; see fork 1.
- **A public traversal module.** A fan iterator a caller steps in its own
  loop, and the queries built on it: edges, faces and vertices around a
  vertex, valence, boundary tests, face neighbours. The flip's own fan walk
  moves onto the same step function if the benchmark row does not move.
- **Geometry stays value-based.** The library returns indices; the caller
  fetches its own positions and calls Nibe's triangle functions. Reductions
  are a private fold over each lane's stripe, then one Nibe reduction.
  Nibe needs no change to start; one addition is proposed (fork 3).
- **A checked descriptor load.** Every constant-time check on a mesh's own
  descriptor runs in the kernel, once per dispatch. Overlap between meshes
  stays with the layout validator. Decision 9's "any input at all" is
  narrowed to say so (fork 2).
- **Two validators held to the same answers.** A CPU validator for packed
  buffers, with the layout check fixed for `u32` wraparound, and a GPU
  validator with a result block per mesh.
- **The benchmark-only variants are deleted** from the tree, with the
  commit and dependency revisions recorded so the gate can be re-run
  (fork 4).
- **One existing hole to close.** When a kernel's `mesh_count` parameter
  exceeds the header's, `mesh_desc` returns an empty descriptor and
  `flip_end` writes a 16-word result block at word 0 of the edit buffer,
  over the first mesh's results. Found by reading
  `runtime_shaders/flat_flip.wesl` and `shaders/workgroup/batch.wesl`; not
  reproduced in a test. The checked load closes it (task P2.1).

## Forks for the owner

### 1. Stored or derived vertex incidence

*Recommended: store it and have every edit repair it.*

Prior art, gathered on 9 December 2026. In the last column, "source"
means the code was fetched and read for this plan; "search" means a web
search's summary of the linked page, not the page itself; "Codex" means
only Codex asserted it.

| Structure | Per-vertex entry | Boundary vertex | Isolated vertex | Basis |
|---|---|---|---|---|
| [RXMesh](https://github.com/owensgroup/RXMesh) | None. A patch stores EV and FE; `v_e` transposes EV in shared memory at query time (count, exclusive scan, scatter), for every vertex of the patch at once | Rows of the transposed table | Empty row | Source (`patch_info.h`, `rxmesh_queries.cuh`, the latter in part). The dynamic variant and the paper's appendix were not read |
| [OpenMesh](https://www.graphics.rwth-aachen.de/media/openflipper_static/Documentation/latest/mesh_hds.html) | One outgoing halfedge | Must be the boundary halfedge; `adjust_outgoing_halfedge` restores it after low-level edits | Invalid handle | Search (boundary rule); Codex (isolated) |
| [Geometry Central](https://geometry-central.net/surface/surface_mesh/internals/) | One outgoing halfedge | The unique interior halfedge whose twin is exterior | No live isolated vertices | Search; Codex (isolated) |
| [CGAL `Surface_mesh`](https://doc.cgal.org/latest/Surface_mesh/index.html) | One incoming halfedge | Border halfedge preferred; the caller maintains it | Null halfedge | Codex |
| [PMP](https://github.com/pmp-library/pmp-library) | As OpenMesh | As OpenMesh | Invalid | Codex |
| [Blender BMesh](https://developer.blender.org/docs/features/objects/mesh/bmesh/) | Any incident edge; each edge links to the next edge around both ends | No preference needed | Null | Codex |
| [libigl](https://github.com/libigl/libigl) | Lists of incident faces and corners, rebuilt on demand | No ordering | Empty list | Codex |
| [OpenVolumeMesh](https://www.graphics.rwth-aachen.de/media/openvolumemesh_static/Documentation/OpenVolumeMesh-Doc-Latest/concepts.html) | Optional cache of all outgoing halfedges | No preference | Empty list | Codex |
| [Corner table](https://faculty.cc.gatech.edu/~jarek/papers/CornerTable.pdf) | Not in the core; an added vertex-to-corner table | Needs a sentinel | No corner | Search (core tables); Codex (rest) |
| Directed edges (Campagna) | Derivable; an incident directed edge as a seed | Not confirmed | Not confirmed | Codex |

Codex's survey was cut short in transit after directed edges; anything it
said on winged-edge, quad-edge and GPU libraries is missing here.

Two families. Editable CPU structures store one seed per vertex and
prefer the boundary. RXMesh stores nothing and derives a whole patch's
vertex queries at once, because a patch fits in shared memory.

**Codex's view.** Store `VE[v] = edge << 1 | end`, where
`EV[edge][end] == v`. For a boundary vertex store the boundary edge that
leaves it with a face on its side (Geometry Central's rule). `INVALID` for
isolated and spare vertices. A fourth relation in the packed buffer, its
offset in descriptor word 15, which is unused today.

**This plan's view.** The same, for these reasons:

- The entry has the format of a packed FE word. In `flip_quad` the words
  for a to d and b to c are already in hand, so the repair is: if `VE[a]`
  names the flipped edge, write the a-to-d word; the same for b with the
  b-to-c word. c and d keep their entries. Checked against
  `shaders/workgroup/quad.wesl`.
- An entry names the vertex's own end of an edge, so an edit that moves the
  far end of an edge leaves it correct. That is what makes repairs local.
- Every planned edit can repair inside the vertices it already claims.
  A flip: above; a boundary vertex never needs it, since a flipped edge is
  interior. An interior split or insertion: the new vertex's entry, and one
  old end if it named the half that got a new ID. A boundary split: the
  same vertices, with the boundary rule applied to the new vertex. A
  collapse: the surviving vertex and the two wing vertices. None reaches
  outside its footprint.
- A rule can then ask about one vertex at any time, between edits in the
  same dispatch included. Today's valence rule in
  `runtime_shaders/flat_flip.wesl` recounts every vertex's edges each
  pass because it cannot.

What it costs, plainly: the stored form taxes every edit, for callers who
never ask a vertex query too. It also departs from RXMesh, which the
owner's standing direction is to follow.

Where it differs from "any incident edge, walk both ways" (the refactor
plan's wording): the boundary rule costs a few more writes in boundary
splits and collapses, and buys a constant-time boundary test for a vertex
and a simpler iterator.

*Alternative: derive it.* A collective pass rebuilds one seed word per
vertex in the claim buffer whenever a kernel wants vertex queries: one
pass over the edges and a barrier. No edit repairs anything, and a kernel
that never queries pays nothing. It is RXMesh's approach cut down to a
seed (RXMesh's full transposed table would need scratch the size of the
mesh). It costs a pass per query dispatch, and again after each batch of
edits before the next query. The nearest measurement is Phase 1's clear
pass and barrier, 2 to 3% of a flip dispatch.

Neither cost is measured. The stored form adds two reads and up to two
writes per flip. A small gate straight after task P2.2 measures it, before
anything is built on VE. The iterator starts from a seed word whichever
way this goes, so the choice changes only where the seed comes from.

### 2. Containment and a corrupt descriptor

*Recommended: check each mesh's own descriptor in the kernel; leave
overlap between meshes to the layout validator; narrow decision 9 to
match.* Codex and this plan agree.

`mesh_desc_checked` runs once per mesh per dispatch and checks, in
constant time:

- magic, version, and that the descriptor table lies inside the buffer;
- counts at most capacities, and capacities within what the packed words
  can encode;
- each of the mesh's four relation ranges inside the buffer, clear of the
  header and descriptor table, and clear of each other;
- the mesh's scratch ranges inside the claim and edit buffers.

All arithmetic is written so it cannot wrap (`capacity <= (len - base) /
stride`). Codex pointed out that overlap among one mesh's own ranges and
with the prefix is constant-time too, so it is in the list.

Not checked in the kernel: overlap with another mesh's ranges, which costs
time in the number of meshes, and room in the caller's own arrays, whose
lengths a binding-free function does not see. Those stay with the layout
validator. A bounds check cannot tell a plausible offset that points into
another mesh from a correct one.

On failure the kernel must write nothing, the result block included. Lane 0
checks and shares the answer with Nibe's `broadcast_u32`, whose result is
a uniform load, and every lane returns before any write. That the
uniformity analysis accepts this is confirmed in task P2.1 by Naga and
Tint.

Proposed wording for decision 9, replacing "On any input at all" (the
refactor plan is not edited until the owner confirms):

> On any mesh words at all, an edit stays contained, provided no two
> meshes' ranges overlap: it writes only inside its own mesh's ranges and
> scratch, never past a capacity, and every loop ends. A descriptor that is
> wrong in itself is refused before anything is written. Whether ranges
> overlap is for the layout validator, which the caller runs once on a
> layout it did not build with the library.

*Alternative: keep today's wording* ("in an invalid layout nothing is
promised") and add no checks. Cheaper by one small check per dispatch;
leaves the hole in the bottom line open and leaves step 2.4's "corrupt
counts included" unmet.

For edits that add elements, the same rule in step 2.4: reject a count
above its capacity at the round's snapshot, and admit an edit only if
every kind it needs fits in `capacity - count`. Codex notes Nibe's
allocation functions assume valid counters and are not themselves the
containment check.

### 3. Reductions and Nibe

*Recommended: fold privately, then call Nibe as it is.* Codex and this
plan agree.

A mesh has far more elements than a workgroup has lanes, and a Nibe
reduction combines one value per lane. So each lane folds its own stripe
of elements, then all lanes call one Nibe reduction. That is enough for
sums, minima, maxima, counts and "any".

Cost, read from `reduce_sum_u32`: each call acquires `WORKGROUP_SIZE`
scratch words (four times that for vectors) and, without subgroups, runs
about `log2(WORKGROUP_SIZE) + 2` workgroup barriers; with subgroups at 256
lanes, two or three. The cost is per call, not per element, so it matters
for small meshes and for kernels that want several results. A bounding box
is two vector reductions.

What the library exposes:

- Per-element functions that return indices or flags: `face_vertices`,
  `edge_is_boundary`, `vertex_is_boundary`, `vertex_valence`.
- Reductions that need only topology, ready-made: boundary edge count,
  and the counts for the Euler characteristic.
- Geometric reductions are not library functions, because the positions
  array is the caller's and WGSL cannot abstract its type. The example
  kernel shows the pattern (area, bounds, edge-length range), and Phase 3's
  entry-point wrappers can fix a positions type and ship them ready-made.

Float sums depend on the lane count and the `subgroups` setting, as Nibe
already documents. The plan documents the same and tests with tolerances.

Nibe 0.2 covers both earlier requests. Its argmin and argmax functions
accept caller indices, so ties can use the lowest element ID. P2.4 already
uses fused min/max and sum/count reductions.

### 4. The benchmark-only variants

*Recommended: delete them from the tree, with the owner's go-ahead.* Codex
and this plan agree.

Delete `runtime_shaders/flat_bench_*.wesl`, `runtime_shaders/flat_split/`,
`src/gpu/flat/variants.rs` and their rows in the harness. Keep the harness
with the baseline and library rows. Every variant would otherwise need the
VE repair and the version bump, and the split copies must stay byte-equal
to the library.

The gate's questions (candidate width, claims in workgroup memory, packed
or separate buffers) were asked of the Phase 1 kernel, and a second
backend can answer them at the commit that holds it:

- MOPMesh `47b749f`
- Nibe `795a0b4` (a path dependency, so it must be checked out to match)
- `phayes/wgpu` at `644baca`

Numbers taken there will not describe the Phase 2 kernel either way.
Codex also noted that `flat_bench_pending` measures clearing pending
corners, not deferred selection as the gate's notes call it.

*Alternative: keep the one-word and workgroup-claims variants*, the two
most likely to differ on another backend, and port them.

### 5. Read-only buffers

A query kernel may bind the mesh read-only, and a pointer to a read-only
buffer is a different type from `MeshWords`. WGSL has no way to write an
accessor once for both.

*Recommended: a WESL link condition*, `mesh_read_only`, that switches the
`MeshWords` alias to read access and leaves out every function that
writes. One source, one access mode per linked shader. P2.3 confirmed
that switching the alias works.

*Alternative: queries require a read-write binding.* Nothing to build, but
a consumer cannot bind the mesh read-only in a pipeline that only reads.

### 6. What a valid mesh is

Codex proposed that the validators reject two triangles on the same three
vertices with opposite winding (a "pillow"). The current definition allows
it: every edge has two faces running opposite ways and no vertex pair has
two edges. A flip on it reports `FLIP_DEGENERATE` and changes nothing.

*Decided by the owner on 9 December 2026: allowed for now, tentatively.*
It is a closed surface, and rejecting it adds a face-pair check to both
validators for no Phase 2 edit's benefit. If rejecting it would make
something easier later, revise this and reject. Collapses (2.8) are the
edit that can create one; the link condition belongs there as a check on
the edit.

*Follow-up, from the owner:* the validators should likely take a struct of
which rules count, with a `pillow_allowed` flag among them, so a caller
who needs a simplicial complex can ask for one. Other optional rules go on
the same struct as they come up. Not part of tasks P2.5 and P2.6 as first
built. The [optional rule](../README.md#require-a-simplicial-surface)
is now available on CPU and GPU through `ValidationRules`.

The definition does gain VE: every vertex with an edge stores one of its
edges with the right end, a boundary vertex stores its boundary edge, and
every other vertex stores `INVALID`.

## Tasks

Each ends with the full suite, niffer, the Tint check, `cargo fmt` and
clippy clean.

**P2.0 Remove the variants** (after fork 4). Delete the files above, trim
the harness and its settings, record the three revisions in
`docs/spike_workgroup_mesh.md`. Optionally rename the `spike_*` harness
files, since no spike is left in them.

**P2.1 Checked descriptor.** `mesh_desc_checked` in `layout.wesl`,
returning a flag and the descriptor. Sizing functions that cannot wrap.
`flat_flip.wesl` and the consumer test kernel refuse a bad descriptor
before any write. The flip kernel's `count_valence` writes the caller's
valence array at endpoints it has not checked against the vertex count
(Codex's finding); it gains the check. Tests: one corrupted field at a time, each refused with
no word changed anywhere; a neighbouring mesh's words as a canary; a
kernel told about more meshes than the header holds. Headers reworded per
fork 2.

**P2.2 VE.** Layout version 2: descriptor word 15 becomes `ve`, one word
per vertex of capacity, `INVALID` where unused. The Rust builder writes
it. `flip_quad` repairs it and its comment's word count changes. The CPU
model and `check_edited` learn it. Rows from the vertex count up to the
capacity are not read, by the validators either; the edit that creates a
vertex writes its entry. The test builder supports spare capacity. Tests cover
spare rows and isolated vertices. Every flip test also
checks VE; a mesh whose every interior vertex's entry names an edge about
to flip.

**Gate V.** A benchmark run on AC power, when the owner says: the library
flip row at this commit against a worktree of `47b749f`, in the same run
on an idle machine. The owner confirms stored VE or switches to the
derived form (fork 1) before P2.3 starts.

*Ran on 9 December 2026; the owner kept stored VE.* Over 64 library rows
(4 inputs, 1 to 256 meshes, 128 and 256 lanes, per-dispatch and
in-kernel, 9 runs each), the tree with VE and the checked load was 1 to 3%
slower than `47b749f`, at most 3.4%, with a median ratio of 1.013. Flip
counts, dispatches and rounds were identical on every row. The baseline's
rounds were noisy, so a few rows read faster.

**P2.3 Traversal and queries.** A new `shaders/workgroup/query.wesl`:

- `vertex_fan_begin(mesh, d, v, limit)` and `vertex_fan_next(mesh, d,
  it)`. `vertex_fan_begin` only loads the vertex's seed word and hands it
  to a second function that starts a walk from any seed. Each step yields an edge, the vertex at its far end, and the face
  after it if any; each incident edge once, the last boundary edge
  included. The walk ends with done, broken (relations that do not agree)
  or limit. It never takes more than the smaller of `limit` and the edge
  count steps, and checks every index it reads before using it.
- `vertex_valence`, `vertex_is_boundary` (constant time), `edge_is_boundary`,
  `edge_diamond` (the existing quad), `face_neighbours`.
- Fork 5's read-only condition, tried first.
- `quad.wesl`'s `edge_joined` moves onto the shared step function, keeping
  its alternating walk around c and d. This is its own commit, judged at
  Gate A: if the benchmark's library row moves, it is reverted and
  `edge_joined` keeps its own walk.

A query kernel in `runtime_shaders/` with a positions binding exercises
them: per-face centroid, area and normal through Nibe's `geom::triangle`,
per-vertex normals, and one smoothing step from a source array to a
destination array. Tests compare each with a CPU computation, on closed
and open meshes and at workgroup sizes 1, 3, 64 and 256.

**P2.4 Reductions.** The topology reductions of fork 3 in the library; area,
bounds and edge-length range in the query kernel. Tests against the CPU,
including a mesh smaller than the workgroup and scratch exhaustion
reported, not ignored.

**P2.5 CPU validator.** One function that checks a packed buffer it did
not build: the layout (with wraparound rejected, as the Phase 1 review
found at `src/workgroup/harness/layout.rs`), then each mesh against the definition
in `layout.wesl`, VE included. It reports the first fault by kind. Still
crate-private; Phase 3 makes it public. `violations_in` loses its unused
vertex-group argument.

Implemented in [packed.rs](../src/workgroup/packed.rs). A binding may
have extra words after the declared layout. No relation can use those
words. The caller supplies actual lengths and strides for each attribute
it intends to use, including corner arrays. Layout and binding checks
precede topology checks. Faults are ordered by mesh, then by the nine
variants of `FaultKind`, then by local element ID. The CPU constructs each
vertex link from oriented face corners and detects repeated unordered
pairs with a set. This gives independent checks for the GPU fan walks.

**P2.6 GPU validator.** `shaders/workgroup/validate.wesl` and a kernel. One
workgroup per mesh, a result block per mesh with a count per kind of
fault and the first faulty element of each.

- Local checks, one element per lane step: indices in range; each face's
  edges head to tail around three distinct vertices; EF and FE agree; VE
  names an edge at its vertex with the right end and obeys the boundary
  rule.
- One fan per vertex: count each vertex's incident edges with atomics in
  the claim scratch, then walk each fan from VE and compare. A second fan
  shows up as a count the walk did not reach.
- No duplicate edge: for each edge, walk the fan of one end looking for
  another edge to the same far end. About one existing-edge check per
  edge, which is why this is a one-off and not a per-dispatch step.

Tests: a corpus of valid meshes, each also mutated one fault at a time
(every kind in the definition), and the two validators must agree on
valid or not and on the kind. Every Phase 1 flip test runs the GPU
validator on its result.

Implemented in [validate.wesl](../shaders/workgroup/validate.wesl) with a
[read-only driver](../shaders/kernels/validate.wesl). The host
remains responsible for global layout checks and operation-specific
bindings. The driver checks each descriptor and its live claim range.
It needs one atomic word per live vertex and no edit or reduction
scratch. After incidence checks, every edge contributes once to each
of two distinct vertices, so the high bit of a degree is free for a
boundary flag. The degree bounds the fan walk exactly, including the last
open edge. For duplicate detection walk the smaller fan, reporting the
higher ID of a repeated pair.

Each attempted mesh receives a fresh 22-word report at its dispatch ID.
P2.6 first used 20 words. The optional pillow rule adds two words.
Word 0 distinguishes refusal, short claim storage, invalid topology and
success. Word 1 gives the number of fault kinds examined. The next ten
words count bad rows per kind and the final ten give their lowest local
IDs or `INVALID`. The group finishes the current set of independent
checks before stopping. This keeps bad indices out of dependent reads.
The [parity tests](../src/workgroup/harness/validation.rs) reuse the CPU corpus
and change inputs between dispatches over the same report slots.

**Gate A.** The [Metal report and review](workgroup_gate_a.md)
cover this checkpoint. The original criteria follow.

- A benchmark run on AC power, when the owner says: the library flip row
  with and without the `edge_joined` commit, against the `47b749f`
  worktree; the cost of the validator and of each reduction at a few mesh
  sizes.
- A Codex review of the diff.
- The plan for the second half, in detail.

## The second half, in outline

The [detailed plan](workgroup_next.md) proposes a small external Rust
consumer before this sequence and suggests trying face insertion first.

Order as in the refactor plan: attributes (2.2), constraints (2.3), the
edit transaction (2.4), edge split and face insertion (2.5), then the
refinement pieces (2.7) with the adaptive heightfield as the acceptance
case. The [progressive heightfield](heightfield.md) has since passed that
gate. [Collapses](collapse.md) now include concurrent contractions within
one workgroup, handle retirement and reuse.

Known before detail is written:

- **Admission order** (open decision 4) must be decided before allocation
  is built. Candidates are appended in whatever order lanes reach a
  counter. Establish a stable input order before using Nibe's
  `allocate_ranges_ordered`.
- **Publication** of new counts includes the caller's attribute room, not
  only the relation rows.
- **Refinement is its own gate.** Exact predicates, boundary splits,
  constraint recovery and growing capacity between dispatches are each
  substantial.
- Each edit extends both validators and adds its VE repair.

## Risks

- **Gate V measured stored VE and the descriptor check together.** Gate A
  isolated the shared fan step with matching dependency versions. Repeat
  on other hardware before assuming the same costs elsewhere.
- **Reductions may be slow on small meshes** at large workgroup sizes
  without subgroups, from barrier count alone.
- **The validators can share a blind spot** if both are written from the
  same reading of the definition. The mutation corpus is the guard; it
  must cover every line of the definition.
- **Still one GPU and one backend.** Step 0.4 is unchanged.

## What turned out differently

Recorded while building P2.1 and P2.2, on 9 December 2026.

- **The flip scratch sizes moved into `layout.wesl`.** `FLIP_RESULT_WORDS`,
  `FLIP_CANDIDATE_WORDS`, `flip_claim_words` and `flip_edit_words` were in
  `select.wesl`, which imports `layout.wesl`, so the checked load could not
  size the scratch without a cyclic import. They now sit in the layout
  module, as they already did on the Rust side (`layout.rs`). Importers of
  them from `select` must import from `layout`.
- **`mesh_desc_checked(mesh, m, claim_words, edit_words)`.** The mesh
  buffer's length comes from `arrayLength`; the claim and edit lengths are
  passed in, so the function needs no pointer to either buffer. The header's
  total is checked against the real length before anything else uses it.
- **Every lane calls the checked load**, since every lane needs the
  descriptor, and lane 0's flag is shared with `broadcast_u32`. That is a
  few dozen redundant reads per lane, once per dispatch, instead of a
  second unchecked load on the other lanes.
- **An edge capacity limit, `MAX_EDGE_CAPACITY` = 2^31 - 1.** At 2^31 the
  last edge's packed word with the low bit set is `INVALID`, which VE uses
  as its sentinel. The checked load and the Rust layout check both enforce
  it. Vertex and face capacities need no limit: every index below them
  differs from `INVALID`.
- **The sizing functions saturate** to `0xffffffff` instead of wrapping.
  No buffer a binding can hold is that long, so a saturated size is never
  mistaken for one that fits.
- **The "every interior vertex" test is literal.** A six-vertex mesh whose
  two interior vertices share the edge that flips, with a seed the CPU model
  confirms selects it, rather than a mixed mesh where only some interior
  vertices can name a flipping edge.
- **VE is checked in `check_relations`**, after the EF check, rather than
  in `check_edited`, which sees only triangles.
- **A refused mesh's result block is left as it was.** Nothing is written
  for it, as the plan asks, so a caller has no signal of refusal from the
  kernel; the old block, or uninitialised words, remain. Whether refusal
  needs a channel of its own is for the owner.

Recorded while building P2.3, on 9 December 2026.

- **Fork 5 works as planned.** `@if(mesh_read_only)` / `@else` on the
  `MeshWords` alias switches it to read access, and `@if(!mesh_read_only)`
  leaves out the five layout setters, `flip_quad` and the imports of the
  setters in `quad.wesl`. The query kernel links with the condition and
  binds the mesh `var<storage, read>`; Tint accepts it, and Naga accepts it
  when its pipelines are created. The flip kernel no longer links with the
  condition (`quad` has no `flip_quad`), and without it every link is as
  before. `batch.wesl` and `select.wesl` carry no condition: they only
  edit, and a read-only link must not import them.
- **The one-edge step lives in its own module, `shaders/workgroup/fan.wesl`.**
  `query.wesl` imports `quad.wesl` for `edge_diamond`, and `quad.wesl`'s
  `edge_joined` now uses the step too, so the step could live in neither
  without a cyclic import. `fan_edge(mesh, d, word, forward)` turns either
  way: the vertex walk goes forward, and `edge_joined`'s two legs go
  backward then forward, as before.
- **The step makes only `edge_joined`'s old checks.** That the word's end
  of the edge is the walk's vertex, and that the far end is below the
  vertex count, are checked in `vertex_fan_next`, not in the shared step,
  so `edge_joined` answers exactly as before on any input.
- **`vertex_fan_from_seed(v, seed, limit)`** is the "second function";
  `vertex_fan_begin` checks `v` and loads its VE word into it. The walk is
  a value advanced by `vertex_fan_next`, like the old `FanWalk`. A walk
  that would take more steps than the mesh has edges ends broken, since no
  vertex has that many.
- **A checked load for kernels without scratch.** `mesh_desc_checked_rows`
  makes every check of `mesh_desc_checked` except the scratch check, which
  now calls it. The query kernel uses it, since it binds no claim or edit
  buffer.
- **`face_corners`**, a checked `face_vertices` returning `INVALID` when an
  index is out of range, was added to `query.wesl` so the query kernel can
  read positions safely on any accepted mesh.
- **The query kernel has two entry points**, `geometry` and `topology`,
  so each stays within the default limit of eight storage buffers. The
  topology entry point also reports the existing-edge check per edge, which
  is how its exact equality with the CPU model is tested on broken
  relations.
- **Smoothing keeps boundary vertices fixed**, and vertices with no edge or
  whose walk did not finish. The plan did not say.
- **Moving `edge_joined` onto the shared step touched `quad.wesl` only**
  (the `FanWalk` struct, `fan_step`, `fan_walk`, the start of
  `edge_joined`, and an import of `fan`). Reverting that file's step-5
  hunks restores the old walk; nothing else depends on them.

Recorded while building P2.4, on 9 December 2026.

- **The topology reductions are in their own module,
  `shaders/workgroup/reduce.wesl`.** They are collectives that import Nibe's
  `reduce` and take the entry point's context, unlike the per-lane
  functions of `query.wesl`, which a kernel can use without pulling in Nibe
  collectives or their scratch. The module imports `layout`, Nibe and `workgroup`,
  and links under `mesh_read_only`.
- **One function, `mesh_topology_counts`, gives every count** for one Nibe
  call: `reduce_sum_count_u32` sums the boundary edges and the vertices with
  an edge together. Edge and face counts come from the descriptor. The
  Euler characteristic is left to the caller as `vertices - edges + faces`,
  and isolated vertices are counted apart and left out of it.
- **The library leaves the scratch check to the caller.** The `workgroup` package's
  `scratch_max_missing` is a collective of its own, and covers every
  reduction the workgroup has made, so the kernel calls it once after all
  of them and reports it in word 0 of the result block.
- **The bounding box covers the vertices with an edge**, the same set as
  the vertex count; positions of isolated vertices are left out.
- **Empty results are Nibe's**: a minimum of `f32` max and a maximum of its
  negation for the box and the edge lengths, a total area of 0.
- **Results go in a third entry point, `summary`,** with a 16-word block
  per mesh indexed by the mesh's position in the header, since a
  descriptor has no base for per-mesh results.
- **The largest `f32` is computed by a function**, not a constant. WESL
  printed the hex literal `0x1.fffffep+127f` as `inff`, and Naga does not
  evaluate `bitcast` in a constant expression. A CPU-only test now validates
  the query kernel with Naga.
