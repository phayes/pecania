# One Boolean dispatch or a retained pair

Use the [caller-owned WESL example](../examples/shaders/workgroup_fused.wesl)
to construct and consume an indexed Boolean in one dispatch. One
linear workgroup owns one ordered pair of **already prepared** solid
snapshots. Candidate traversal, cut construction, subdivision, linking
or verification, classification, selection and indexing all run
inside the call. No host intervention or other workgroup is needed.
The example reads the position at the first output index before
returning, including when another lane wrote the vertex.

Choose a schedule based on what you can reuse.

- For [one Fast result](#when-a-single-operation-is-known), pass the operation up front.
- For independent jobs, [reuse temporary storage](mesh_booleans.md#reuse-temporary-storage) across batches.
- For several operations on unchanged inputs, keep a prepared pair.
  Its classification stays available if selection needs more capacity.
  Use `select_again` in the example or record the staged passes with
  [`Intersections::encode_pair`](mesh_booleans.md#record-the-passes) and
  call `construct` on the returned `PreparedPair`.

Keep the staged path for XOR, tolerance cleanup, early seam matching,
adaptive retry and devices with fewer bindings.

## When a single operation is known

Use [`Intersections::encode_one`](../src/workgroup/gpu/prepared/pair/one.rs)
for a single indexed result. The operation is known **before** splitting.
For ranked Fast with zero tolerance, the Rust runtime chooses the
[one-shot kernel](../shaders/kernels/boolean/one_shot.wesl) on capable devices.
Each workgroup classifies source vertices,
assembles retained loops and triangulates the selected surface. It
can keep islands, cut holes and use spare rows for large faces. The
final `BooleanReport` authorizes one indexed output. Donor rows supply
attributes for only the referenced pieces. Use `boolean::boundary::corner` to
follow sparse origins. Call `encode_geometry` for geometry alone.

On the direct path, [uncut source triangles](../shaders/boolean/internal/boundary_vertices.wesl)
can share a classification. Each of their vertices links to the smallest
incident ID found on these triangles. Follow at most twelve links.
Only a self-linked vertex supplies a decision to others. A longer walk
uses an independent query. The decision determines whether to keep
the vertex. Positions, IDs and donor corners stay distinct. No extra
binding or workgroup storage is required.

Point and area events, unsupported crossings, insufficient scratch,
invalid turns, unmatched seams and bad vertex fans can trigger
complete Fast recovery. The workgroup starts over from the original
cuts. Only the final attempt publishes counts and a report. Both
attempts reserve the complete scratch allocation. A late retry can
be slower than starting with the full construction.

Fast omits independent fragment contact checks. An indexed output
can represent the wrong region. Thin children may retain their
orientation while lacking usable projection frames. Request
[the output checks](mesh_validation.md) as needed.

Use a job buffer of exactly 16 bytes per job and a device with at least
20 storage bindings per compute stage and per group. The runtime uses
the largest supported width of 256, 128 or 64 lanes and selects Nibe
subgroup collectives when the device enables `wgpu::Features::SUBGROUP`.
An oversized job buffer, insufficient device limits, Verified, XOR,
positive tolerance or lexicographic order select the staged Rust path.
`BooleanResult::is_single_dispatch()` reports the plan before submission.
It includes jobs recovered within that dispatch.

For a caller-owned shader, enable `one_shot` together with
`fused_boolean`, `linked_only`, `deferred_quality`, `local_links`,
`packed_split`, `path_split`, `fine_cut_ranges`, `ranked_ears` and
`boundary_order`. Call `fusion::mesh_boolean_one` with the same arguments
as `mesh_boolean` below. It returns a `BooleanReport` directly. Only
union, intersection and the two directions of difference are supported.
Rust enables `shared_boolean_scratch` and `compact_link_heads`.
To match it, use the [shared arena configuration](#share-workgroup-memory-with-the-caller)
below. Routing, splitting and neighbor verification take turns using
1,024 atomic words. At 256 lanes the linked one-shot kernel uses 5,488
workgroup bytes portable and 5,536 with subgroups, including 32 bytes
for routing. Add space for any allocations held across the call.
Without the two features a caller-owned shader still uses separate
arrays and needs 13,648 or 13,696 bytes, respectively.

When reusing the same bindings twice inside one dispatch, put a
storage barrier between calls and follow the uniform call contract.
On the M1 Max, Metal rejected a test with two inlined copies of the
full one-shot function because it exceeded the shader stack limit.
Use one call site in a uniform loop with a runtime bound, as in the
[earlier caller test](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/examples/shaders/workgroup_fused.wesl). The linked workgroup
byte counts above do not include per-invocation stack space.

In the Rust kernel binding 18 starts with `Selection` followed by
`PairLimits` and a u32 weight flag. The Rust pipeline enables
`optional_weights` for this fifth word. Without this feature the WESL
entry point still takes four words and supplies weights. Binding 19
is a 64-byte mesh report per job. The example
for repeated selections uses a different options and report layout.

Keep `encode_pair`, `prepare_pair` and `mesh_boolean` for repeated
selections. They build a reusable classification. The default effort
remains compact Verified.

## Call inside your own shader

Link [the fusion module](../shaders/boolean/fusion.wesl) with
`fused_boolean`. This feature gives intermediate storage pointers
read-write access within the shader. Compile the existing read-only
consumers separately. Use `deferred_quality`, `packed_split`,
`path_split`, `fine_cut_ranges`, `ranked_ears` and `boundary_order`
to match the Rust `corefine_with_options` default.
The [triangulation policy](mesh_booleans.md)
is independent of verification and layout. Omit both `ranked_ears`
and `boundary_order` for lexicographic diagonals. With ranked ears,
`boundary_order` postpones interior ranks until a retry or repair.
Omit only `boundary_order` to compare with a full sort. Every
supported face needs a complete valid triangulation on both sides
of its cuts. Unsupported
paths go to the general arrangement. Failed ears and bad stored
children retry with the original order in the same invocation.
No extra buffers, motion or dispatch are required.
The [extra masks](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_lookup.md#finer-rows-in-the-unused-bitmap-tail)
fit the existing splitter allocation. Omit `fine_cut_ranges` for the
coarser scan at all sizes. Add `wide_split` for
32 corners per source triangle. Compact supports 24. The default
verifier checks independent contacts. Add `local_links` to use the
[contact sweep and topology index](corefinement.md#index-for-topology).
Enable `local_contact_signs` for the
[exact local span guard](triangle_contact.md#choose-the-accumulator-width)
used by the wide Rust Verified sweep. It needs no device feature or
extra buffer. Leave it off for an all-I128 reference.
Add `linked_only` to omit independent contacts. This faster choice can
miss an invalid embedding. Neither mode validates the final solid.

```wgsl
// In a caller's compute entry point. Declarations are in the example.
let r = mesh_boolean(group.x, &jobs, &surfaces, &triangles, &features,
    &nodes, &checks, options.limits, &ids, &cuts, &faces, &links,
    &labels, &temp, &sides, options.selection, &origins, &scratch,
    &positions, &indices, &counts, ctx);
if r.mesh.status == INDEXED {
    // All lanes can now access the live output.
}
```

For each source slot, bind the current validation report or explicitly
supply `pair::assume_solid()` at binding 5. Rust exposes the correct
binding as `pair_evidence()` on either handle. The caller who skips
validation warrants a consistently wound closed manifold with no
self-intersections and correct shell and cavity orientation. Otherwise
a successful result can represent the wrong region. A zero row blocks
the pair, as does a failed or expired validation. An assumption never
allows contact reuse or signed queries.

All lanes call together with the same job index, options and bindings.
Supply the current workgroup context with at least one free scratch
word per lane. All arrays occupy disjoint storage. Each job has its
own candidate, face and output ranges. Keep the same capacities across
the batch. Storage barriers order handoffs within the group. Lane zero
publishes each stage's report to workgroup memory, followed by a
uniform load. No group can read a neighbor's result in this dispatch.

Call `prepare_pair` alone to defer the operation choice. It takes
the arguments through `sides` followed by `ctx`. To select in this or
a later dispatch, supply the original slot, job count, live descriptors,
the corresponding `pair.classification`, faces and sides to
`select_pair`, followed by the output arguments starting at
`options.selection`. Change the operation and output capacity freely.
Bind fresh output storage to keep earlier results. If replacing a
result, finish all group reads of that storage before writing it again.

Use the same immutable capture, pair allocation, feature flags and
layout across selections. The descriptor epochs and split base are
checked. A matching epoch cannot identify a different allocation.
Preparing into the same face or side storage invalidates every
previous report for it, even if the new preparation fails. After
changing either source or placement, rebuild the pair.

## Sizes and limits

The [Metal test](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/tests/support/seam/batch/corpus/fusion.rs) requests
20 storage bindings per compute stage for the first dispatch. The
second entry point uses 11, including one for the original reports
and one for its own. Each uses automatic pipeline layout. The example
has two entry points with different bindings. Supply
[the strict pipeline options](numerical_contract.md#compile-a-custom-pipeline).
For width W equal to 64, 128 or 256, allow 48 + 4W bytes for scratch
and broadcast, 4,096 for the splitter and 256 for report handoffs.
At W = 256 the total is 5,424 bytes for the scan and 13,616 with
`local_links` in either mode. Account for any additional workgroup
memory used by the caller.

For devices with subgroup support, enable the `subgroups` WESL feature
throughout the linked program and request `wgpu::Features::SUBGROUP`
on the device. Use a one-dimensional workgroup. This extends the
workgroup context with subgroup built-ins
and lets Nibe use hardware reductions and ordered scans. Budget another
48 bytes of workgroup memory for this configuration (13,664 bytes with
`local_links` at 256 lanes). Nibe checks the invocation order at run
time before using subgroup prefixes. No particular mapping from local
indices to subgroup lanes is required. Leave the feature off for the
portable implementation. The staged Rust runtime uses portable kernels.

### Share workgroup memory with the caller

With `packed_split` and `local_links`, enable `shared_boolean_scratch`
to reuse the same atomic arena across splitting and verification.
Allocate it on the first entry point. These sizes exclude any regions
the caller keeps across the call. Add those live regions to the word
counts and check the device limit. The library allocates from the
stack ends. No fixed base offset, clearing or setup is required.

| Reusable pair at 256 lanes with subgroups | Ordinary words | Atomic words | Total workgroup bytes |
|---|---:|---:|---:|
| Separate arrays, default | 256 | 0 | 13,664 |
| `shared_boolean_scratch` | 256 | 2,048 | 9,600 |
| Also `compact_link_heads` | 256 | 1,024 | 5,504 |

```rust
// For shared_boolean_scratch + compact_link_heads.
let config = workgroup::config::WorkgroupConfig::linear(256)
    .with_scratch_words(256)
    .with_atomic_scratch_words(1024);
```

At other supported widths W, substitute W for 256 ordinary words.
Add 32 bytes for one-shot. Subtract 48 bytes without subgroups.
The smaller table keeps full
32-bit handles and looks up more candidates. Every comparison still
checks both key words. Both layouts keep the same per-lane work bound
and exhaustive fallback. Measure both for your workload. See the
[compiled size checks](../tests/package.rs) and
[measurements](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_performance.md#share-atomic-scratch).

With 1,024 words the contact sweep needs W ≤ 341. Beyond that
it falls back to the exhaustive scan. Use 64, 128 or 256 lanes.
An atomic allocation failure preserves earlier split refusals.
Otherwise the refinement reports `RESOURCE`.
No selection is authorized. Ordinary scratch failures can also fail
an earlier stage. Check the stage reports and the workgroup library's
`atomic_scratch_max_missing(ctx)` and `scratch_max_missing(ctx)` for
shortfalls. These high-water marks persist across calls in one
workgroup. Additional selections do not need the atomic arena.

### Storage buffers

Use N jobs, C candidate slots per job, F combined source face slots
per job and M output triangles per job. Use nonzero bindings and
1 ≤ M ≤ 65,536. Use P = 43 for compact or 59 for wide. All counts
and ranges must fit in `u32` and in the device binding limit.

| Bindings in example | Required size in bytes |
|---|---:|
| 0, jobs | 16N |
| 1–5, prepared data | Use the matching descriptors, triangle, feature, BVH and pair evidence buffers |
| 6, 7, candidate IDs and cuts | 8NC and 496NC |
| 8, split faces | 1,472NF compact or 1,984NF wide |
| 9, links | 16NFP |
| 10–12, labels, temporary, sides | 4NFP each |
| 13, 14, origins and indexing scratch | 4NM and 16NM |
| 15, 16, positions and indices | 48NM and 12NM |
| 17, vertex and face counts | 8N |
| 18, shared options | 16 |
| 19, 20, first and subsequent reports | 272N each |

After construction, keep 1, 8, 12 and the classification row per
job for later selection. This costs 1,644NF + 64N bytes compact
or 2,220NF + 64N wide, excluding existing descriptors. The neighbor
buffer can be released. Keep any original attributes needed for
transfer. The example retains the entire first report. Bind it
read-write at 19 even though selection only reads it. Supply a
separate writable report at 20. Each record
has four 64-byte rows for cuts, refinement, classification and mesh,
then a 16-byte position. The output indices are slot-local. The
first position and index elements of slot i are both at 3iM.

Options contain C, visits per lane per BVH walk (normally 262,144),
operation and M. Use 1 for union, 2 for intersection, 3 for A minus B
and 4 for B minus A. Only `INDEXED` authorizes geometry. A successful
empty mesh has zero counts. On failure the counts are cleared where
bound, and prior payload bytes are invalid. Inspect the preceding
rows for the first failure. Capacity exhaustion during selection
leaves an otherwise usable classification. An earlier failure
requires a new preparation. Per-lane admission limits mean a job
may require a wider group to complete.

The [performance measurements](boolean_performance.md) compare one
selection, four outputs from one pair, recovery and mixed batches.
See [retired experiments](failed_experiments.md) for the alternatives
that were measured and removed.

## Retain only changed rows

If you expect several selections, call
[`retain_pair`](../shaders/boolean/sparse_pair.wesl) with the
successful classification and live face and side arrays. The
[example](../examples/shaders/workgroup_retained.wesl) can consume
the result of `workgroup_fused` in a later dispatch. All lanes may
also call directly after `prepare_pair` in the same shader. Use
`fused_boolean`, the original split layout and the same workgroup
and strict arithmetic rules as above.

```wgsl
let saved = retain_pair(i, jobs, pair.classification, &surfaces, &triangles,
    &features, &faces, &sides, &directory, &scratch, ctx);
let mesh = select_retained(i, jobs, saved, &surfaces, &triangles, &features,
    &directory, selection, &origins, &scratch, &positions, &indices, &counts, ctx);
```

Bind equal disjoint ranges for each job. In addition to ordinary
output storage, allocate one 80-byte `RetainedPair` per job and
a directory of W words per job. A word is four bytes. Let F be the
combined face capacity of the two input slots and N their live
face count. The directory needs N words plus the sum of
`1 + pieces + 9 * corners` over the changed source faces. A wide
replacement takes at most 348 words, a compact one at most 260.
The caller can set a smaller budget and retry. Allocate W + 3F
atomic scratch words per job for either call. For a known directory
size D, packing alone needs D + N scratch words and subsequent
selection needs D + 3N. Scratch can be reused after each call.

Only `saved.status == RETAINED` authorizes this snapshot. On
`CAPACITY` read `saved.words` for the required directory size,
check scratch and repeat from the same dense classification. Take
the maximum over jobs. A capacity probe may use one directory word
per job. It still inspects the live rows. On any failure disregard
all directory contents for the slot. Do not use a report from a
previous attempt. Calling selection on a failed snapshot yields
no mesh. In the example, binding 19 reads the previous fused output.
Bindings 20 and 21 hold the saved report and directory. Binding 22
receives one 16-word output report per slot. Bindings 1–3 keep
descriptors, triangles and features live. Binding 14 holds scratch.
The retention call also reads 8 and 12. Subsequent selections use
13 for origins, 15–17 for mesh output and 18 for the two-word
`Selection` value.

To create a snapshot and return an indexed mesh in one dispatch,
use the example's `start` entry point. Bind 0–13 as in the dense
caller, 15–17 as usual, and 20–22 as above. Set uniform 24 to
`vec4u(candidate_capacity, work_budget, operation, output_capacity)`.
This takes 20 storage buffers and one uniform. Allocate exactly one
saved report and one output report per job. Binding 11 serves as
classification scratch, then packing scratch and finally indexing
scratch. Its stride must remain exactly F × P words per job to
keep all three phases in the same range. For D live directory
words, D + 3N must fit there for first selection (here N means
live input faces). Use separate packing and selection calls with
a larger scratch binding if needed. Check the two reports separately.

- For a saved `CAPACITY` report, D is `saved.words`. If D + N
  exceeds F × P, switch to separate packing and selection calls.
  Enlarging the directory alone cannot fix a scratch shortage.
  Otherwise raise W to at least D and repeat `start`.
- A saved `RETAINED` report allows reuse even when mesh selection
  failed. If D + 3N exceeds F × P the mesh reports `RESOURCE`.
  Use `again` with a larger binding 14. For mesh `CAPACITY`,
  increase output capacity to the reported face count.

Keep the same report, directory, job index, job count, descriptors,
captured triangles and features together until the last selection.
Recapture invalidates the snapshot. Slot status, sizes and epochs
are checked. The allocation identity and immutability of every
input, including the directory itself, remain caller obligations.
Release dense split and classification storage when the last dense
consumer finishes. Keep source attributes for transfer. For an
emitted origin and corner number 0–2, `retained_corner` returns
the original pair of feature IDs, position and weights, applying
the selected winding.

Each original triangle must match the captured positions, IDs,
basis weights, corner order and barrier flags before it can be
implicit. Other rows retain all active corners, packed triangle
indices and classifications. This includes rows cut only in the
interior. Off-seam vertex identities use separate ranges on the
two operands. Generated and sparse identities get a single
representative from a collision-checked hash during packing.
Selection uses an atomic minimum per identity and the same prefix
order as the dense indexer. Repeated selections avoid rehashing
every emitted corner. Compare each selected position with its
representative before publishing. Packing checks all generated
identities, including ones a particular selection might omit.
Here the limit of 262,144 hash visits per lane applies to the
pair. The [dense indexer](mesh_booleans.md#stitching-and-attributes)
probes only selected corners and has separate budgets for its
first attempt and its chained fallback. Refusals can differ. On
resource exhaustion the original dense pair is still available for
selection if its storage was preserved.

A packed snapshot reduces retained storage,
with the original construction peak plus the packing buffers
during the handoff.
