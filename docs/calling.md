# WESL calling conventions

Use the [domain modules](../README.md#find-a-module), such as
`pecania::mesh::query`, for functions that compose inside a shader and
`pecania::kernels` for ready-made entry points. New whole-mesh operations
use a verb and `_mesh`. Pass storage pointers explicitly and put the
unchanged entry-point `ctx` last when required. Mesh indices identify
descriptors. Vertex, edge and face IDs are local to that mesh.

| Kind | Who calls it | Storage and synchronization |
|---|---|---|
| Local query such as `vertex_fan_next` | Any lane | Stable input, no barrier or shared scratch |
| Local write such as `flip_apply_one` | The lane assigned the selected quad | Disjoint writes, no barrier inside the call |
| Collective such as `summarize_mesh` or `flip_select` | Every lane in uniform control flow and the same order | Shared scratch or state as specified by the operation. Include lanes with no rows |

## Construct and validate

The [layout](../shaders/mesh/layout.wesl) starts with eight u32 words
and a table of 16-word descriptors. Each mesh needs two vertex IDs and
two incident face IDs per edge, three oriented edge words per triangle
and one incident edge seed per vertex. Reserve full capacities even when
the live counts are zero. A boundary vertex names its outgoing boundary
edge. An isolated vertex uses `INVALID`. Attribute bases count rows and
scratch bases count words.

Call [`build_mesh`](../shaders/mesh/build.wesl) on an empty descriptor.
Use two counts per mesh and three local vertex IDs per face. Construction
numbers edges by first use, checks directed sides and fans and commits
a nonempty build with one revision increment. Only `BUILD_OK` authorizes
use of the new topology. A refusal leaves the previous topology unchanged.

Validate disjoint ranges on the host. Run [`validate_mesh`](../shaders/topology/validate.wesl)
on external topology. For simplification and other operations that require
a simplicial surface, use `validate_mesh_with_rules` with `ValidationRules(false)`
to reject two opposing triangles on the same three vertices. The
[construction tests](../tests/niffer/mesh/build.test.wesl) show both policies.

## Attributes and constraints

Use `vertex_base + vertex`, `edge_base + edge`, `face_base + face` and
`3 * (face_base + face) + corner` for application-owned data. Query the
[incident fan](../shaders/mesh/query.wesl) to find an edge by endpoints.
Mark protected edges and vertices in the caller's buffers. The
[policy helpers](../shaders/edit/policy.wesl) compute affected rows and
corner permutations. Save old values before overwriting a source row.

## Query and edit

**Traversal.** Start a [vertex fan](../shaders/mesh/query.wesl) with
`vertex_fan_begin`. Call `vertex_fan_next` before consuming the first
edge. Consume a step only while `VERTEX_FAN_WALKING`. Check `face` before
indexing face data. The last edge of an open fan has `face == INVALID`.
Only `VERTEX_FAN_DONE` confirms completion. Handle `VERTEX_FAN_LIMIT` and `VERTEX_FAN_BROKEN`
separately and discard partial aggregates.

**Reduction.** Keep the descriptor and rows stable during a [summary](../README.md#count-one-mesh-per-workgroup).
The collective synchronizes its workgroup scratch. To order other lanes'
writes to the mesh in the same dispatch, call `storageBarrier()` after
earlier writes and before any later overwrite. Scratch can be reused
after return. A recorded shortfall persists for the workgroup's lifetime.
Storage reads affect [WGSL uniformity analysis](https://www.w3.org/TR/WGSL/#uniformity)
even if every lane gets the same result. Before branching around further
collectives, use a uniform decision such as Nibe's `broadcast_u32` from
lane zero. The [shader tests](../tests/niffer/mesh/summary.test.wesl) exercise
that branch and reuse the entire scratch allocation.

**Flip.** Import [`pecania::edit::flip`](../shaders/edit/flip.wesl)
for one pass with your own rule and attribute transfer. Give one group
exclusive write access to each edited mesh. Validate the layout and
topology first. For vertex and edge capacities V and E reserve
`V + ceil(V / 32)` atomic claim words, `16 + 6 * E` edit words and one
workgroup `FlipState`. The pass uses no Nibe reduction scratch. Check
attribute lengths, strides and disjointness separately. Order earlier
storage writes with `storageBarrier()`.

1. Call `flip_begin` to check the descriptor and scratch ranges, or
   `flip_begin_at` to also require an expected topology revision. Keep the
   returned batch unchanged. Visit each edge below `batch.desc.edge_count`
   once. Get a `flip_offer` and record a `flip_request`, even for a negative
   decision.
2. Call `flip_select`. It returns a candidate count after four rounds at
   most, with a fixed hash seed and full fan walks. Distribute the indices
   across lanes. Only a successful `flip_selected` authorizes a write.
   Snapshot the old attribute sources, call `flip_apply_one` exactly once
   per winner and transfer the values. Read only that quad's rows during
   transfer. Defer fan walks until after publication because another lane
   can change a neighboring face. The [UV example](../examples/shaders/workgroup.wesl)
   checks both endpoints and gathers all six corners before writing.
3. Call `flip_end` to synchronize the transfers and publish a changed
   revision once. Every lane gets the same seven-word `FlipReport`.
   The mesh and scratch are ready for reuse by this workgroup. Use a
   later ordered dispatch for another workgroup.

All lanes call all three phases, including on refusal when both loops
are empty. Store a fresh report per dispatched mesh independently of
the descriptor. Decode with Rust's `workgroup::FlipReport::from_bytes`.

| WESL status | Rust outcome | Meaning |
|---|---|---|
| `FLIP_COMMITTED` | `Committed` | Each request flipped, conflicted with a winner, remained `undecided` or would have duplicated an existing edge (`joined`) |
| `FLIP_REFUSED_LAYOUT` | `RefusedLayout` | Bad descriptor or scratch range. No changes |
| `FLIP_STALE` | `Stale` | The expected revision no longer matches. No changes |

Rebuild offers after changes. **Stop if no edges flipped.** With the
same topology and offers, the same requests will remain undecided. On a
[tetrahedron](../tests/niffer/edit/flip.test.wesl), four rounds reject four
duplicate edges and leave two requests undecided. Use `flip_select_with`
in place of `flip_select` to supply a round limit and hash seed before
the state and context arguments. Six rounds resolve all six requests in
this case. A limit of zero leaves every request undecided. Changing the seed
alone cannot guarantee progress.

For custom ranks, budgets or publication across multiple passes, use
[`edit::batch`](../shaders/edit/batch.wesl) and
[`edit::select`](../shaders/edit/select.wesl). These lower-level
functions require explicit descriptor checks, `flip_applied` after
individual writes, `flip_end` and caller-managed revision publication.
Keep the two calling sequences separate.
