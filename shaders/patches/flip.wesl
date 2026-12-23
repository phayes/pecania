//! Compute the changes to a patch’s edges, faces and masks for one edge flip.
//! An edge flip changes how two triangles connect without moving any
//! vertices. It replaces their shared edge with the other diagonal of the
//! four-sided region they form. For triangles `a → b → c` and `b → a → d`,
//! flipping `a-b` to `c-d` gives `a → d → c` and `d → b → c`. The new
//! triangles keep the original winding (the order around each face).
//!
//! These helpers declare no bindings and never access your buffers. Load
//! each face's edges and each edge's endpoints from your own storage.
//!
//! ### Apply one flip to an editable patch
//!
//! Your kernel can test a condition, choose an edge and apply a flip in
//! one dispatch. `flip_writes` lists the changes to the patch data (the
//! arena) and the bits in the slot masks. Your kernel makes those changes.
//! See [`flip_consumer.wesl`](../../tests/shaders/flip_consumer.wesl) for
//! a complete example.
//!
//! 1. Look up the edge's patch in the edge owner table. Decode the patch
//!    record with `decode_record` from `patches::layout`.
//! 2. Find the two active faces sharing the edge. Pass the face that follows
//!    the stored edge direction (`runs_stored_order`) as `first` to `flip_quad`.
//!    Stop unless the returned status is `FLIP_DONE`.
//! 3. Check the interior mask for all four corners. Stop with
//!    `FLIP_NOT_INTERIOR` if any corner fails. If an active edge already
//!    joins `c` and `d`, stop with `FLIP_CONNECTED`.
//! 4. Use `free_bit` on the active mask words to find one inactive edge slot
//!    and two inactive face slots. If any are missing, stop with
//!    `FLIP_OUT_OF_CAPACITY`.
//! 5. Put the mesh-wide vertex IDs of `c` and `d` in `FlipSlots`. Call
//!    `flip_writes` and apply every entry exactly once.
//!
//!      ```wesl
//!        for (var i = 0u; i < FLIP_ARENA_WRITES; i++) {
//!            let w = writes.arena[i];
//!            arena[w.offset] = w.value;
//!        }
//!        for (var i = 0u; i < FLIP_MASK_UPDATES; i++) {
//!            let m = writes.masks[i];
//!            if (m.op == MASK_SET) { atomicOr(&masks[m.offset], m.bits); }
//!            else if (m.op == MASK_CLEAR) { atomicAnd(&masks[m.offset], ~m.bits); }
//!            else { atomicMax(&masks[m.offset], m.bits); }
//!        }
//!      ```
//!
//! 6. Update the maps so later edits can find the replacement edge and
//!    faces in their new slots. Call `map_set` from `patches::map` for each,
//!    passing the owning patch and mesh-wide IDs from `FlipSlots`.
//!
//! Finish all checks and choose all slots before writing. The entries do
//! not overlap, so you can apply them in any order. Skipping or repeating
//! an entry can corrupt the patch. Use plain stores for arena entries only
//! if no other invocation accesses those slots during the writes. Always
//! update masks atomically because other flips can change bits in the
//! same word.
//!
//! This procedure supports one flip per patch per dispatch.
//!
//! ### Flip several edges in one patch
//!
//! For a single dispatch, `patches::flip_pass` uses one workgroup per patch
//! to choose flips that share no corners. It updates each edge in place
//! with `flip_in_place_writes` and needs no free slots.
//!
//! To manage your own bindings and buffers, reserve separate slots for
//! each flip. Run `claim`, `reserve` and `commit` as three dispatches in
//! order, with one invocation per request in each. You can keep all
//! intermediate results on the GPU.
//!
//! Give each request a unique index, one status word and five slot indices.
//! Store the two original face slots first, then the replacement edge slot
//! and the two replacement face slots. Allocate one atomic claim word per
//! mesh vertex and clear all claim words to zero.
//!
//! 1. **Claim.** Run checks 1–3 above without changing the mesh. Record the
//!    reason for each rejection. For each valid request, save its face slots
//!    and use `atomicMax` to bid `flip_priority(index, seed)` on all four
//!    claim words, indexed by mesh-wide vertex ID. Set `FLIP_DONE` to mark
//!    the request as eligible. The mesh is still unchanged.
//! 2. **Reserve.** Rebuild each eligible request's quad from its saved face
//!    slots. Set `FLIP_LOST_CLAIM` unless it won all four corners. For each
//!    winner, reserve one inactive edge slot and two inactive face slots.
//!    Use `free_bit`, check patch capacity and set each active bit with
//!    `atomicOr`. You own a slot only if the returned word had that bit
//!    clear. If any reservation fails, release only this request's reserved
//!    slots and set `FLIP_OUT_OF_CAPACITY`. Clear no other bits in this stage.
//! 3. **Commit.** For each request still marked `FLIP_DONE`, reload the saved
//!    faces, call `flip_quad` and `flip_writes` using the reserved slots,
//!    apply all writes and update the maps as in step 6. Now `FLIP_DONE`
//!    means the flip succeeded.
//!
//! During reserve and commit, read only the request's own owner entry,
//! saved face rows and their edge rows when looking up the original mesh.
//! Scanning the patch can read data that other requests are changing.
//! Reserve all replacement slots before freeing the originals. Slots freed
//! in this batch become available to later batches.
//!
//! For a fixed seed, unique indices give unique priorities, so each corner
//! has at most one winner. List each edge only once. Retrying a duplicate
//! after a successful flip can flip the edge back.
//!
//! Requests marked `FLIP_LOST_CLAIM` or `FLIP_OUT_OF_CAPACITY` make no mesh
//! changes themselves. You can retry them with a different seed to vary
//! priorities. This cannot guarantee a win or supply missing slots.

import package::patches::layout::{
    PatchRecord, EDGE, FACE, used_offset, mask_word, face_edge_offset,
    edge_vertices_offset, global_edge_offset, global_face_offset, owner_offset,
};

/// Outcome codes for an edge flip. Callers may store these as status words.
public const FLIP_NOT_REQUESTED: u32 = 0u;
public const FLIP_DONE: u32 = 1u;
/// The edge has only one face, so there is no second diagonal.
public const FLIP_BOUNDARY: u32 = 2u;
/// Some face around one of the four vertices belongs to another patch.
public const FLIP_NOT_INTERIOR: u32 = 3u;
/// Vertices c and d are already joined by an edge; flipping would duplicate it.
public const FLIP_CONNECTED: u32 = 4u;
/// The two faces don't form a proper four-sided region: c equals d, or the
/// faces run the shared edge in the same direction.
public const FLIP_DEGENERATE: u32 = 5u;
/// Another flip claimed one of the same vertices first.
public const FLIP_LOST_CLAIM: u32 = 6u;
/// The patch had no free slot for the new edge or faces.
public const FLIP_OUT_OF_CAPACITY: u32 = 7u;
/// The requested edge ID is not an edge of the mesh.
public const FLIP_NOT_AN_EDGE: u32 = 8u;
/// A flip across patch borders was still waiting for its turn when the
/// batch's rounds ran out. It may be retried in a later batch.
public const FLIP_RETRY: u32 = 9u;

/// A face's three edges in winding order: edge IDs, and for each a flag that
/// is 1 when the face runs the edge against its stored vertex order.
public struct FaceEdges {
    edges: vec3<u32>,
    reversed: vec3<u32>,
}

/// The four-sided region around an edge, found by `flip_quad`.
/// `first` runs a -> b -> c and `second` runs b -> a -> d. `first_slot` and
/// `second_slot` are the positions (0, 1 or 2) of the shared edge in each
/// face's FaceEdges. `status` is FLIP_DONE when the region is valid, or
/// FLIP_DEGENERATE.
public struct FlipQuad {
    a: u32,
    b: u32,
    c: u32,
    d: u32,
    first_slot: u32,
    second_slot: u32,
    status: u32,
}

/// Returns true when `face` contains `edge` and runs it in the edge's stored
/// vertex order. Use it to choose which face to pass as `first` to `flip_quad`.
public fn runs_stored_order(face: FaceEdges, edge: u32) -> bool {
    for (var i = 0u; i < 3u; i++) {
        if (face.edges[i] == edge) { return face.reversed[i] == 0u; }
    }
    return false;
}

/// Finds the region that flipping `edge` would change. `first` and `second`
/// are the two faces on `edge`; `first_vertices` and `second_vertices` are the
/// stored endpoints of each face's three edges, in FaceEdges order. Returns
/// FLIP_DEGENERATE in `status` if either face doesn't contain `edge`, if both
/// run it in the same direction, or if c equals d.
///
/// Pass as `first` the face for which `runs_stored_order` is true. Then a -> b
/// is the edge's stored order, and the flip writes `first` as a -> d -> c and
/// `second` as d -> b -> c, starting at those corners. Swapping the faces
/// gives the same triangles, but each starts at a different corner.
public fn flip_quad(
    edge: u32,
    first: FaceEdges,
    first_vertices: array<vec2<u32>, 3>,
    second: FaceEdges,
    second_vertices: array<vec2<u32>, 3>,
) -> FlipQuad {
    var quad = FlipQuad(0u, 0u, 0u, 0u, 3u, 3u, FLIP_DEGENERATE);

    // Find the shared edge in each face.
    for (var i = 0u; i < 3u; i++) {
        if (first.edges[i] == edge) { quad.first_slot = i; }
        if (second.edges[i] == edge) { quad.second_slot = i; }
    }
    if (quad.first_slot == 3u || quad.second_slot == 3u) { return quad; }
    let i = quad.first_slot;
    let j = quad.second_slot;
    if (first.reversed[i] == second.reversed[j]) { return quad; }

    // In `first` the shared edge runs a -> b and the edge after next starts at c.
    // In `second` it runs b -> a and the edge after next starts at d.
    let ab = first_vertices[i];
    let forward = first.reversed[i] == 0u;
    quad.a = select(ab.y, ab.x, forward);
    quad.b = select(ab.x, ab.y, forward);
    let ca = first_vertices[(i + 2u) % 3u];
    quad.c = select(ca.y, ca.x, first.reversed[(i + 2u) % 3u] == 0u);
    let db = second_vertices[(j + 2u) % 3u];
    quad.d = select(db.y, db.x, second.reversed[(j + 2u) % 3u] == 0u);
    if (quad.c != quad.d) { quad.status = FLIP_DONE; }
    return quad;
}

// The two faces that replace `first` and `second` after a flip, for a valid
// `quad`. `new_edge` is the ID of the new edge. Pass `c_first` true when the
// new edge is stored as (quad.c, quad.d), false when stored as (quad.d, quad.c).
// Returns a -> d -> c, then d -> b -> c.
private fn flipped_faces(
    quad: FlipQuad,
    first: FaceEdges,
    second: FaceEdges,
    new_edge: u32,
    c_first: bool,
) -> array<FaceEdges, 2> {
    let i = quad.first_slot;
    let j = quad.second_slot;
    let bc = (i + 1u) % 3u;
    let ca = (i + 2u) % 3u;
    let ad = (j + 1u) % 3u;
    let db = (j + 2u) % 3u;
    // Direction flags for the new edge: d -> c in the first face, c -> d in the second.
    let dc_reversed = select(0u, 1u, c_first);
    let cd_reversed = 1u - dc_reversed;
    // a -> d (from second), d -> c (new edge), c -> a (from first).
    let adc = FaceEdges(
        vec3(second.edges[ad], new_edge, first.edges[ca]),
        vec3(second.reversed[ad], dc_reversed, first.reversed[ca]),
    );
    // d -> b (from second), b -> c (from first), c -> d (new edge).
    let dbc = FaceEdges(
        vec3(second.edges[db], first.edges[bc], new_edge),
        vec3(second.reversed[db], first.reversed[bc], cd_reversed),
    );
    return array(adc, dbc);
}

/// Number of entries in FlipInPlaceWrites.
public const FLIP_IN_PLACE_WRITES: u32 = 14u;

/// Everything a flip writes when it reuses its own slots: the edge's two
/// endpoints, then the two faces' edge rows.
public struct FlipInPlaceWrites {
    arena: array<ArenaWrite, 14>,
}

/// Returns the writes that flip `edge` in patch `r` by rewriting its own edge
/// and face slots, for a valid `quad` from `flip_quad`. `first_face` and
/// `second_face` are the slots of `first` and `second`, in the order passed
/// to `flip_quad`. `global_c` and `global_d` are the mesh-wide vertex IDs of
/// `quad.c` and `quad.d`; the edge stores the one with the smaller ID first.
///
/// The edge and faces keep their slots and mesh-wide IDs: `first_face`
/// becomes a -> d -> c and `second_face` becomes d -> b -> c. Masks, owner
/// tables, used counts and mesh-wide IDs stay as they are, so the flip needs
/// no free slots. No other invocation may read or write these three slots,
/// or the edges of the two faces, while the writes are applied. The entries
/// don't overlap and may be applied in any order.
public fn flip_in_place_writes(
    r: PatchRecord,
    edge: u32,
    first_face: u32,
    second_face: u32,
    quad: FlipQuad,
    first: FaceEdges,
    second: FaceEdges,
    global_c: u32,
    global_d: u32,
) -> FlipInPlaceWrites {
    var out: FlipInPlaceWrites;
    let c_first = global_c < global_d;
    let ev = edge_vertices_offset(r, edge);
    out.arena[0] = ArenaWrite(ev, select(quad.d, quad.c, c_first));
    out.arena[1] = ArenaWrite(ev + 1u, select(quad.c, quad.d, c_first));
    let faces = flipped_faces(quad, first, second, edge, c_first);
    let slots = array(first_face, second_face);
    var n = 2u;
    for (var f = 0u; f < 2u; f++) {
        for (var i = 0u; i < 3u; i++) {
            let at = face_edge_offset(r, slots[f], i);
            out.arena[n] = ArenaWrite(at, faces[f].edges[i]); n++;
            out.arena[n] = ArenaWrite(at + 1u, faces[f].reversed[i]); n++;
        }
    }
    return out;
}

/// Returns a repeatable, shuffled priority for a request. Higher values win
/// shared corners. With a fixed `seed`, distinct request indices have
/// distinct priorities; changing the seed can change which requests win.
public fn flip_priority(index: u32, seed: u32) -> u32 {
    var x = index ^ seed;
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

/// One arena word to store.
public struct ArenaWrite {
    offset: u32,
    value: u32,
}

/// How a MaskUpdate changes its word.
/// MASK_SET: atomicOr with `bits`. MASK_CLEAR: atomicAnd with `~bits`.
/// MASK_MAX: atomicMax with `bits`, for used-slot counts.
public const MASK_SET: u32 = 0u;
public const MASK_CLEAR: u32 = 1u;
public const MASK_MAX: u32 = 2u;

/// One mask-buffer word to update atomically.
public struct MaskUpdate {
    offset: u32,
    bits: u32,
    op: u32,
}

public const FLIP_ARENA_WRITES: u32 = 37u;
public const FLIP_MASK_UPDATES: u32 = 14u;

/// Everything one flip writes. Apply every entry; see the rules above.
public struct FlipWrites {
    arena: array<ArenaWrite, 37>,
    masks: array<MaskUpdate, 14>,
}

/// The local slots a flip frees and fills, and the global IDs it carries over.
/// `edge`, `first` and `second` are the old edge and its two faces, in the
/// order passed to `flip_quad`. `new_edge`, `new_first` and `new_second` are
/// inactive slots picked by the caller, all different. `global_edge`,
/// `global_first` and `global_second` are the global IDs stored at the old
/// slots. The new edge and faces keep them. `global_c` and `global_d` are the
/// mesh-wide vertex IDs of `quad.c` and `quad.d`; the new edge stores the one
/// with the smaller ID first.
public struct FlipSlots {
    edge: u32,
    first: u32,
    second: u32,
    new_edge: u32,
    new_first: u32,
    new_second: u32,
    global_edge: u32,
    global_first: u32,
    global_second: u32,
    global_c: u32,
    global_d: u32,
}

/// Returns the lowest clear bit (0-31) of an active-mask word, or 32 if every
/// bit is set. Bits past the patch's capacity may read as clear, so compare
/// the slot with the record's capacity before using it.
public fn free_bit(word: u32) -> u32 {
    let bit = firstTrailingBit(~word);
    return select(bit, 32u, bit == 0xffffffffu);
}

/// Returns the writes that commit a checked flip in patch `r`.
/// `edge_owners` and `face_owners` are the arena offsets of the edge and face
/// owner tables (the words at OWNERS_WORD + EDGE and OWNERS_WORD + FACE).
/// `quad`, `first` and `second` are as passed to and returned by `flip_quad`.
public fn flip_writes(
    r: PatchRecord,
    edge_owners: u32,
    face_owners: u32,
    quad: FlipQuad,
    first: FaceEdges,
    second: FaceEdges,
    slots: FlipSlots,
) -> FlipWrites {
    const INVALID: u32 = 0xffffffffu;
    var out: FlipWrites;
    var n = 0u;
    let c_first = slots.global_c < slots.global_d;
    let new_faces = flipped_faces(quad, first, second, slots.new_edge, c_first);
    let old_faces = array(slots.first, slots.second);
    let new_slots = array(slots.new_first, slots.new_second);
    let globals = array(slots.global_first, slots.global_second);

    // Clear the old edge's and faces' rows and IDs.
    let old_ev = edge_vertices_offset(r, slots.edge);
    out.arena[n] = ArenaWrite(old_ev, INVALID); n++;
    out.arena[n] = ArenaWrite(old_ev + 1u, INVALID); n++;
    out.arena[n] = ArenaWrite(global_edge_offset(r, slots.edge), INVALID); n++;
    for (var f = 0u; f < 2u; f++) {
        for (var i = 0u; i < 3u; i++) {
            let at = face_edge_offset(r, old_faces[f], i);
            out.arena[n] = ArenaWrite(at, INVALID); n++;
            out.arena[n] = ArenaWrite(at + 1u, INVALID); n++;
        }
        out.arena[n] = ArenaWrite(global_face_offset(r, old_faces[f]), INVALID); n++;
    }

    // Store the new edge c-d in ascending global vertex order, and point its
    // owner entry at the new slot.
    let new_ev = edge_vertices_offset(r, slots.new_edge);
    out.arena[n] = ArenaWrite(new_ev, select(quad.d, quad.c, c_first)); n++;
    out.arena[n] = ArenaWrite(new_ev + 1u, select(quad.c, quad.d, c_first)); n++;
    out.arena[n] = ArenaWrite(global_edge_offset(r, slots.new_edge), slots.global_edge); n++;
    out.arena[n] = ArenaWrite(owner_offset(edge_owners, slots.global_edge) + 1u, slots.new_edge); n++;

    // Store the new faces under the old faces' global IDs.
    for (var f = 0u; f < 2u; f++) {
        for (var i = 0u; i < 3u; i++) {
            let at = face_edge_offset(r, new_slots[f], i);
            out.arena[n] = ArenaWrite(at, new_faces[f].edges[i]); n++;
            out.arena[n] = ArenaWrite(at + 1u, new_faces[f].reversed[i]); n++;
        }
        out.arena[n] = ArenaWrite(global_face_offset(r, new_slots[f]), globals[f]); n++;
        out.arena[n] = ArenaWrite(owner_offset(face_owners, globals[f]) + 1u, new_slots[f]); n++;
    }

    // Swap the active and owned bits from the old slots to the new ones, and
    // raise the used-slot counts to cover the new slots.
    var m = 0u;
    let kinds = array(EDGE, FACE, FACE);
    let freed = array(slots.edge, slots.first, slots.second);
    let filled = array(slots.new_edge, slots.new_first, slots.new_second);
    for (var k = 0u; k < 3u; k++) {
        let kind_masks = array(r.active_masks[kinds[k]], r.owned_masks[kinds[k]]);
        for (var j = 0u; j < 2u; j++) {
            out.masks[m] = MaskUpdate(mask_word(kind_masks[j], freed[k]), 1u << (freed[k] % 32u), MASK_CLEAR); m++;
            out.masks[m] = MaskUpdate(mask_word(kind_masks[j], filled[k]), 1u << (filled[k] % 32u), MASK_SET); m++;
        }
    }
    out.masks[m] = MaskUpdate(used_offset(r, EDGE), slots.new_edge + 1u, MASK_MAX); m++;
    out.masks[m] = MaskUpdate(used_offset(r, FACE), max(slots.new_first, slots.new_second) + 1u, MASK_MAX);
    return out;
}
