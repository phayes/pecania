//! Track which faces need another visit after an edit. One workgroup owns a
//! list.
//! Membership is unique and order is unspecified. Use mesh-local face
//! IDs for all decisions and output addresses, never the append position.
//! A failed mark, invalid item or damaged count requires dirty_reset and
//! a full rebuild. Aggregate failures across lanes before making a uniform
//! decision. Never leave a collective early on a lane-local error.
import package::mesh::layout::{MeshWords, MeshDesc, INVALID};
import package::mesh::query::{
    vertex_fan_begin, vertex_fan_next, VERTEX_FAN_WALKING, VERTEX_FAN_DONE,
};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::collections::bitset::bitset_word_count;
import nibe_gpu::collections::device::bitset::{bitset_try_set, bitset_try_clear};
import nibe_gpu::collectives::broadcast::broadcast_u32;

private alias DirtyWords = ptr<storage, array<atomic<u32>>, read_write>;

public struct DirtyFaces {
    ok: bool,
    count: u32,
    bits: u32,
    items: u32,
    capacity: u32,
}

/// One count, a membership bit per face, and one ID slot per face.
/// INVALID on overflow. Size for the entire face capacity so that new
/// faces can be enqueued before publishing their counts.
public fn dirty_face_words(capacity: u32) -> u32 {
    let header = 1u + bitset_word_count(capacity);
    if capacity >= INVALID - header { return INVALID; }
    return header + capacity;
}

/// The caller assigns disjoint ranges. Use only with these same words.
public fn dirty_faces(words: DirtyWords, base: u32, capacity: u32) -> DirtyFaces {
    let n = dirty_face_words(capacity);
    if n == INVALID || base > arrayLength(words) || n > arrayLength(words) - base {
        return DirtyFaces(false,0u,0u,0u,0u);
    }
    return DirtyFaces(true, base, base + 1u, base + n - capacity, capacity);
}

/// Collective. Initialize once or discard everything before a full rebuild.
/// No other user may touch these words during initialization.
public fn dirty_reset(words: DirtyWords, q: DirtyFaces, ctx: WorkgroupContext) {
    storageBarrier();
    if q.ok {
        for (var i = ctx.index; i < q.items - q.count; i += WORKGROUP_SIZE) {
            atomicStore(&(*words)[q.count + i], 0u);
        }
    }
    storageBarrier();
}

/// Independent calls. The first mark reserves the only slot for f.
/// A duplicate still succeeds. The bitset bounds the count by capacity.
/// Finish all producers before calling dirty_count or reading any items.
public fn mark_face(words: DirtyWords, q: DirtyFaces, f: u32) -> bool {
    if !q.ok || f >= q.capacity { return false; }
    if bitset_try_set(words, q.bits, f) {
        let i = atomicAdd(&(*words)[q.count], 1u);
        if i >= q.capacity { return false; } // uninitialized or damaged
        atomicStore(&(*words)[q.items + i], f);
    }
    return true;
}

/// Independent calls after a position-only update or any other change to
/// a vertex that affects its incident faces. The topology must be stable.
/// On false discard the partial list and rebuild after correcting the input.
public fn mark_vertex_faces(
    words: DirtyWords, q: DirtyFaces, mesh: MeshWords, d: MeshDesc, vertex: u32,
) -> bool {
    if !q.ok || q.capacity < d.face_count { return false; }
    var fan = vertex_fan_begin(mesh, d, vertex, d.edge_count);
    while fan.state == VERTEX_FAN_WALKING {
        fan = vertex_fan_next(mesh, d, fan);
        if fan.face != INVALID && !mark_face(words, q, fan.face) { return false; }
    }
    return fan.state == VERTEX_FAN_DONE;
}

/// Collective. Take a stable count after this workgroup's writes. No
/// producers may run concurrently with a reader. INVALID on refusal.
public fn dirty_count(words: DirtyWords, q: DirtyFaces, ctx: WorkgroupContext) -> u32 {
    storageBarrier();
    var n = INVALID;
    if ctx.index == 0u && q.ok {
        let count = atomicLoad(&(*words)[q.count]);
        n = select(INVALID, count, count <= q.capacity);
    }
    return broadcast_u32(n, 0u, ctx);
}

/// Read only the prefix from dirty_count. Before reading mesh rows, check
/// that the face has been published and lies below the live face count.
public fn dirty_face_at(words: DirtyWords, q: DirtyFaces, i: u32) -> u32 {
    if !q.ok || i >= q.capacity { return INVALID; }
    let n = atomicLoad(&(*words)[q.count]);
    if n > q.capacity || i >= n { return INVALID; }
    let f = atomicLoad(&(*words)[q.items + i]);
    return select(INVALID, f, f < q.capacity);
}

/// Collective. After the last consumer, clear just the touched bits. If
/// retrying an idempotent consumer, leave the list intact and skip this
/// call. Corrupted lists require dirty_reset, not a retry.
/// No producers may run until this returns. Requires an initialized list.
public fn dirty_clear(words: DirtyWords, q: DirtyFaces, ctx: WorkgroupContext) {
    let n = dirty_count(words,q,ctx);
    if n != INVALID {
        for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
            let f = atomicLoad(&(*words)[q.items + i]);
            if f < q.capacity { _ = bitset_try_clear(words, q.bits, f); }
        }
        if ctx.index == 0u { atomicStore(&(*words)[q.count], 0u); }
    }
    storageBarrier();
}
