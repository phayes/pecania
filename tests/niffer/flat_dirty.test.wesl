import mopmesh::workgroup::layout::{mesh_desc, INVALID};
import mopmesh::workgroup::dirty::{
    dirty_face_words, dirty_faces, dirty_reset, mark_face, mark_vertex_faces, dirty_count,
    dirty_face_at, dirty_clear,
};
import mopmesh::workgroup::query::face_corners;
import package::flat_support::build_mesh;
import workgroup::context::{WorkgroupContext, WORKGROUP_SIZE};

@group(1) @binding(0) var<storage, read_write> words: array<atomic<u32>>;
@group(1) @binding(1) var<storage, read_write> mesh: array<u32>;
@group(1) @binding(2) var<storage, read_write> tris: array<u32>;
@group(1) @binding(3) var<storage, read_write> values: array<u32>;

@buffer(words, 8u, 777u)
@expects(1u)
fn test_layout_checks_ranges_and_empty_lists(ctx: WorkgroupContext) -> u32 {
    let bad = dirty_faces(&words, 1u, 6u);
    let huge = dirty_faces(&words, INVALID, 2u);
    let empty = dirty_faces(&words, 7u, 0u);
    let past = dirty_faces(&words, 8u, 0u);
    dirty_reset(&words,bad,ctx);
    dirty_reset(&words,empty,ctx);
    let first = dirty_count(&words,bad,ctx);
    let second = dirty_count(&words,empty,ctx);
    dirty_clear(&words,empty,ctx);
    if bad.ok || huge.ok || !empty.ok || past.ok || first != INVALID || second != 0u { return 0u; }
    if mark_face(&words,bad,0u) || mark_face(&words,empty,0u) { return 0u; }
    if dirty_face_words(INVALID) != INVALID || dirty_face_words(33u) != 36u { return 0u; }
    return select(0u, 1u, dirty_face_at(&words,empty,0u) == INVALID && atomicLoad(&words[6]) == 777u);
}

@buffer(words, 549u, 777u)
@expects(1u)
fn test_duplicates_scratch_boundaries_and_reuse(ctx: WorkgroupContext) -> u32 {
    let q = dirty_faces(&words,1u,529u);
    dirty_reset(&words,q,ctx);
    var ok = q.ok;
    for (var i = ctx.index; i < 529u; i += WORKGROUP_SIZE) {
        let a = mark_face(&words,q,i);
        let b = mark_face(&words,q,528u-i);
        ok = ok && a && b;
    }
    let repeat = mark_face(&words,q,32u);
    let first = dirty_count(&words,q,ctx);
    let saved = dirty_count(&words,q,ctx);
    var sum = 0u;
    for (var i = 0u; i < 529u; i++) {
        let f = dirty_face_at(&words,q,i);
        ok = ok && f < 529u;
        sum += f;
    }
    let past = mark_face(&words,q,529u);
    dirty_clear(&words,q,ctx);
    let n = dirty_count(&words,q,ctx);
    let a = mark_face(&words,q,31u);
    let b = mark_face(&words,q,32u);
    let c = mark_face(&words,q,528u);
    let second = dirty_count(&words,q,ctx);
    let total = dirty_face_at(&words,q,0u)+dirty_face_at(&words,q,1u)+dirty_face_at(&words,q,2u);
    return select(0u, 1u, ok && repeat && !past && first == 529u && first == saved
        && sum == 528u*529u/2u && n == 0u && a && b && c && second == 3u && total == 591u
        && dirty_face_at(&words,q,3u) == INVALID && atomicLoad(&words[0]) == 777u && atomicLoad(&words[548]) == 777u);
}

fn grid() {
    var f = 0u;
    for (var y = 0u; y < 3u; y++) {
        for (var x = 0u; x < 3u; x++) {
            let a = x + 4u*y;
            let t = array(a,a+1u,a+4u,a+1u,a+5u,a+4u);
            for (var i = 0u; i < 6u; i++) { tris[6u*f+i] = t[i]; }
            f++;
        }
    }
    // Vertex 16 is isolated. A scalar height lives at every vertex.
    build_mesh(&mesh, &tris, 18u, 17u);
    for (var i = 0u; i < 17u; i++) { values[i] = 0u; }
}

// Incrementally update the sum of the three heights over each triangle.
// An open and a closed fan overlap. The isolated vertex needs no work.
@buffer(words, 32u, 777u)
@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 64u, 0u)
@buffer(values, 64u, 0u)
@setup(grid)
@expects(1u)
fn test_position_only_changes_update_exactly_the_affected_faces(ctx: WorkgroupContext) -> u32 {
    let d = mesh_desc(&mesh,0u);
    let q = dirty_faces(&words,2u,d.face_capacity);
    dirty_reset(&words,q,ctx);
    if ctx.index == 0u { values[1] = 19u; values[5] = 41u; values[16] = 10u; }
    let a = mark_vertex_faces(&words,q,&mesh,d,1u);
    let b = mark_vertex_faces(&words,q,&mesh,d,5u);
    let c = mark_vertex_faces(&words,q,&mesh,d,16u);
    let invalid = mark_vertex_faces(&words,q,&mesh,d,17u);
    let n = dirty_count(&words,q,ctx);
    for (var i = ctx.index; i < min(n,18u); i += WORKGROUP_SIZE) {
        let f = dirty_face_at(&words,q,i);
        if f < 18u {
            let v = face_corners(&mesh,d,f);
            values[17u+f] = values[v.x]+values[v.y]+values[v.z];
            values[35u+f] += 1u;
        }
    }
    dirty_clear(&words,q,ctx);
    let after = dirty_count(&words,q,ctx);
    var count = 0u;
    var ok = a && b && c && !invalid && after == 0u;
    for (var f = 0u; f < 18u; f++) {
        let expected = values[tris[3u*f]] + values[tris[3u*f+1u]] + values[tris[3u*f+2u]];
        let changed = select(0u,1u,expected != 0u);
        count += changed;
        ok = ok && values[17u+f] == expected && values[35u+f] == changed;
    }
    return select(0u,1u,ok && n == count && n < 18u);
}

// Catch stale bits, failed marks, poisoned count and item storage.
// Two independent queues share a single allocation.
@buffer(words, 42u, 777u)
@expects(1u)
fn test_damaged_lists_require_reset_and_clear_releases_every_bit(ctx: WorkgroupContext) -> u32 {
    let q = dirty_faces(&words,1u,33u);
    let other = dirty_faces(&words,38u,1u);
    dirty_reset(&words,q,ctx);
    dirty_reset(&words,other,ctx);
    let kept = mark_face(&words,other,0u);
    let bad = mark_face(&words,q,INVALID);
    if ctx.index == 0u { atomicStore(&words[q.count],34u); }
    let over = dirty_count(&words,q,ctx);
    let missing = dirty_face_at(&words,q,0u);
    dirty_reset(&words,q,ctx);
    if ctx.index == 0u {
        _ = mark_face(&words,q,32u);
        atomicStore(&words[q.items],33u);
    }
    let n = dirty_count(&words,q,ctx);
    let poison = dirty_face_at(&words,q,0u);
    dirty_reset(&words,q,ctx);
    var ok = !bad && over == INVALID && missing == INVALID && n == 1u && poison == INVALID && kept;
    for (var round = 0u; round < 12u; round++) {
        for (var i = ctx.index; i < 33u; i += WORKGROUP_SIZE) {
            let marked = mark_face(&words,q,i);
            ok = ok && marked;
        }
        let full = dirty_count(&words,q,ctx);
        dirty_clear(&words,q,ctx);
        let empty = dirty_count(&words,q,ctx);
        ok = ok && full == 33u && empty == 0u
            && atomicLoad(&words[q.bits]) == 0u && atomicLoad(&words[q.bits+1u]) == 0u;
        storageBarrier();
    }
    let other_n = dirty_count(&words,other,ctx);
    return select(0u,1u,ok && other_n == 1u && dirty_face_at(&words,other,0u) == 0u
        && atomicLoad(&words[0]) == 777u && atomicLoad(&words[37]) == 777u && atomicLoad(&words[41]) == 777u);
}
