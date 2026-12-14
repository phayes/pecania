import mopmesh::workgroup::compact::{begin_deletions, mark_deleted, finish_deletions, move_destination, move_source};
import mopmesh::workgroup::retire::{can_move_handles, move_handles};
import nibe_gpu::collectives::broadcast::broadcast_u32;
import mopmesh::workgroup::layout::INVALID;
import mopmesh::workgroup::retire::{
    RowRetirement, retire_rows, source_row, remaining_row, ElementHandle, HandleTable,
    handle_table, initialize_handles, row_handle, handle_row, can_retire_handles, can_append_handles, retire_handles,
};
import workgroup::context::{WorkgroupContext, WORKGROUP_SIZE};

@group(1) @binding(0) var<storage, read_write> words: array<u32>;

@expects(1u)
fn test_holes_are_sorted_and_tail_deletes_do_not_move() -> u32 {
    let p = retire_rows(8u, vec3u(7u, 2u, 0u));
    if !p.ok || p.after != 5u || any(p.retired != vec3u(0u,2u,7u))
        || any(p.moved != vec3u(5u,6u,INVALID)) { return 0u; }
    let q = retire_rows(8u, vec3u(2u,0u,7u));
    for (var i = 0u; i < 8u; i++) {
        let row = remaining_row(p, i);
        if row != remaining_row(q,i) || (row == INVALID) != any(p.retired == vec3u(i)) { return 0u; }
        if row != INVALID && source_row(p, row) != i { return 0u; }
    }
    return u32(source_row(p, 5u) == INVALID && remaining_row(p, INVALID) == INVALID);
}

@expects(1u)
fn test_invalid_row_plans_and_maximum_count() -> u32 {
    let bad = retire_rows(4u, vec3u(2u, INVALID, 2u));
    let tail = retire_rows(INVALID, vec3u(0u,INVALID,INVALID));
    let all_gone = retire_rows(3u, vec3u(2u,1u,0u));
    return u32(!bad.ok && !retire_rows(0u, vec3u(INVALID)).ok
        && !retire_rows(2u, vec3u(0u,1u,2u)).ok
        && !retire_rows(6u, vec3u(INVALID, 6u, INVALID)).ok
        && all_gone.ok && all_gone.after == 0u && source_row(all_gone, 0u) == INVALID
        && remaining_row(tail, INVALID - 1u) == 0u && source_row(tail,0u) == INVALID - 1u);
}

fn permutation(t: HandleTable) -> bool {
    for (var i = 0u; i < t.capacity; i++) {
        let h = row_handle(&words, t, t.capacity, i);
        if h.id == INVALID || handle_row(&words, t, t.capacity, h) != i { return false; }
    }
    return true;
}

@buffer(words, 35u, 0xdeadbeefu)
@expects(1u)
fn test_freed_ids_move_reappear_and_grow_without_resurrection(ctx: WorkgroupContext) -> u32 {
    let t = handle_table(&words, 1u, 8u);
    initialize_handles(&words, t, 0u, ctx);
    let p = retire_rows(8u, vec3u(0u, 7u, 2u));
    let q = retire_rows(5u, vec3u(INVALID, 0u, INVALID));
    if ctx.index == 0u {
        _ = retire_handles(&words, t, p);
        // Original ID 5 moved to row 0. Retire it by its new row.
        _ = retire_handles(&words, t, q);
    }
    storageBarrier();
    let grown = handle_table(&words, 1u, 11u);
    initialize_handles(&words, grown, 8u, ctx);
    if !permutation(grown) || words[0] != 0xdeadbeefu || words[34] != 0xdeadbeefu { return 0u; }
    if row_handle(&words, grown, 4u, 4u).id != INVALID { return 0u; }
    for (var i = 0u; i < 11u; i++) {
        let now = handle_row(&words, grown, 11u, ElementHandle(i, 0u));
        let dead = i == 0u || i == 2u || i == 5u || i == 7u;
        if dead != (now == INVALID) { return 0u; }
        if dead && handle_row(&words, grown, 11u, ElementHandle(i, 1u)) == INVALID { return 0u; }
    }
    return u32(handle_row(&words, grown, 4u, ElementHandle(4u, 0u)) == 0u
        && handle_row(&words, grown, 4u, ElementHandle(6u, 0u)) == 2u
        && handle_row(&words, grown, 11u, ElementHandle(5u, 1u)) == 4u);
}

@buffer(words, 18u, 0u)
@expects(1u)
fn test_late_wrap_or_broken_inverse_refuses_without_prefix_writes(ctx: WorkgroupContext) -> u32 {
    let t = handle_table(&words, 0u, 6u);
    initialize_handles(&words, t, 0u, ctx);
    let p = retire_rows(6u, vec3u(0u,1u,5u));
    if ctx.index == 0u {
        words[17] = INVALID;
        _ = retire_handles(&words, t, p);
    }
    storageBarrier();
    let valid = !can_retire_handles(&words, t, p) && !permutation(t)
        && row_handle(&words, t, 6u, 0u).id == 0u
        && handle_row(&words, t, 6u, ElementHandle(5u, INVALID)) == INVALID;
    storageBarrier();
    if ctx.index == 0u {
        words[17] = 0u;
        words[13] = 1u; // damage inverse of the final mover
        _ = retire_handles(&words, t, p);
    }
    storageBarrier();
    return u32(valid && !can_retire_handles(&words, t, p)
        && words[0] == 0u && words[2] == 0u && words[3] == 1u
        && !handle_table(&words, 1u, 6u).ok
        && !handle_table(&words, INVALID, 1u).ok
        && !handle_table(&words, 0u, INVALID).ok);
}

@buffer(words, 21u, 0u)
@expects(1u)
fn test_saturated_generation_never_returns_to_the_live_prefix(ctx: WorkgroupContext) -> u32 {
    let t = handle_table(&words, 0u, 5u);
    initialize_handles(&words, t, 0u, ctx);
    if ctx.index == 0u {
        words[5] = INVALID - 1u;
        _ = retire_handles(&words, t, retire_rows(5u, vec3u(1u, INVALID, INVALID)));
    }
    storageBarrier();
    let grown = handle_table(&words, 0u, 7u);
    initialize_handles(&words, grown, 5u, ctx);
    return u32(can_append_handles(&words, grown, 4u, 4u)
        && !can_append_handles(&words, grown, 4u, 5u)
        && !can_append_handles(&words, grown, 4u, 7u)
        && !can_append_handles(&words, grown, 5u, 4u)
        && !can_append_handles(&words, grown, 5u, 8u)
        && handle_row(&words, grown, 7u, ElementHandle(1u, INVALID - 1u)) == INVALID
        && handle_row(&words, grown, 7u, ElementHandle(1u, INVALID)) == INVALID
        && handle_row(&words, grown, 4u, ElementHandle(4u, 0u)) == 1u);
}

@group(1) @binding(1) var<storage, read_write> moves: array<u32>;

// Span more than one tile at every lane count. Reuse the scratch after
// deleting the complementary set. Verify both maps and every generation.
@buffer(words,771u,0xffffffffu)
@buffer(moves,516u,0xdeadbeefu)
@expects(true)
fn test_compaction_reuse_and_stale_handles(ctx: WorkgroupContext) -> bool {
    let n = 257u;
    let t = handle_table(&words,0u,n);
    initialize_handles(&words,t,0u,ctx);
    let short = begin_deletions(&moves,3u,n,ctx);
    let rejected = finish_deletions(&moves,short,ctx);
    let trial = begin_deletions(&moves,1u,n,ctx);
    for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
        if i%3u != 0u { mark_deleted(&moves,trial,i); }
    }
    let discarded = finish_deletions(&moves,trial,ctx);
    storageBarrier();
    let marks = begin_deletions(&moves,1u,n,ctx);
    for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
        if i%3u == 0u { mark_deleted(&moves,marks,i); }
    }
    let plan = finish_deletions(&moves,marks,ctx);
    let ready = can_move_handles(&words,t,plan,ctx);
    if broadcast_u32(u32(ready),0u,ctx) == 1u {
        move_handles(&words,t,&moves,plan,ctx);
    }
    if !ready || rejected.ok || !discarded.ok || discarded.after != 86u || plan.after != 171u
        || moves[0] != 0xdeadbeefu || moves[515] != 0xdeadbeefu { return false; }
    for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
        let dest = move_destination(&moves,plan,i);
        let src = move_source(&moves,plan,i);
        let dead = i%3u == 0u;
        if dead != (dest == INVALID) || (src == INVALID) != (i >= plan.after) { return false; }
        if !dead && (move_source(&moves,plan,dest) != i || (i < plan.after && dest != i)) { return false; }
        if dead && i < plan.after && src != 172u+i/3u+i/6u { return false; }
        if handle_row(&words,t,plan.after,ElementHandle(i,0u)) != dest { return false; }
        if handle_row(&words,t,n,ElementHandle(i,u32(dead))) == INVALID { return false; }
    }
    return true;
}
