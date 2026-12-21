//! Remove rows without renumbering the whole mesh. Fill
//! holes with surviving tail rows. Applications retaining identities
//! across edits can bind a separate handle table for each element kind.
//! All indices are local to one mesh and one kind.
import package::mesh::layout::{EditWords, INVALID};
import package::edit::compact::{RowMoves, move_source, move_destination};
import nibe_gpu::collectives::reduce::reduce_sum_u32;
import workgroup::scratch::scratch_max_missing;
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};

/// retired[i] names a deleted row. moved[i] is the old row to copy to
/// retired[i], or INVALID if the retired row itself was in the tail.
/// Unused slots are INVALID. Treat this value as immutable.
public struct RowRetirement {
    ok: bool,
    before: u32,
    after: u32,
    retired: vec3u,
    moved: vec3u,
}

/// Supply one to three distinct live row indices. Fill any unused
/// components with INVALID. Pair holes and surviving tail rows in
/// ascending order, independently of the order of the input.
public fn retire_rows(live: u32, erased: vec3u) -> RowRetirement {
    var out: RowRetirement;
    var ids = erased;
    for (var i = 0u; i < 2u; i++) {
        for (var j = i + 1u; j < 3u; j++) {
            let a = ids[i];
            let b = ids[j];
            ids[i] = min(a, b);
            ids[j] = max(a, b);
        }
    }
    let count = u32(ids.x != INVALID) + u32(ids.y != INVALID) + u32(ids.z != INVALID);
    if count == 0u || count > live { return out; }
    for (var i = 0u; i < count; i++) {
        if ids[i] >= live || (i > 0u && ids[i] == ids[i - 1u]) { return out; }
    }
    let after = live - count;
    var moved = vec3u(INVALID);
    var hole = 0u;
    for (var row = after; row < live; row++) {
        if all(ids != vec3u(row)) {
            moved[hole] = row;
            hole++;
        }
    }
    return RowRetirement(true, live, after, ids, moved);
}

/// Map an old index to its new row. Returns INVALID for a retired ID.
public fn remaining_row(plan: RowRetirement, old: u32) -> u32 {
    if !plan.ok || old >= plan.before || any(plan.retired == vec3u(old)) { return INVALID; }
    for (var i = 0u; i < 3u; i++) {
        if plan.moved[i] == old { return plan.retired[i]; }
    }
    return old;
}

/// Map a new row back to the original index. A reader at a destination
/// may safely fetch its own source before updating the destination.
/// Sources in the tail must stay untouched until all moves finish.
public fn source_row(plan: RowRetirement, row: u32) -> u32 {
    if !plan.ok || row >= plan.after { return INVALID; }
    for (var i = 0u; i < 3u; i++) {
        if plan.retired[i] == row { return plan.moved[i]; }
    }
    return row;
}

/// Handle scope includes the caller's batch instance, mesh and element
/// kind. ID INVALID denotes no handle. Generation INVALID marks a
/// saturated free ID, which requires a new scope before reuse.
public struct ElementHandle {
    id: u32,
    generation: u32,
}

/// Three scalar words per slot i: ID of row i, row of ID i, generation
/// of ID i. The row/ID permutation extends through the entire capacity,
/// including the free suffix. Live rows form a prefix.
public struct HandleTable {
    ok: bool,
    base: u32,
    capacity: u32,
}

/// base is a word offset, capacity is a row count.
public fn handle_table(words: EditWords, base: u32, capacity: u32) -> HandleTable {
    let limit = arrayLength(words);
    if base > limit || capacity > (limit - base) / 3u { return HandleTable(); }
    return HandleTable(true, base, capacity);
}

/// Collective. For a fresh scope pass old_capacity = 0. After relocating
/// a complete table into a larger binding pass the old capacity. Never
/// reset an existing generation while a handle can still be presented.
public fn initialize_handles(words: EditWords, t: HandleTable, old_capacity: u32, ctx: WorkgroupContext) {
    if t.ok && old_capacity <= t.capacity {
        for (var i = ctx.index; i < t.capacity - old_capacity; i += WORKGROUP_SIZE) {
            let id = old_capacity + i;
            let at = t.base + 3u * id;
            (*words)[at] = id;
            (*words)[at + 1u] = id;
            (*words)[at + 2u] = 0u;
        }
    }
    storageBarrier();
}

public fn row_handle(words: EditWords, t: HandleTable, live: u32, row: u32) -> ElementHandle {
    let none = ElementHandle(INVALID, 0u);
    if !t.ok || live > t.capacity || row >= live { return none; }
    let id = (*words)[t.base + 3u * row];
    if id >= t.capacity { return none; }
    let at = t.base + 3u * id;
    if (*words)[at + 1u] != row || (*words)[at + 2u] == INVALID { return none; }
    return ElementHandle(id, (*words)[at + 2u]);
}

public fn handle_row(words: EditWords, t: HandleTable, live: u32, key: ElementHandle) -> u32 {
    if !t.ok || live > t.capacity || key.id >= t.capacity || key.generation == INVALID { return INVALID; }
    let at = t.base + 3u * key.id;
    let row = (*words)[at + 1u];
    if row >= live || (*words)[at + 2u] != key.generation { return INVALID; }
    if (*words)[t.base + 3u * row] != key.id { return INVALID; }
    return row;
}

/// Before publishing appended rows, check the free prefix once. Saturated
/// IDs can never be reissued. If one blocks growth, create a fresh scope.
public fn can_append_handles(words: EditWords, t: HandleTable, before: u32, after: u32) -> bool {
    if !t.ok || after < before || after > t.capacity { return false; }
    for (var i = before; i < after; i++) {
        if row_handle(words, t, after, i).id == INVALID { return false; }
    }
    return true;
}

/// Preflight all tables and application data before any mutation. The
/// tables must already be valid permutations. Check the affected pairs
/// and refuse generation wrap, leaving every table unchanged.
public fn can_retire_handles(words: EditWords, t: HandleTable, plan: RowRetirement) -> bool {
    if !t.ok || !plan.ok || plan.before > t.capacity { return false; }
    for (var i = 0u; i < plan.before - plan.after; i++) {
        let key = row_handle(words, t, plan.before, plan.retired[i]);
        if key.id == INVALID { return false; }
        if plan.moved[i] != INVALID && row_handle(words, t, plan.before, plan.moved[i]).id == INVALID {
            return false;
        }
    }
    return true;
}

/// One lane under exclusive access from plan through publication. The plan must describe
/// the live prefix. Synchronize before publishing the new live counts.
/// Append only in a later edit. Free IDs already have new generations.
public fn retire_handles(words: EditWords, t: HandleTable, plan: RowRetirement) -> bool {
    if !can_retire_handles(words, t, plan) { return false; }
    for (var i = 0u; i < plan.before - plan.after; i++) {
        let row = plan.retired[i];
        retire_pair(words, t, row, plan.moved[i]);
    }
    return true;
}

// Distinct deletion/mover pairs update disjoint row IDs. Since the
// table is a permutation, their inverse and generation words are also
// distinct. Write individual words, never entire triples.
fn retire_pair(words: EditWords, t: HandleTable, row: u32, source: u32) {
    let dst = t.base + 3u * row;
    let dead = (*words)[dst];
    let inverse = t.base + 3u * dead + 1u;
    (*words)[inverse + 1u]++;
    if source != INVALID {
        let src = t.base + 3u * source;
        let id = (*words)[src];
        (*words)[dst] = id;
        (*words)[src] = dead;
        (*words)[inverse] = source;
        (*words)[t.base + 3u * id + 1u] = row;
    }
}

/// Collective. Preflight each table before applying ANY moves. The
/// existing table must be a permutation through its full capacity.
/// Verify all live rows, including surviving movers, against the inverse.
public fn can_move_handles(words: EditWords, t: HandleTable, p: RowMoves, ctx: WorkgroupContext) -> bool {
    var ok = t.ok && p.ok && p.before <= t.capacity;
    if ok {
        for (var i = ctx.index; i < p.before; i += WORKGROUP_SIZE) {
            if row_handle(words, t, p.before, i).id == INVALID { ok = false; }
        }
    }
    let bad = reduce_sum_u32(u32(!ok), ctx);
    let missing = scratch_max_missing(ctx);
    return bad == 0u && missing == 0u;
}

/// Collective. Call only for approved tables after all original handle
/// reads have finished. Each deletion owns its transposition, or just a
/// generation increment when the deleted row is already in the tail.
public fn move_handles(words: EditWords, t: HandleTable, scratch: EditWords, p: RowMoves, ctx: WorkgroupContext) {
    storageBarrier();
    for (var i = ctx.index; i < p.before; i += WORKGROUP_SIZE) {
        if move_destination(scratch, p, i) == INVALID {
            retire_pair(words, t, i, move_source(scratch, p, i));
        }
    }
    storageBarrier();
}
