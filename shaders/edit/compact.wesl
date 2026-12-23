//! Find new row numbers after a batch of deletions. The caller owns disjoint
//! temporary storage of two words per original live row. A single workgroup
//! operates on each range, with at least WORKGROUP_SIZE free ordinary scratch
//! words. No persistent data changes until the caller starts gathering rows.
import package::mesh::layout::{EditWords, INVALID};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::allocate::allocate_ranges_ordered;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import nibe_gpu::collectives::reduce::reduce_sum_u32;

public struct Deletions {
    ok: bool,
    base: u32,
    before: u32,
}

public struct RowMoves {
    ok: bool,
    base: u32,
    before: u32,
    after: u32,
}

/// Collective. Clear prior marks and prepare the identity permutation.
public fn begin_deletions(words: EditWords, base: u32, before: u32, ctx: WorkgroupContext) -> Deletions {
    let length = arrayLength(words);
    let ok = base <= length && before <= (length - base) / 2u;
    if ok {
        for (var i = ctx.index; i < before; i += WORKGROUP_SIZE) {
            (*words)[base + i] = i;
            (*words)[base + before + i] = i;
        }
    }
    storageBarrier();
    return Deletions(ok, base, before);
}

/// Per lane. Give each deleted row exactly one writer. Pass only valid
/// live indices. The plan remains private until finish_deletions returns.
public fn mark_deleted(words: EditWords, p: Deletions, row: u32) {
    if p.ok && row < p.before { (*words)[p.base + row] = INVALID; }
}

/// Collective. Match increasing holes below 'after' with increasing
/// surviving rows in [after,before). Pairing is independent of lane count,
/// bid order and the order in which the rows were marked.
public fn finish_deletions(words: EditWords, p: Deletions, ctx: WorkgroupContext) -> RowMoves {
    if broadcast_u32(u32(p.ok), 0u, ctx) == 0u { return RowMoves(); }
    let n = broadcast_u32(p.before, 0u, ctx);
    let dst = p.base;
    let src = p.base + n;
    storageBarrier();
    var deleted = 0u;
    for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
        deleted += u32((*words)[dst + i] == INVALID);
    }
    let k = reduce_sum_u32(deleted, ctx);
    // Reduction and ordered scans each reserve exactly WORKGROUP_SIZE
    // words, releasing them before the next call. Refuse before indexing
    // storage with any scratch-dependent value on a short allocation.
    if scratch_max_missing(ctx) != 0u { return RowMoves(); }
    let after = n - k;
    if k == 0u || k == n { return RowMoves(true, dst, n, after); }

    // The inverse map's tail is unused. Borrow it for the ordered list
    // of surviving source rows, one distinct entry per flag.
    var total = 0u;
    for (var tile = after; tile < n; tile += WORKGROUP_SIZE) {
        let old = tile + ctx.index;
        let alive = old < n && (*words)[dst + old] != INVALID;
        let a = allocate_ranges_ordered(u32(alive), ctx);
        if alive { (*words)[src + after + total + a.offset] = old; }
        total += a.total;
    }
    storageBarrier();
    // Now all dst reads are below 'after' and all dst writes above or
    // at it. In the inverse map the reads and writes are reversed.
    total = 0u;
    for (var tile = 0u; tile < after; tile += WORKGROUP_SIZE) {
        let row = tile + ctx.index;
        let hole = row < after && (*words)[dst + row] == INVALID;
        let a = allocate_ranges_ordered(u32(hole), ctx);
        if hole {
            let old = (*words)[src + after + total + a.offset];
            (*words)[src + row] = old;
            (*words)[dst + old] = row;
        }
        total += a.total;
    }
    storageBarrier();
    return RowMoves(true, dst, n, after);
}

/// These lookups require a completed plan with unmodified storage.
/// A deleted row has no destination. The free tail has no source.
public fn move_destination(words: EditWords, p: RowMoves, old: u32) -> u32 {
    if !p.ok || old >= p.before { return INVALID; }
    return (*words)[p.base + old];
}

public fn move_source(words: EditWords, p: RowMoves, row: u32) -> u32 {
    if !p.ok || row >= p.after { return INVALID; }
    return (*words)[p.base + p.before + row];
}
