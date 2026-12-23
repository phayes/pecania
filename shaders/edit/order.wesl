//! Sort proposed edits by key to decide priority and reserve space.
//! One workgroup, four ordinary storage words per original item. The
//! application chooses where the disjoint scratch segment lives.
import package::mesh::layout::{EditWords, INVALID};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::collectives::broadcast::broadcast_u32;

public struct EditKeys {
    ok: bool,
    ranked: bool,
    count: u32,
    base: u32,
}

/// Only a completed order may be passed to claims or position lookups.
public struct EditOrder {
    ok: bool,
    ranked: bool,
    count: u32,
    items: u32,
    ranks: u32,
}

/// The identity order needs no storage. Otherwise reserve four words per
/// item. Range checks cover the binding. The caller must keep this segment
/// separate from other meshes and from flags, statuses and live data.
public fn edit_keys(words: EditWords, base: u32, count: u32, ranked: bool) -> EditKeys {
    if !ranked { return EditKeys(true, false, count, 0u); }
    let size = arrayLength(words);
    if base > size || count > (size - base) / 4u { return EditKeys(); }
    return EditKeys(true, true, count, base);
}

/// Write one key per item, including ineligible items, before sorting.
public fn set_edit_key(words: EditWords, order: EditKeys, item: u32, key: vec2u) {
    if order.ranked && item < order.count {
        (*words)[order.base + 2u * item] = key.x;
        (*words)[order.base + 2u * item + 1u] = key.y;
    }
}

// Descending (priority, stable tie key, local ID), like flip_select_ranked.
// Including the ID makes every merge position unique for all key values.
fn precedes(words: EditWords, keys: u32, a: u32, b: u32) -> bool {
    let x = keys + 2u * a;
    let y = keys + 2u * b;
    if (*words)[x] != (*words)[y] { return (*words)[x] > (*words)[y]; }
    if (*words)[x + 1u] != (*words)[y + 1u] { return (*words)[x + 1u] > (*words)[y + 1u]; }
    return a > b;
}

/// Collective. Use the returned order for lookups. The two halves of
/// each merge are sorted by induction. An item's position is the number
/// before it in its own half plus the number before it in the other half.
/// All lanes read one complete level and write the next to separate rows.
public fn sort_edits(words: EditWords, order: EditKeys, ctx: WorkgroupContext) -> EditOrder {
    let n = broadcast_u32(select(0u, order.count, order.ranked), 0u, ctx);
    if n == 0u { return EditOrder(order.ok, order.ranked, order.count, 0u, 0u); }
    var src = order.base + 2u * n;
    var dst = src + n;
    for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
        (*words)[src + i] = i;
    }
    storageBarrier();
    // 4*n fits u32. Even the last pair of runs and doubling fit.
    for (var width = 1u; width < n; width *= 2u) {
        for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
            let item = (*words)[src + i];
            let start = (i / width) * width;
            let other = start ^ width;
            var lo = other;
            var hi = min(other + width, n);
            while lo < hi {
                let mid = lo + (hi - lo) / 2u;
                if precedes(words, order.base, (*words)[src + mid], item) {
                    lo = mid + 1u;
                } else {
                    hi = mid;
                }
            }
            let slot = min(start, other) + (i - start) + (lo - other);
            (*words)[dst + slot] = item;
        }
        storageBarrier();
        let swap = src;
        src = dst;
        dst = swap;
    }
    for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
        (*words)[dst + (*words)[src + i]] = i;
    }
    storageBarrier();
    return EditOrder(true, true, n, src, dst);
}

/// Lookups require the completed sort and unmodified scratch.
public fn edit_slot(words: EditWords, order: EditOrder, item: u32) -> u32 {
    if !order.ok || item >= order.count { return INVALID; }
    if !order.ranked { return item; }
    return (*words)[order.ranks + item];
}

public fn edit_item(words: EditWords, order: EditOrder, slot: u32) -> u32 {
    if !order.ok || slot >= order.count { return INVALID; }
    if !order.ranked { return slot; }
    return (*words)[order.items + slot];
}
