//! Find items whose bounding boxes touch or overlap a region. A bounding box
//! encloses an item, such as a triangle. The tree groups boxes so a search can
//! skip whole groups that miss the region.
//!
//! One workgroup can build the tree in a single dispatch. An item number
//! identifies the original item. A place is its position after sorting.
//!
//! 1. Reserve [`box_tree_words`] words and call [`box_tree_plan`].
//! 2. Call [`box_tree_set_key`] for each item, then `storageBarrier()`.
//! 3. Call [`box_tree_sort`] and use the returned tree from now on.
//! 4. At each place, look up the item with [`box_tree_item`] and write its
//!    box with [`box_tree_set_box`]. Then call `storageBarrier()`.
//! 5. Call [`box_tree_join`].
//!
//! Every lane must call the barriers, sort and join in uniform control flow.
//! Sort and join each finish with a storage barrier.
//!
//! Start with [`box_tree_search`] or [`box_tree_search_after`]. Keep the tree
//! unchanged and call [`box_tree_step`] until the search is done.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::collectives::broadcast::broadcast_u32;
import nibe_gpu::geom::box::{Box_3d_f32, box_overlaps_3d_f32, box_union_3d_f32};
import package::edit::order::{edit_keys, set_edit_key, sort_edits, edit_item, EditKeys, EditOrder};
import package::mesh::layout::{EditWords, INVALID};

const BOX_WORDS = 6u;
const SORT_WORDS = 4u;

/// Describes the tree's layout in storage. Call [`box_tree_sort`] before
/// writing boxes.
public struct BoxTree {
    /// Item count, or zero for an empty tree.
    count: u32,
    /// Root level, counting up from zero at the individual items.
    top: u32,
    /// Word offset where the sort workspace starts.
    keys: u32,
    /// Word offset of the sorted item numbers, or `INVALID` before sorting.
    items: u32,
    /// Word offset of the boxes, starting with the individual items.
    boxes: u32,
}

/// Tracks the next box to test. Copy this value to resume from the same point.
public struct BoxSearch {
    /// True once the search has no more boxes to test.
    done: bool,
    /// Level of the next box. Zero means an individual item.
    level: u32,
    /// Index of the next box within its level.
    node: u32,
    /// Number of boxes in all lower levels.
    first: u32,
}

// Each parent covers up to four boxes. Count a partial group as one parent.
fn level_size(count: u32, level: u32) -> u32 {
    return (count + (1u << (2u * level)) - 1u) >> (2u * level);
}

/// Returns the number of storage words for sorting and all levels of the tree.
/// Pass at most 65,536 items. An empty tree needs zero words.
public fn box_tree_words(count: u32) -> u32 {
    var nodes = count;
    for (var n = count; n > 1u;) {
        n = (n + 3u) / 4u;
        nodes += n;
    }
    return SORT_WORDS * count + BOX_WORDS * nodes;
}

/// Returns a layout for up to 65,536 items starting at word `base`.
/// Check that `box_tree_words(count)` words fit in the bound buffer from
/// `base` and reserve that range exclusively for this tree.
public fn box_tree_plan(base: u32, count: u32) -> BoxTree {
    var top = 0u;
    while level_size(count, top) > 1u { top++; }
    return BoxTree(count, top, base, INVALID, base + SORT_WORDS * count);
}

// Use the first four words per item for keys and the two sort buffers.
fn sort_keys(words: EditWords, tree: BoxTree) -> EditKeys {
    return edit_keys(words, tree.keys, tree.count, true);
}

/// Sets the key for an original item number. Write one key for each item
/// from zero through `tree.count - 1`. Giving nearby items similar keys
/// can speed up searches. Any keys give the same set of matching items.
public fn box_tree_set_key(words: EditWords, tree: BoxTree, item: u32, key: u32) {
    set_edit_key(words, sort_keys(words, tree), item, vec2u(key, 0u));
}

/// Returns the tree with items sorted by decreasing key. Larger item numbers
/// come first on ties. Use this tree for all subsequent calls.
///
/// Every lane must call this collective in uniform control flow with the
/// same tree. Call `storageBarrier()` after all key writes and before sorting.
/// The sort needs no extra scratch words and ends with `storageBarrier()`.
public fn box_tree_sort(words: EditWords, tree: BoxTree, ctx: WorkgroupContext) -> BoxTree {
    var sorted = tree;
    sorted.items = sort_edits(words, sort_keys(words, tree), ctx).items;
    // Keep the final barrier even when the empty sort returns early.
    storageBarrier();
    return sorted;
}

/// Returns the original item number at sorted position `place`.
/// Use the tree from [`box_tree_sort`] and a place below `tree.count`.
public fn box_tree_item(words: EditWords, tree: BoxTree, place: u32) -> u32 {
    return edit_item(words, EditOrder(true, true, tree.count, tree.items, INVALID), place);
}

// Read the low and high corners from six consecutive storage words.
fn load_box(words: EditWords, tree: BoxTree, node: u32) -> Box_3d_f32 {
    let i = tree.boxes + BOX_WORDS * node;
    return Box_3d_f32(
        bitcast<vec3f>(vec3u((*words)[i], (*words)[i + 1u], (*words)[i + 2u])),
        bitcast<vec3f>(vec3u((*words)[i + 3u], (*words)[i + 4u], (*words)[i + 5u])),
    );
}

// Store the float bits so both corners round-trip exactly.
fn store_box(words: EditWords, tree: BoxTree, node: u32, box: Box_3d_f32) {
    let i = tree.boxes + BOX_WORDS * node;
    let low = bitcast<vec3u>(box.low);
    let high = bitcast<vec3u>(box.high);
    (*words)[i] = low.x;
    (*words)[i + 1u] = low.y;
    (*words)[i + 2u] = low.z;
    (*words)[i + 3u] = high.x;
    (*words)[i + 4u] = high.y;
    (*words)[i + 5u] = high.z;
}

/// Sets the box at a sorted position. Write one box per place before
/// [`box_tree_join`]. Both corners must be finite. Use an empty box such as
/// `box_empty_3d_f32()` to exclude an item from searches.
public fn box_tree_set_box(words: EditWords, tree: BoxTree, place: u32, box: Box_3d_f32) {
    store_box(words, tree, place, box);
}

/// Returns the box written by [`box_tree_set_box`] at sorted position `place`.
public fn box_tree_box(words: EditWords, tree: BoxTree, place: u32) -> Box_3d_f32 {
    return load_box(words, tree, place);
}

/// Groups the sorted boxes into a tree ready for searches.
///
/// Every lane must call this collective in uniform control flow with the
/// same tree. Call `storageBarrier()` after all box writes and before joining.
/// The join needs no extra scratch words. It calls `storageBarrier()` after
/// each level and once more before returning.
public fn box_tree_join(words: EditWords, tree: BoxTree, ctx: WorkgroupContext) {
    // Broadcast the count so the compiler can verify that every lane reaches
    // the barrier the same number of times.
    let count = broadcast_u32(tree.count, 0u, ctx);
    var below = 0u;
    for (var level = 1u; level_size(count, level - 1u) > 1u; level++) {
        let children = level_size(count, level - 1u);
        let first = below + children;
        for (var node = ctx.index; node < level_size(count, level); node += WORKGROUP_SIZE) {
            let child = 4u * node;
            var box = load_box(words, tree, below + child);
            for (var k = child + 1u; k < min(child + 4u, children); k++) {
                box = box_union_3d_f32(box, load_box(words, tree, below + k));
            }
            store_box(words, tree, first + node, box);
        }
        storageBarrier();
        below = first;
    }
    // Empty and single-item trees skip the loop.
    storageBarrier();
}

/// Starts a search over all items in the joined tree. An empty tree
/// returns a search with `done` already true.
public fn box_tree_search(tree: BoxTree) -> BoxSearch {
    var first = 0u;
    for (var level = 0u; level < tree.top; level++) { first += level_size(tree.count, level); }
    return BoxSearch(tree.count == 0u, tree.top, 0u, first);
}

/// Starts a search strictly after sorted position `place`, which must be
/// below `tree.count`. The last place returns a completed search. To find
/// each overlapping pair once, use each place's box to search later places.
public fn box_tree_search_after(tree: BoxTree, place: u32) -> BoxSearch {
    var search = BoxSearch(false, 0u, place, 0u);
    skip_node(tree, &search);
    return search;
}

// Skip this branch. If there is no next sibling, climb until one exists
// or the search reaches the root. Only the tree shape controls this walk.
fn skip_node(tree: BoxTree, search: ptr<function, BoxSearch>) {
    loop {
        if (*search).level >= tree.top { (*search).done = true; return; }
        let size = level_size(tree.count, (*search).level);
        let next = (*search).node + 1u;
        if (next & 3u) != 0u && next < size { (*search).node = next; return; }
        (*search).first += size;
        (*search).node >>= 2u;
        (*search).level++;
    }
}

/// Tests one box and advances the search. Returns the sorted place of a
/// matching item, or `INVALID` if this step found no item. Touching counts
/// as overlap.
///
/// Keep `region` fixed. Call only while `(*search).done` is false. A step can
/// return `INVALID` before the end or find an item on the last step.
public fn box_tree_step(
    words: EditWords, tree: BoxTree, search: ptr<function, BoxSearch>, region: Box_3d_f32,
) -> u32 {
    let at = *search;
    let hit = box_overlaps_3d_f32(load_box(words, tree, at.first + at.node), region);
    if hit && at.level != 0u {
        (*search).level = at.level - 1u;
        (*search).node = 4u * at.node;
        (*search).first = at.first - level_size(tree.count, at.level - 1u);
        return INVALID;
    }
    skip_node(tree, search);
    return select(INVALID, at.node, hit);
}
