//! Find the boxes that overlap a region without testing every box. One
//! workgroup sorts the boxes and builds the tree in a single dispatch.
//!
//! The tree works on item numbers and boxes, so the items can be triangles or
//! anything else with a bounding box. Reserve [`box_tree_words`] words, then:
//!
//! 1. Plan the tree with [`box_tree_plan`] and give every item a key with
//!    [`box_tree_set_key`]. Items with similar keys should be close together.
//! 2. Call [`box_tree_sort`]. It gives each item a place in the sorted order.
//! 3. For every place, look up the item with [`box_tree_item`] and store its
//!    box with [`box_tree_set_box`].
//! 4. Call [`box_tree_join`].
//!
//! Start a search with [`box_tree_search`] or [`box_tree_search_after`] and
//! call [`box_tree_step`] until the search is done.
//!
//! Add a `storageBarrier()` after steps 1 and 3. The two collectives finish
//! with one.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::collectives::broadcast::broadcast_u32;
import nibe_gpu::geom::box::{Box_3d_f32, box_overlaps_3d_f32, box_union_3d_f32};
import package::edit::order::{edit_keys, set_edit_key, sort_edits, edit_item, EditKeys, EditOrder};
import package::mesh::layout::{EditWords, INVALID};

const BOX_WORDS = 6u;
const SORT_WORDS = 4u;

/// The storage plan of one tree. Only [`box_tree_sort`] makes it ready for boxes.
public struct BoxTree {
    /// Number of items. Zero for an empty tree.
    count: u32,
    /// Level of the root. Items are at level zero.
    top: u32,
    /// First word of the sort scratch.
    keys: u32,
    /// First word of the sorted item numbers.
    items: u32,
    /// First word of the boxes.
    boxes: u32,
}

/// The position of a search. Copy it to repeat or split a search.
public struct BoxSearch {
    /// `true` when no boxes are left to test.
    done: bool,
    level: u32,
    // Number of the node within its level.
    node: u32,
    // Number of boxes stored before this level.
    first: u32,
}

// Four nodes share a parent, so level k has ceil(count / 4^k) nodes.
fn level_size(count: u32, level: u32) -> u32 {
    return (count + (1u << (2u * level)) - 1u) >> (2u * level);
}

/// Returns the storage words to reserve for `count` items, at most 65,536.
public fn box_tree_words(count: u32) -> u32 {
    var nodes = count;
    for (var n = count; n > 1u;) {
        n = (n + 3u) / 4u;
        nodes += n;
    }
    return SORT_WORDS * count + BOX_WORDS * nodes;
}

/// Plans a tree of `count` items in the [`box_tree_words`] words from `base`.
/// Pass at most 65,536 items. The caller must check that the words fit the
/// binding and that nothing else uses them.
public fn box_tree_plan(base: u32, count: u32) -> BoxTree {
    var top = 0u;
    while level_size(count, top) > 1u { top++; }
    return BoxTree(count, top, base, INVALID, base + SORT_WORDS * count);
}

fn sort_keys(words: EditWords, tree: BoxTree) -> EditKeys {
    return edit_keys(words, tree.keys, tree.count, true);
}

/// Sets the sort key of `item`. Set one key for every item. The keys affect
/// only the speed of a search, never its result. A Morton code is a good key.
public fn box_tree_set_key(words: EditWords, tree: BoxTree, item: u32, key: u32) {
    set_edit_key(words, sort_keys(words, tree), item, vec2u(key, 0u));
}

/// Sorts the items by key and returns the tree to use from here on.
///
/// Collective: call it from every lane in uniform control flow, with the same
/// tree. It needs no scratch words and finishes with a `storageBarrier()`.
/// The caller must add one between the last key and this call.
public fn box_tree_sort(words: EditWords, tree: BoxTree, ctx: WorkgroupContext) -> BoxTree {
    var sorted = tree;
    sorted.items = sort_edits(words, sort_keys(words, tree), ctx).items;
    // The sort skips its own barriers for an empty tree.
    storageBarrier();
    return sorted;
}

/// Returns the item at `place` in the sorted order. Places run from zero to
/// `tree.count - 1`.
public fn box_tree_item(words: EditWords, tree: BoxTree, place: u32) -> u32 {
    return edit_item(words, EditOrder(true, true, tree.count, tree.items, INVALID), place);
}

fn load_box(words: EditWords, tree: BoxTree, node: u32) -> Box_3d_f32 {
    let i = tree.boxes + BOX_WORDS * node;
    return Box_3d_f32(
        bitcast<vec3f>(vec3u((*words)[i], (*words)[i + 1u], (*words)[i + 2u])),
        bitcast<vec3f>(vec3u((*words)[i + 3u], (*words)[i + 4u], (*words)[i + 5u])),
    );
}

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

/// Stores the box of the item at `place`. Set one for every place before
/// [`box_tree_join`]. No search finds an item with an empty box, such as
/// `box_empty_3d_f32()`. The corners must be finite.
public fn box_tree_set_box(words: EditWords, tree: BoxTree, place: u32, box: Box_3d_f32) {
    store_box(words, tree, place, box);
}

/// Returns the box stored for the item at `place`.
public fn box_tree_box(words: EditWords, tree: BoxTree, place: u32) -> Box_3d_f32 {
    return load_box(words, tree, place);
}

/// Builds the rest of the tree over the stored boxes.
///
/// Collective: call it from every lane in uniform control flow, with the same
/// tree. It needs no scratch words and finishes with a `storageBarrier()`.
/// The caller must add one between the last box and this call.
public fn box_tree_join(words: EditWords, tree: BoxTree, ctx: WorkgroupContext) {
    // The count read back from the broadcast is provably the same on every lane,
    // which the barrier in this loop requires.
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
    // A tree of one item has no level to join.
    storageBarrier();
}

/// Starts a search of the whole tree.
public fn box_tree_search(tree: BoxTree) -> BoxSearch {
    var first = 0u;
    for (var level = 0u; level < tree.top; level++) { first += level_size(tree.count, level); }
    return BoxSearch(tree.count == 0u, tree.top, 0u, first);
}

/// Starts a search of the places after `place`. If every place searches the
/// places after it, each pair of overlapping boxes is found exactly once.
/// `place` must be below `tree.count`.
public fn box_tree_search_after(tree: BoxTree, place: u32) -> BoxSearch {
    var search = BoxSearch(false, 0u, place, 0u);
    skip_node(tree, &search);
    return search;
}

// Moves past a node and everything below it, to the next node or the next
// node of a parent. The search therefore ends whatever the words contain.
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

/// Tests one box and moves on. Returns the place of an item whose box overlaps
/// `region`, or `INVALID` if this step found none. Boxes that only touch count
/// as overlapping. Call it only while `(*search).done` is `false`.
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
