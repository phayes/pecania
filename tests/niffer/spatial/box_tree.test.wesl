// Check each search against a scan of all boxes. Integer coordinates
// let boxes meet exactly at their boundaries. Every seventh box is empty.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::collectives::reduce::reduce_sum_u32;
import nibe_gpu::geom::box::{Box_3d_f32, box_empty_3d_f32};
import pecania::spatial::box_tree::{
    BoxTree, box_tree_words, box_tree_plan, box_tree_set_key, box_tree_sort, box_tree_item,
    box_tree_set_box, box_tree_box, box_tree_join, box_tree_search, box_tree_search_after, box_tree_step,
};

@group(1) @binding(0) var<storage,read_write> words: array<u32>;

const UNTOUCHED = 0xdeadbeefu;
const NONE = 0xffffffffu;
const BASE = 3u;

fn mix(i: u32) -> u32 {
    let a = (i ^ (i >> 7u)) * 0x9e3779b1u;
    return (a ^ (a >> 15u)) * 0x85ebca77u;
}

fn scattered(i: u32) -> Box_3d_f32 {
    let h = mix(i + 1u);
    let low = vec3u(h, h >> 6u, h >> 12u) & vec3u(63u);
    let size = vec3u(h >> 18u, h >> 22u, h >> 26u) & vec3u(15u);
    return Box_3d_f32(vec3f(low) - 32.0, vec3f(low + size) - 32.0);
}

fn item_box(i: u32) -> Box_3d_f32 {
    if i % 7u == 6u { return box_empty_3d_f32(); }
    return scattered(i);
}

fn touch(a: Box_3d_f32, b: Box_3d_f32) -> bool {
    return a.low.x <= b.high.x && b.low.x <= a.high.x && a.low.y <= b.high.y && b.low.y <= a.high.y
        && a.low.z <= b.high.z && b.low.z <= a.high.z;
}

fn build(count: u32, ctx: WorkgroupContext) -> BoxTree {
    let plan = box_tree_plan(BASE, count);
    for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) { box_tree_set_key(&words, plan, i, mix(i) & 7u); }
    storageBarrier();
    let tree = box_tree_sort(&words, plan, ctx);
    for (var place = ctx.index; place < count; place += WORKGROUP_SIZE) {
        box_tree_set_box(&words, tree, place, item_box(box_tree_item(&words, tree, place)));
    }
    storageBarrier();
    box_tree_join(&words, tree, ctx);
    return tree;
}

// Include full levels and the first item that forces a new level.
const SIZES = array(1u, 2u, 4u, 5u, 16u, 17u, 64u, 65u, 257u, 300u);

@buffer(words, 3700u, 0xdeadbeefu)
@expects(0u)
fn test_region_search_finds_each_touching_box_once(ctx: WorkgroupContext) -> u32 {
    var wrong = 0u;
    for (var s = 0u; s < 10u; s++) {
        let count = SIZES[s];
        let tree = build(count, ctx);
        for (var q = ctx.index; q < 64u; q += WORKGROUP_SIZE) {
            let region = scattered(1000u + q);
            var expected = vec2u();
            for (var i = 0u; i < count; i++) {
                if i % 7u != 6u && touch(item_box(i), region) { expected += vec2u(1u, mix(i)); }
            }
            var found = vec2u();
            var search = box_tree_search(tree);
            while !search.done {
                let place = box_tree_step(&words, tree, &search, region);
                if place != NONE { found += vec2u(1u, mix(box_tree_item(&words, tree, place))); }
            }
            wrong += u32(any(found != expected));
        }
        // Finish all searches before the next tree overwrites this storage.
        storageBarrier();
    }
    return reduce_sum_u32(wrong, ctx);
}

@buffer(words, 3700u, 0xdeadbeefu)
@expects(0u)
fn test_searching_later_places_finds_each_pair_once(ctx: WorkgroupContext) -> u32 {
    var wrong = 0u;
    for (var s = 0u; s < 10u; s++) {
        let count = SIZES[s];
        let tree = build(count, ctx);
        var balance = vec2u();
        for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
            if i % 7u == 6u { continue; }
            for (var j = i + 1u; j < count; j++) {
                if j % 7u != 6u && touch(item_box(i), item_box(j)) { balance += vec2u(1u, mix(i) * mix(j)); }
            }
        }
        for (var place = ctx.index; place < count; place += WORKGROUP_SIZE) {
            let i = box_tree_item(&words, tree, place);
            if i % 7u == 6u { continue; }
            let region = box_tree_box(&words, tree, place);
            var search = box_tree_search_after(tree, place);
            while !search.done {
                let other = box_tree_step(&words, tree, &search, region);
                if other != NONE { balance -= vec2u(1u, mix(i) * mix(box_tree_item(&words, tree, other))); }
            }
        }
        wrong += u32(reduce_sum_u32(balance.x, ctx) != 0u || reduce_sum_u32(balance.y, ctx) != 0u);
        storageBarrier();
    }
    return reduce_sum_u32(wrong, ctx);
}

// The 300 items and 75 + 19 + 5 + 2 + 1 parent boxes take 2,412 words.
// Sorting adds 1,200 words. Check both words just outside the 3,612 used.
@buffer(words, 3616u, 0xdeadbeefu)
@expects(vec4u(3612u, 0u, 0xdeadbeefu, 0xdeadbeefu))
fn test_tree_stays_within_its_words(ctx: WorkgroupContext) -> vec4u {
    let tree = build(300u, ctx);
    return vec4u(box_tree_words(300u), box_tree_words(0u), words[2], words[3615]);
}

@buffer(words, 4u, 0xdeadbeefu)
@expects(vec2u(1u, 0xdeadbeefu))
fn test_empty_tree_has_nothing_to_search(ctx: WorkgroupContext) -> vec2u {
    let tree = build(0u, ctx);
    return vec2u(u32(box_tree_search(tree).done), words[3]);
}

// Multiplying by 389 shuffles all 1,024 positions without repeats.
fn position(item: u32) -> u32 { return (item * 389u) & 1023u; }

// After sorting, each query overlaps at most two boxes per level. Count
// one root, four children and up to eight boxes on each of four deeper
// levels. That bounds the search at 37 tests for 1,024 items.
@buffer(words, 12500u, 0xdeadbeefu)
@expects(0u)
fn test_sorting_keeps_searches_short(ctx: WorkgroupContext) -> u32 {
    let count = 1024u;
    let plan = box_tree_plan(BASE, count);
    for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) { box_tree_set_key(&words, plan, i, position(i) * 977u); }
    storageBarrier();
    let tree = box_tree_sort(&words, plan, ctx);
    for (var place = ctx.index; place < count; place += WORKGROUP_SIZE) {
        let x = 2.0 * f32(position(box_tree_item(&words, tree, place)));
        box_tree_set_box(&words, tree, place, Box_3d_f32(vec3f(x, 0.0, 0.0), vec3f(x + 1.0, 1.0, 1.0)));
    }
    storageBarrier();
    box_tree_join(&words, tree, ctx);

    var wrong = 0u;
    for (var q = ctx.index; q < 128u; q += WORKGROUP_SIZE) {
        // Span the gap between boxes p and p + 1 and half of each box.
        let p = 8u * q + 3u;
        let x = 2.0 * f32(p);
        var tested = 0u;
        var found = vec2u();
        var search = box_tree_search(tree);
        while !search.done {
            let place = box_tree_step(&words, tree, &search, Box_3d_f32(vec3f(x + 0.5, 0.0, 0.0), vec3f(x + 2.5, 1.0, 1.0)));
            tested++;
            if place != NONE { found += vec2u(1u, position(box_tree_item(&words, tree, place))); }
        }
        wrong += u32(tested > 37u || any(found != vec2u(2u, 2u * p + 1u)));
    }
    return reduce_sum_u32(wrong, ctx);
}
