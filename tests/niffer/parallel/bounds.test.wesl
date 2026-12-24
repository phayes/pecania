// Check that the enclosing box is independent of workgroup size.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::geom::box::{Box_3d_f32, box_empty_3d_f32};
import pecania::parallel::bounds::{
    BOX_WORDS, join_boxes, join_stored_boxes, load_box, store_box,
};

@group(1) @binding(0) var<storage, read_write> words: array<u32>;

// Even at 256 lanes, some lanes must read more than one box.
const COUNT = 300u;
const FIRST = 7u;

// Box 100 contributes nothing. Only box 257 sets the upper z bound.
// Oversized boxes just outside the range expose reads past either end.
fn stored(i: u32) -> Box_3d_f32 {
    if i == 100u { return box_empty_3d_f32(); }
    let x = f32(i);
    let top = select(6.0, 105.0, i == 257u);
    return Box_3d_f32(vec3f(x, -x, 5.0), vec3f(x + 1.0, 2.0 - x, top));
}

fn fill(ctx: WorkgroupContext) {
    let huge = Box_3d_f32(vec3f(-1e6), vec3f(1e6));
    if ctx.index == 0u {
        store_box(&words, FIRST - BOX_WORDS, huge);
        store_box(&words, FIRST + BOX_WORDS * COUNT, huge);
    }
    for (var i = ctx.index; i < COUNT; i += WORKGROUP_SIZE) {
        store_box(&words, FIRST + BOX_WORDS * i, stored(i));
    }
    storageBarrier();
}

fn same(box: Box_3d_f32, low: vec3f, high: vec3f) -> bool {
    return all(box.low == low) && all(box.high == high);
}

@buffer(words, 1813u, 0u)
@expects(1u)
fn test_join_covers_every_stored_box_and_no_other(ctx: WorkgroupContext) -> u32 {
    fill(ctx);
    let joined = join_stored_boxes(&words, FIRST, COUNT, ctx);
    if !same(joined, vec3f(0.0, -299.0, 5.0), vec3f(300.0, 2.0, 105.0)) { return 2u; }
    let one = join_stored_boxes(&words, FIRST + 3u * BOX_WORDS, 1u, ctx);
    if !same(one, vec3f(3.0, -3.0, 5.0), vec3f(4.0, -1.0, 6.0)) { return 3u; }
    let none = join_stored_boxes(&words, FIRST, 0u, ctx);
    return select(4u, 1u, all(none.low > none.high));
}

// The first lane supplies the lower corner and the last supplies the upper one.
@expects(1u)
fn test_join_covers_every_lane(ctx: WorkgroupContext) -> u32 {
    var mine = box_empty_3d_f32();
    if ctx.index == 0u { mine.low = vec3f(-3.0, 1.0, 2.0); }
    if ctx.index == WORKGROUP_SIZE - 1u { mine.high = vec3f(4.0, 8.0, 16.0); }
    let joined = join_boxes(mine, ctx);
    return select(2u, 1u, same(joined, vec3f(-3.0, 1.0, 2.0), vec3f(4.0, 8.0, 16.0)));
}

// Check the float bits for x, y and z of the lower corner, then the upper corner.
@buffer(words, 8u, 9u)
@expects(1u)
fn test_store_writes_six_words(ctx: WorkgroupContext) -> u32 {
    if ctx.index == 0u {
        store_box(&words, 1u, Box_3d_f32(vec3f(1.0, 2.0, -2.0), vec3f(4.0, 8.0, 0.5)));
    }
    storageBarrier();
    let low = vec3u(0x3f800000u, 0x40000000u, 0xc0000000u);
    let high = vec3u(0x40800000u, 0x41000000u, 0x3f000000u);
    if any(vec3u(words[1], words[2], words[3]) != low) { return 2u; }
    if any(vec3u(words[4], words[5], words[6]) != high) { return 3u; }
    if words[0] != 9u || words[7] != 9u { return 4u; }
    let back = load_box(&words, 1u);
    return select(5u, 1u, same(back, vec3f(1.0, 2.0, -2.0), vec3f(4.0, 8.0, 0.5)));
}
