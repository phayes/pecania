//! Combine bounding boxes to find the smallest box enclosing a mesh.
//! For a large mesh, have each workgroup store a box around its part.
//! Then use one workgroup to join the stored boxes.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::collectives::reduce::reduce_min_max_vec3f;
import nibe_gpu::geom::box::Box_3d_f32;

private alias BoxWords = ptr<storage, array<u32>, read_write>;

/// Number of `u32` words per box, three for each corner (low then high).
public const BOX_WORDS = 6u;

/// Returns an empty box. Joining it with another box leaves that box unchanged.
public fn empty_box() -> Box_3d_f32 {
    return Box_3d_f32(vec3f(3.4028234e38), vec3f(-3.4028234e38));
}

/// Reads a box from [`BOX_WORDS`] consecutive words starting at word offset `at`.
public fn load_box(words: BoxWords, at: u32) -> Box_3d_f32 {
    let low = vec3u((*words)[at], (*words)[at + 1u], (*words)[at + 2u]);
    let high = vec3u((*words)[at + 3u], (*words)[at + 4u], (*words)[at + 5u]);
    return Box_3d_f32(bitcast<vec3f>(low), bitcast<vec3f>(high));
}

/// Writes `bounds` into [`BOX_WORDS`] consecutive words starting at word offset `at`.
public fn store_box(words: BoxWords, at: u32, bounds: Box_3d_f32) {
    for (var axis = 0u; axis < 3u; axis++) {
        (*words)[at + axis] = bitcast<u32>(bounds.low[axis]);
        (*words)[at + 3u + axis] = bitcast<u32>(bounds.high[axis]);
    }
}

/// Every lane gets the same smallest box enclosing all input boxes.
/// Pass [`empty_box`] for a lane with no points.
///
/// Every lane must call in uniform control flow. Provide four free scratch
/// words per lane. The function synchronizes scratch internally.
public fn join_boxes(bounds: Box_3d_f32, ctx: WorkgroupContext) -> Box_3d_f32 {
    let joined = reduce_min_max_vec3f(bounds.low, bounds.high, ctx);
    return Box_3d_f32(joined.min, joined.max);
}

/// Returns the smallest box enclosing `count` consecutive boxes at word offset
/// `at`, or [`empty_box`] if `count` is zero. Each box takes [`BOX_WORDS`] words.
///
/// Every lane must call in uniform control flow with the same buffer, offset
/// and count. Provide four free scratch words per lane. Finish writes before
/// calling. The function synchronizes scratch and ends with a storage barrier
/// so this workgroup can overwrite the boxes.
public fn join_stored_boxes(words: BoxWords, at: u32, count: u32, ctx: WorkgroupContext) -> Box_3d_f32 {
    var bounds = empty_box();
    for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
        let part = load_box(words, at + BOX_WORDS * i);
        bounds = Box_3d_f32(min(bounds.low, part.low), max(bounds.high, part.high));
    }
    let joined = join_boxes(bounds, ctx);
    storageBarrier();
    return joined;
}
