// Check each box against both standard and reversed depth pyramids.
import pecania::meshlets::bounds::MeshletBounds;
import pecania::meshlets::cull::{hides_meshlet, hides_meshlet_reversed};

@group(0) @binding(0) var standard: texture_2d<f32>;
@group(0) @binding(1) var reversed: texture_2d<f32>;
// Each pair stores the minimum and maximum clip-space corners using standard depth. The
// first corner's `w` stores the depth step for both tests.
@group(0) @binding(2) var<storage, read> boxes: array<array<vec4f, 2>>;
@group(0) @binding(3) var<storage, read_write> hidden: array<vec2u>;

@compute @workgroup_size(1)
fn test_boxes(@builtin(global_invocation_id) id: vec3u) {
    let corners = boxes[id.x];
    let bounds = MeshletBounds(vec4f(), vec4f(0.0, 0.0, 0.0, 1.0), corners[0].xyz, 0.0, corners[1].xyz);
    let same = mat4x4f(1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
    // Map standard depth z to reversed depth 1 - z.
    let turned = mat4x4f(1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1.0);
    hidden[id.x] = vec2u(
        u32(hides_meshlet(standard, same, bounds, corners[0].w)),
        u32(hides_meshlet_reversed(reversed, turned, bounds, corners[0].w)),
    );
}
