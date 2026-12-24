// Check detail selection and visibility for one camera. The default instance is twice
// the original size, rotated a quarter turn and placed 20 units in front of the camera.
import pecania::meshlets::bounds::MeshletBounds;
import pecania::meshlets::cull::{
    MeshletView, in_view, meshlet_view, picks_meshlet, sees_meshlet, view_error, visits_node,
};
import pecania::meshlets::layout::{Meshlet, MeshletGroup, MeshletNode, NO_GROUP};

@group(1) @binding(0) var<storage,read_write> groups_out: array<MeshletGroup>;
@group(1) @binding(1) var<storage,read> groups: array<MeshletGroup>;
@group(1) @binding(2) var<storage,read_write> places: array<mat4x4f>;

const TURNED = 0u;
const TURNED_BACK = 1u;
const STRETCHED = 2u;
const MIRRORED = 3u;
const SHEARED = 4u;
const SQUASHED = 5u;
const ENLARGED = 6u;

// Each matrix transforms mesh coordinates into view space.
fn prepare(@builtin(local_invocation_index) lane: u32) {
    if lane != 0u { return; }
    let moved = vec4f(0.0, 0.0, -20.0, 1.0);
    let y = vec4f(0.0, 1.0, 0.0, 0.0);
    let z = vec4f(0.0, 0.0, 1.0, 0.0);
    // The positive x axis points away from the camera in TURNED and toward it in
    // TURNED_BACK.
    places[TURNED] = mat4x4f(-2.0 * z, 2.0 * y, vec4f(2.0, 0.0, 0.0, 0.0), moved);
    places[TURNED_BACK] = mat4x4f(2.0 * z, 2.0 * y, vec4f(-2.0, 0.0, 0.0, 0.0), moved);
    places[STRETCHED] = mat4x4f(vec4f(1.0, 0.0, 0.0, 0.0), 3.0 * y, z, moved);
    places[MIRRORED] = mat4x4f(vec4f(1.0, 0.0, 0.0, 0.0), y, -z, moved);
    places[SHEARED] = mat4x4f(vec4f(1.0, 0.0, 0.0, 0.0), vec4f(1.0, 1.0, 0.0, 0.0), z, moved);
    places[SQUASHED] = mat4x4f(
        vec4f(1.0, 0.0, 0.0, 0.0), vec4f(1.0, 0.0, -0.00048828125, 0.0), y, vec4f(8.0, 0.0, -16.0, 1.0),
    );
    places[ENLARGED] = mat4x4f(
        vec4f(1.002, 0.0, 0.0, 0.0), 1.002 * y, 1.002 * z, vec4f(0.0, 0.0, 0.0, 1.0),
    );
    // Three levels of detail share a sphere at the origin. The coarsest has no
    // replacement.
    let sphere = vec4f(0.0, 0.0, 0.0, 5.0);
    groups_out[0] = MeshletGroup(sphere, 0.1, 0u, 1u, 0u, 0.5, 0u, 1.0, 0u);
    groups_out[1] = MeshletGroup(sphere, 0.2, 1u, 1u, 1u, 0.5, 0u, 1.0, 0u);
    groups_out[2] = MeshletGroup(sphere, 3.4028234e38, 2u, 1u, 2u, 1.0, 2u, 1.0, 0u);
}

// At distance one, a unit spans 400 pixels in either direction. The image extends 1.25
// units to either side of the center and 1 unit above it.
fn perspective(place: u32, threshold: f32) -> MeshletView {
    let clip_from_view = mat4x4f(
        0.8, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 0.0, -1.0,
        0.0, 0.0, 0.5, 0.0,
    );
    return meshlet_view(places[place], clip_from_view, vec2f(1000.0, 800.0), 0.5, threshold);
}

// The orthographic view spans 25 units horizontally, 20 vertically and 100 in depth.
// Each unit across or up covers 40 pixels.
fn orthographic(place: u32, threshold: f32) -> MeshletView {
    let clip_from_view = mat4x4f(
        0.08, 0.0, 0.0, 0.0,
        0.0, 0.1, 0.0, 0.0,
        0.0, 0.0, 0.01, 0.0,
        0.0, 0.0, 1.0, 1.0,
    );
    return meshlet_view(places[place], clip_from_view, vec2f(1000.0, 800.0), 0.5, threshold);
}

fn near(a: f32, b: f32) -> u32 { return u32(abs(a - b) <= 1e-4 * b); }

// The rotated sphere has center distance 22 and radius 2. Its nearest point is 20 units
// away, so the error spans 0.2 / 20 * 400 = 4 pixels.
// Stretching gives radius 6 and error 0.21, or 0.21 / 14 * 400 = 6 pixels.
// Inside the sphere, use the near plane distance of 0.5 for 0.2 / 0.5 * 400 = 160
// pixels.
@buffer(places, 112u, 0u)
@buffer(groups_out, 36u, 0u)
@setup(prepare)
@expects(vec3u(1u))
fn test_an_instance_transform_scales_the_error() -> vec3u {
    return vec3u(
        near(view_error(perspective(TURNED, 1.0), vec4f(1.0, 0.0, 0.0, 1.0), 0.1), 4.0),
        near(view_error(perspective(STRETCHED, 1.0), vec4f(0.0, 0.0, 0.0, 2.0), 0.07), 6.0),
        near(view_error(perspective(TURNED, 1.0), vec4f(-9.0, 0.0, 0.0, 3.0), 0.1), 160.0),
    );
}

// Scaling doubles the error from 0.1 to 0.2 units. Orthographic projection maps that to
// 8 pixels at every distance.
@buffer(places, 112u, 0u)
@buffer(groups_out, 36u, 0u)
@setup(prepare)
@expects(vec3u(1u))
fn test_an_orthographic_error_ignores_distance() -> vec3u {
    let view = orthographic(TURNED, 1.0);
    return vec3u(
        near(view_error(view, vec4f(1.0, 0.0, 0.0, 1.0), 0.1), 8.0),
        near(view_error(view, vec4f(900.0, 0.0, 0.0, 1.0), 0.1), 8.0),
        near(view_error(view, vec4f(0.0, 0.0, 0.0, 1.0), 3.4028234e38), 1e30),
    );
}

// The greatest stretch under this shear is (1 + sqrt(5)) / 2, about 1.618. The bound
// may slightly overestimate it but must never underestimate it.
@buffer(places, 112u, 0u)
@buffer(groups_out, 36u, 0u)
@setup(prepare)
@expects(vec2u(1u))
fn test_shear_never_hides_an_error() -> vec2u {
    let stretch = perspective(SHEARED, 1.0).stretch;
    return vec2u(u32(stretch >= 1.618), u32(stretch < 1.8));
}

// Flattening the instance makes camera distances prone to rounding. The outer sphere
// encloses the inner one with the same margin used in the tables. Its projected error
// must remain at least as large as the inner sphere's.
@buffer(places, 112u, 0u)
@buffer(groups_out, 36u, 0u)
@setup(prepare)
@expects(vec2u(1u))
fn test_a_squashed_instance_keeps_errors_in_order() -> vec2u {
    let clip_from_view = mat4x4f(
        0.8, 0.0, 0.0, 0.0,
        0.0, 2.0, 0.0, 0.0,
        0.0, 0.0, 0.0, -1.0,
        0.0, 0.0, 0.5, 0.0,
    );
    let view = meshlet_view(places[SQUASHED], clip_from_view, vec2f(1000.0, 800.0), 0.5, 1.0);
    let inner = view_error(view, vec4f(0.0009613037, 0.0, 0.0, 0.25), 0.015625);
    let outer = view_error(view, vec4f(0.0009918213, 0.0, 0.0, 0.25003436), 0.015625238);
    // At the true distance of at least 17.6 units, the error spans at most 1.02 pixels.
    // The estimate may be larger. Check only the lower bound of 0.7 pixels here.
    return vec2u(u32(outer >= inner), u32(inner >= 0.7));
}

// The far plane is about 32,704 mesh units from the camera (32,769 / 1.002).
// Keep the first sphere inside the view and the second just beyond the plane, where
// rounding the drawing matrix can still make points visible. Skip the third sphere.
@buffer(places, 112u, 0u)
@buffer(groups_out, 36u, 0u)
@setup(prepare)
@expects(vec3u(1u, 1u, 0u))
fn test_a_distant_far_plane_allows_for_rounding() -> vec3u {
    let clip_from_view = mat4x4f(
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, -1.0000305, -1.0,
        0.0, 0.0, -1.0000305, 0.0,
    );
    let view = meshlet_view(places[ENLARGED], clip_from_view, vec2f(1000.0), 1.0, 1.0);
    return vec3u(
        u32(visits_node(view, node(vec4f(0.0, 0.0, -32655.0, 4.0), 1e30))),
        u32(visits_node(view, node(vec4f(0.0, 0.0, -32767.0, 4.0), 1e30))),
        u32(visits_node(view, node(vec4f(0.0, 0.0, -36000.0, 4.0), 1e30))),
    );
}

fn moved_by(offset: vec3f) -> mat4x4f {
    return mat4x4f(
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        offset.x, offset.y, offset.z, 1.0,
    );
}

fn small_box(center: vec3f, half: f32) -> MeshletBounds {
    return MeshletBounds(vec4f(center, 2.0 * half), vec4f(0.0, 0.0, 0.0, 1.0), center - half, 0.0, center + half);
}

// For a point at view-space coordinate v along z, clip z is z.x * v + z.y and
// clip w is w.x * v + w.y. Dividing clip z by clip w gives the depth.
fn depth_projection(z: vec2f, w: vec2f) -> mat4x4f {
    return mat4x4f(
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, z.x, w.x,
        0.0, 0.0, z.y, w.y,
    );
}

// In each pair, rounding can bring the first box into view. The second is far
// enough outside to skip. The first two pairs test translated instances near far
// planes about 32,769 and 1,000 units away. The last pair tests the near plane of
// an orthographic camera with reversed depth.
@expects(vec3u(1u))
fn test_planes_allow_for_rounding_wherever_the_instance_is() -> vec3u {
    let image = vec2f(1000.0);
    let distant = depth_projection(vec2f(-1.000030517578125), vec2f(-1.0, 0.0));
    let nearer = depth_projection(vec2f(-1.0001, -0.10001), vec2f(-1.0, 0.0));
    let flat = depth_projection(vec2f(9.5367431640625e-7, 1.00000011920929), vec2f(0.0, 1.0));
    let first = meshlet_view(moved_by(vec3f(0.0, 0.0, -32735.75)), distant, image, 1.0, 1.0);
    let second = meshlet_view(moved_by(vec3f(0.0, 0.0, -999.2807)), nearer, image, 0.1, 1.0);
    let third = meshlet_view(moved_by(vec3f(0.0)), flat, image, 0.125, 1.0);
    return vec3u(
        u32(in_view(first, small_box(vec3f(0.0, 0.0, -40.00244), 0.001))
            && !in_view(first, small_box(vec3f(0.0, 0.0, -20000.0), 1.0))),
        u32(in_view(second, small_box(vec3f(0.0, 0.0, -1.763158), 0.001))
            && !in_view(second, small_box(vec3f(0.0, 0.0, -100.0), 1.0))),
        u32(in_view(third, small_box(vec3f(0.0, 0.0, -0.09375), 0.001))
            && !in_view(third, small_box(vec3f(0.0, 0.0, 100.0), 1.0))),
    );
}

// The view shows x and y from -1 to 1 and z from -3 to -1. Each probe lies 3 units
// outside one plane and inside the other five, so only that plane can reject it. In the
// first mask the box is too large to be rejected, and in the second the sphere is.
@expects(vec3u(63u, 63u, 1u))
fn test_every_plane_rejects_spheres_and_boxes() -> vec3u {
    let projection = depth_projection(vec2f(-0.5), vec2f(0.0, 1.0));
    let view = meshlet_view(moved_by(vec3f(0.0)), projection, vec2f(1000.0), 1.0, 1.0);
    let probes = array<vec3f, 6>(
        vec3f(-4.0, 0.0, -2.0), vec3f(4.0, 0.0, -2.0), vec3f(0.0, -4.0, -2.0),
        vec3f(0.0, 4.0, -2.0), vec3f(0.0, 0.0, 2.0), vec3f(0.0, 0.0, -6.0),
    );
    let cone = vec4f(0.0, 0.0, 0.0, 1.0);
    var spheres = 0u;
    var boxes = 0u;
    for (var i = 0u; i < 6u; i++) {
        let p = probes[i];
        let by_sphere = MeshletBounds(vec4f(p, 0.5), cone, vec3f(-8.0), 0.0, vec3f(8.0));
        let by_box = MeshletBounds(vec4f(p, 8.0), cone, p - 0.5, 0.0, p + 0.5);
        spheres |= u32(!in_view(view, by_sphere)) << i;
        boxes |= u32(!in_view(view, by_box)) << i;
    }
    return vec3u(spheres, boxes, u32(in_view(view, small_box(vec3f(0.0, 0.0, -2.0), 0.25))));
}

// Both views should keep the distant box and reject the box behind the camera.
// The missing far plane is plane 5 for standard depth and plane 4 for reversed
// depth. A zero normal and a positive offset below 1e6 let every point pass.
@expects(vec4u(1u))
fn test_infinite_views_have_no_far_plane() -> vec4u {
    let standard = depth_projection(vec2f(-1.0, -0.5), vec2f(-1.0, 0.0));
    let reversed = depth_projection(vec2f(0.0, 0.5), vec2f(-1.0, 0.0));
    var kept = vec4u();
    for (var i = 0u; i < 2u; i++) {
        var projection = standard;
        if i == 1u { projection = reversed; }
        let view = meshlet_view(moved_by(vec3f(0.0)), projection, vec2f(1000.0), 0.5, 1.0);
        kept[i] = u32(in_view(view, small_box(vec3f(0.0, 0.0, -1e9), 1.0))
            && !in_view(view, small_box(vec3f(0.0, 0.0, 5.0), 1.0)));
        let missing = view.frustum.planes[5u - i];
        kept[i + 2u] = u32(all(missing.normal == vec3f(0.0)) && missing.offset > 0.0 && missing.offset < 1e6);
    }
    return kept;
}

// Scaling the projection by 2^-35 leaves the image unchanged. With the instance
// scaled by 2^-16, multiplying three unscaled row entries can round to zero.
// The camera should still be 2,048 / 2^-16 = 2^27 mesh units along positive z.
@expects(1u)
fn test_a_tiny_projection_keeps_the_camera_in_place() -> u32 {
    let s = 1.52587890625e-5;
    let place = mat4x4f(
        s, 0.0, 0.0, 0.0,
        0.0, s, 0.0, 0.0,
        0.0, 0.0, s, 0.0,
        0.0, 0.0, -2048.0, 1.0,
    );
    let projection = depth_projection(vec2f(0.0, 0.5), vec2f(-1.0, 0.0)) * 2.9103830456733704e-11;
    let eye = meshlet_view(place, projection, vec2f(1000.0), 0.5, 1.0).eye;
    return u32(all(abs(eye - vec4f(0.0, 0.0, 134217728.0, 1.0)) < vec4f(64.0, 64.0, 64.0, 0.5)));
}

// Both cameras see the back of the meshlet. At a 6 to 1 stretch, skip it. At
// 12 to 1, rounding makes the facing test unreliable, so keep it. The first pair
// uses perspective and the second uses an orthographic projection.
@expects(vec4u(0u, 1u, 0u, 1u))
fn test_very_uneven_instances_keep_meshlets_facing_away() -> vec4u {
    let perspective = depth_projection(vec2f(0.0, 0.1), vec2f(-1.0, 0.0));
    let orthographic = depth_projection(vec2f(0.0001, 1.0), vec2f(0.0, 1.0));
    let away = facing(vec3f(0.0, 0.0, -1.0));
    var kept = vec4u();
    for (var i = 0u; i < 4u; i++) {
        var projection = perspective;
        if i >= 2u { projection = orthographic; }
        var place = moved_by(vec3f(0.0, 0.0, -20.0));
        place[1].y = select(6.0, 12.0, (i & 1u) == 1u);
        kept[i] = u32(sees_meshlet(meshlet_view(place, projection, vec2f(1000.0), 0.1, 1.0), away));
    }
    return kept;
}

// Turning the view by 45 degrees leaves the scale straight ahead unchanged.
// At distance 1, a unit spans 500 pixels across or 250 down. Use the larger
// scale, so an error of 0.1 units at distance 10 spans 500 * 0.1 / 10 = 5 pixels.
@expects(1u)
fn test_a_turned_projection_keeps_the_scale() -> u32 {
    let h = 0.70710678;
    let turned = mat4x4f(
        h, 0.0, 0.0, -h,
        0.0, 1.0, 0.0, 0.0,
        -h, 0.0, 0.0, -h,
        0.0, 0.0, 0.1, 0.0,
    );
    let view = meshlet_view(moved_by(vec3f(0.0)), turned, vec2f(1000.0, 500.0), 0.1, 1.0);
    return near(view_error(view, vec4f(-10.0 * h, 0.0, -10.0 * h, 0.0), 0.1), 5.0);
}

// The instance shear cancels the projection's tilt, so every point in the flat box
// has depth about 0.999994, just inside the near plane. Rounding can tilt the plane
// enough to exclude the box thousands of units from the mesh origin. Keep it.
@expects(1u)
fn test_planes_allow_for_rounding_far_from_the_mesh_origin() -> u32 {
    let place = mat4x4f(
        1.0, 0.0, -0.78125, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    );
    let projection = mat4x4f(
        0.0001220703125, 0.0, 0.0732421875, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 0.09375, 0.0,
        0.0, 0.0, 1.09375, 1.0,
    );
    let z = -1.00006103515625;
    let bounds = MeshletBounds(
        vec4f(4096.0, 0.0, z, 2050.0), vec4f(0.0, 0.0, 0.0, 1.0),
        vec3f(2048.0, -0.5, z), 0.0, vec3f(6144.0, 0.5, z),
    );
    return u32(in_view(meshlet_view(place, projection, vec2f(1000.0), 1.0, 1.0), bounds));
}

// One unit spans 2^33 pixels across or 2^31 down. The larger scale should win
// even though raising 2^33 to the fourth power would overflow a 32-bit float.
@expects(1u)
fn test_a_huge_zoom_keeps_the_scale() -> u32 {
    let projection = mat4x4f(
        4194304.0, 0.0, 0.0, 0.0,
        0.0, 1048576.0, 0.0, 0.0,
        0.0, 0.0, 0.01, 0.0,
        0.0, 0.0, 1.0, 1.0,
    );
    return near(meshlet_view(moved_by(vec3f(0.0)), projection, vec2f(4096.0), 0.5, 1.0).scale, 8589934592.0);
}

// The projection shifts the camera by 12 million units. Moving the mesh nearly as far
// cancels most of that shift. The camera ends up at x = 2/3 or at 0 if the GPU rounds
// the product earlier. The meshlet at x = 0.8 faces either position.
@expects(1u)
fn test_large_offsets_that_cancel_keep_the_right_side() -> u32 {
    let clip_from_view = mat4x4f(
        1.5, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 0.0, -1.0,
        -18000004.0, 0.0, 0.1, 0.0,
    );
    let view_from_mesh = mat4x4f(
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        12000002.0, 0.0, 0.0, 1.0,
    );
    let view = meshlet_view(view_from_mesh, clip_from_view, vec2f(1000.0), 0.1, 1.0);
    let flat = MeshletBounds(
        vec4f(0.8125, 0.0, -1.5, 0.05), vec4f(-1.0, 0.0, 0.0, 0.0),
        vec3f(0.8125, -0.05, -1.55), 0.0, vec3f(0.8125, 0.05, -1.45),
    );
    return u32(sees_meshlet(view, flat));
}

// Halving every matrix entry leaves the projected image unchanged.
@buffer(places, 112u, 0u)
@buffer(groups_out, 36u, 0u)
@setup(prepare)
@expects(vec2u(1u))
fn test_a_scaled_projection_gives_the_same_error() -> vec2u {
    let half_perspective = mat4x4f(
        0.4, 0.0, 0.0, 0.0,
        0.0, 0.5, 0.0, 0.0,
        0.0, 0.0, 0.0, -0.5,
        0.0, 0.0, 0.25, 0.0,
    );
    let half_orthographic = mat4x4f(
        0.04, 0.0, 0.0, 0.0,
        0.0, 0.05, 0.0, 0.0,
        0.0, 0.0, 0.005, 0.0,
        0.0, 0.0, 0.5, 0.5,
    );
    let sphere = vec4f(1.0, 0.0, 0.0, 1.0);
    let image = vec2f(1000.0, 800.0);
    return vec2u(
        near(view_error(meshlet_view(places[TURNED], half_perspective, image, 0.5, 1.0), sphere, 0.1), 4.0),
        near(view_error(meshlet_view(places[TURNED], half_orthographic, image, 0.5, 1.0), sphere, 0.1), 8.0),
    );
}

// One unit spans 800 pixels horizontally and 400 vertically. The larger scale must win
// even after a quarter turn.
@buffer(places, 112u, 0u)
@buffer(groups_out, 36u, 0u)
@setup(prepare)
@expects(vec2u(1u))
fn test_the_error_uses_the_finer_direction() -> vec2u {
    let upright = mat4x4f(
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 0.0, -1.0,
        0.0, 0.0, 0.5, 0.0,
    );
    let rolled = mat4x4f(
        0.0, 1.0, 0.0, 0.0,
        -1.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, -1.0,
        0.0, 0.0, 0.5, 0.0,
    );
    let sphere = vec4f(1.0, 0.0, 0.0, 1.0);
    let image = vec2f(1600.0, 800.0);
    return vec2u(
        near(view_error(meshlet_view(places[TURNED], upright, image, 0.5, 1.0), sphere, 0.1), 8.0),
        near(view_error(meshlet_view(places[TURNED], rolled, image, 0.5, 1.0), sphere, 0.1), 8.0),
    );
}

// Rotating the stretched image by 45 degrees makes both projection rows equally long.
// Neither row alone captures the maximum scale, still 800 pixels per unit.
// The orthographic projection shifts points right with depth. A unit vector halfway
// between x and z spans 400 * sqrt(2) pixels. The mesh scale is 2.
@buffer(places, 112u, 0u)
@buffer(groups_out, 36u, 0u)
@setup(prepare)
@expects(vec2u(1u))
fn test_the_error_covers_the_worst_direction() -> vec2u {
    let half = 0.70710678;
    let rolled = mat4x4f(
        half, half, 0.0, 0.0,
        -0.5 * half, 0.5 * half, 0.0, 0.0,
        0.0, 0.0, 0.0, -1.0,
        0.0, 0.0, 0.5, 0.0,
    );
    let slanted = mat4x4f(
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        1.0, 0.0, 0.001, 0.0,
        0.0, 0.0, 1.0, 1.0,
    );
    let sphere = vec4f(1.0, 0.0, 0.0, 1.0);
    return vec2u(
        near(view_error(meshlet_view(places[TURNED], rolled, vec2f(1600.0), 0.5, 1.0), sphere, 0.1), 8.0),
        near(view_error(meshlet_view(places[TURNED], slanted, vec2f(800.0), 0.5, 1.0), sphere, 0.1), 113.137085),
    );
}

// The projection shifts the camera 3 units right, placing it at z = 1.5 in the rotated
// mesh.
@buffer(places, 112u, 0u)
@buffer(groups_out, 36u, 0u)
@setup(prepare)
@expects(vec4u(1u))
fn test_the_camera_can_be_moved_by_the_projection() -> vec4u {
    let clip_from_view = mat4x4f(
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.3, 0.0, 0.0, -1.0,
        -3.0, 0.0, 0.5, 0.0,
    );
    let off = abs(meshlet_view(places[TURNED], clip_from_view, vec2f(800.0), 0.5, 1.0).eye - vec4f(-10.0, 0.0, 1.5, 1.0));
    return vec4u(off < vec4f(1e-4));
}

// At a nearest distance of 10 units, the first two errors span 8 and 16 pixels. Bits 0
// through 2 identify the selected level. Bit 3 is always set because the fourth meshlet
// has no group.
@buffer(places, 112u, 0u)
@buffer(groups_out, 36u, 0u)
@buffer_view(groups, groups_out)
@setup(prepare)
@expects(vec4u(9u, 10u, 12u, 12u))
fn test_exactly_one_version_is_picked() -> vec4u {
    let thresholds = vec4f(1.0, 10.0, 20.0, 1e29);
    var drawn = vec4u();
    for (var i = 0u; i < 4u; i++) {
        let view = perspective(TURNED, thresholds[i]);
        let fine = Meshlet(0u, 3u, 0u, 1u, 0u, NO_GROUP);
        let middle = Meshlet(0u, 3u, 0u, 1u, 1u, 0u);
        let coarse = Meshlet(0u, 3u, 0u, 1u, 2u, 1u);
        let lone = Meshlet(0u, 3u, 0u, 1u, NO_GROUP, NO_GROUP);
        drawn[i] = u32(picks_meshlet(view, &groups, fine)) + 2u * u32(picks_meshlet(view, &groups, middle))
            + 4u * u32(picks_meshlet(view, &groups, coarse)) + 8u * u32(picks_meshlet(view, &groups, lone));
    }
    return drawn;
}

fn node(sphere: vec4f, error: f32) -> MeshletNode { return MeshletNode(sphere, error, 0u, 0u, 0u); }

// Only the first node needs a visit. The second already has enough detail, the third is
// behind the camera and the fourth is above the view.
@buffer(places, 112u, 0u)
@buffer(groups_out, 36u, 0u)
@setup(prepare)
@expects(vec4u(1u, 0u, 0u, 0u))
fn test_a_node_is_skipped_when_fine_or_out_of_view() -> vec4u {
    let view = perspective(TURNED, 3.0);
    return vec4u(
        u32(visits_node(view, node(vec4f(1.0, 0.0, 0.0, 1.0), 0.1))),
        u32(visits_node(view, node(vec4f(1.0, 0.0, 0.0, 1.0), 0.05))),
        u32(visits_node(view, node(vec4f(-14.0, 0.0, 0.0, 1.0), 9.0))),
        u32(visits_node(view, node(vec4f(1.0, 15.0, 0.0, 1.0), 9.0))),
    );
}

fn facing(axis: vec3f) -> MeshletBounds {
    return MeshletBounds(vec4f(0.0, 0.0, 0.0, 1.0), vec4f(axis, 0.5), vec3f(-0.5), 0.0, vec3f(0.5));
}

// Each pair tests the same meshlet from behind and then from the front. Mirroring
// points the mesh's positive z axis away from the camera.
fn both_sides(turned: MeshletView, back: MeshletView, mirrored: MeshletView) -> vec4u {
    return vec4u(
        u32(sees_meshlet(turned, facing(vec3f(1.0, 0.0, 0.0)))),
        u32(sees_meshlet(back, facing(vec3f(1.0, 0.0, 0.0)))),
        u32(sees_meshlet(mirrored, facing(vec3f(0.0, 0.0, 1.0)))),
        u32(sees_meshlet(mirrored, facing(vec3f(0.0, 0.0, -1.0)))),
    );
}

@buffer(places, 112u, 0u)
@buffer(groups_out, 36u, 0u)
@setup(prepare)
@expects(vec4u(0u, 1u, 0u, 1u))
fn test_meshlets_facing_away_are_skipped() -> vec4u {
    return both_sides(perspective(TURNED, 1.0), perspective(TURNED_BACK, 1.0), perspective(MIRRORED, 1.0));
}

@buffer(places, 112u, 0u)
@buffer(groups_out, 36u, 0u)
@setup(prepare)
@expects(vec4u(0u, 1u, 0u, 1u))
fn test_orthographic_views_skip_meshlets_facing_away() -> vec4u {
    return both_sides(orthographic(TURNED, 1.0), orthographic(TURNED_BACK, 1.0), orthographic(MIRRORED, 1.0));
}

// Facing away does not affect this test. At distance 20 the image ends at y = 20 in
// view space, or y = 10 in mesh space. Only the sphere overlaps the view for the third
// meshlet and only the box overlaps for the fourth. Both meshlets must fail.
@buffer(places, 112u, 0u)
@buffer(groups_out, 36u, 0u)
@setup(prepare)
@expects(vec4u(1u, 1u, 0u, 0u))
fn test_a_meshlet_needs_its_box_and_sphere_in_view() -> vec4u {
    let view = perspective(TURNED, 1.0);
    let cone = vec4f(0.0, 0.0, 0.0, 1.0);
    return vec4u(
        u32(in_view(view, facing(vec3f(1.0, 0.0, 0.0)))),
        u32(in_view(view, MeshletBounds(vec4f(0.0, 10.5, 0.0, 1.0), cone, vec3f(-0.5, 9.5, -0.5), 0.0, vec3f(0.5, 11.5, 0.5)))),
        u32(in_view(view, MeshletBounds(vec4f(0.0, 12.0, 0.0, 4.0), cone, vec3f(-0.1, 11.0, -0.1), 0.0, vec3f(0.1, 13.0, 0.1)))),
        u32(in_view(view, MeshletBounds(vec4f(0.0, 12.0, 0.0, 0.5), cone, vec3f(-9.0, 9.0, -9.0), 0.0, vec3f(9.0, 15.0, 9.0)))),
    );
}
