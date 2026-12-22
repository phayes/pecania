// Checks what one camera needs to draw. Unless a test says otherwise, an instance is
// twice its original size, turned by a quarter and 20 units in front of the camera.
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

// Each matrix moves the mesh from its own space into the view.
fn prepare(@builtin(local_invocation_index) lane: u32) {
    if lane != 0u { return; }
    let moved = vec4f(0.0, 0.0, -20.0, 1.0);
    let y = vec4f(0.0, 1.0, 0.0, 0.0);
    let z = vec4f(0.0, 0.0, 1.0, 0.0);
    // The mesh's +x axis points away from the camera, or towards it.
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
    // Three versions of one surface at the origin. The last has no replacement.
    let sphere = vec4f(0.0, 0.0, 0.0, 5.0);
    groups_out[0] = MeshletGroup(sphere, 0.1, 0u, 1u, 0u, 0.5, 0u, vec2u());
    groups_out[1] = MeshletGroup(sphere, 0.2, 1u, 1u, 1u, 0.5, 0u, vec2u());
    groups_out[2] = MeshletGroup(sphere, 3.4028234e38, 2u, 1u, 2u, 1.0, 2u, vec2u());
}

// One unit covers 400 pixels at distance one, both across and down. The view reaches
// 1.25 units to the side and 1 unit up at that distance.
fn perspective(place: u32, threshold: f32) -> MeshletView {
    let clip_from_view = mat4x4f(
        0.8, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 0.0, -1.0,
        0.0, 0.0, 0.5, 0.0,
    );
    return meshlet_view(places[place], clip_from_view, vec2f(1000.0, 800.0), 0.5, threshold);
}

// The view is 25 units wide, 20 units high and 100 units deep, so one unit covers 40
// pixels.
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

// Turned: the center is 22 units away and the radius 2, so an error of 0.2 is seen from
// 20 units: 0.2 / 20 * 400 = 4. Stretched: the radius grows to 6 and the error to 0.21,
// so 0.21 / 14 * 400 = 6. A camera inside the sphere sees the error at the near plane:
// 0.2 / 0.5 * 400 = 160.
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

// An error of 0.1 becomes 0.2 units, or 8 pixels, at any distance.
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

// This shear lengthens some vectors by (1 + sqrt(5)) / 2 = 1.618. The bound may be a
// little higher but never lower.
@buffer(places, 112u, 0u)
@buffer(groups_out, 36u, 0u)
@setup(prepare)
@expects(vec2u(1u))
fn test_shear_never_hides_an_error() -> vec2u {
    let stretch = perspective(SHEARED, 1.0).stretch;
    return vec2u(u32(stretch >= 1.618), u32(stretch < 1.8));
}

// This instance is squashed almost flat, so distances to its camera lose most of their
// digits. The outer sphere holds the inner one with the margin that the tables have, so its
// error must not come out smaller.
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
    // At its true distance of 17.6 units or more, the error covers at most 1.02 pixels.
    return vec2u(u32(outer >= inner), u32(inner >= 0.7));
}

// The far plane is 32,769 units away. The first sphere ends about 45 units before it and
// the second starts about 190 units behind it.
@buffer(places, 112u, 0u)
@buffer(groups_out, 36u, 0u)
@setup(prepare)
@expects(vec2u(1u, 0u))
fn test_a_distant_far_plane_stays_in_place() -> vec2u {
    let clip_from_view = mat4x4f(
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, -1.0000305, -1.0,
        0.0, 0.0, -1.0000305, 0.0,
    );
    let view = meshlet_view(places[ENLARGED], clip_from_view, vec2f(1000.0), 1.0, 1.0);
    return vec2u(
        u32(visits_node(view, node(vec4f(0.0, 0.0, -32655.0, 4.0), 1e30))),
        u32(visits_node(view, node(vec4f(0.0, 0.0, -32900.0, 4.0), 1e30))),
    );
}

// Halving every entry of a projection changes nothing in the image.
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

// The image is wider than the view needs, so one unit covers 800 pixels across and 400
// down. The larger number counts, even when the projection turns the image by a quarter.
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

// The projection puts the camera 3 units to the right, which is z = 1.5 in the turned mesh.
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

// The spheres are 10 units away, so the first two errors cover 8 and 16 pixels. Bits 0 to 2
// say which versions are drawn. The fourth meshlet has no group and is always drawn.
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

// The first node is in view and needs more detail. The others are fine enough, behind
// the camera and above the view.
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
    return MeshletBounds(vec4f(0.0, 0.0, 0.0, 1.0), vec4f(axis, 0.5), vec3f(-0.5), vec3f(0.5));
}

// Each pair looks at the same meshlet from behind and then from the front. The mirrored
// instance turns the mesh's +z axis away from the camera.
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

// A meshlet facing away is still in view. At distance 20 the image ends at y = 20 in view
// space, or 10 in the mesh. The sphere of the third meshlet reaches into the view but its
// box does not. For the fourth it is the other way around.
@buffer(places, 112u, 0u)
@buffer(groups_out, 36u, 0u)
@setup(prepare)
@expects(vec4u(1u, 1u, 0u, 0u))
fn test_a_meshlet_needs_its_box_and_sphere_in_view() -> vec4u {
    let view = perspective(TURNED, 1.0);
    let cone = vec4f(0.0, 0.0, 0.0, 1.0);
    return vec4u(
        u32(in_view(view, facing(vec3f(1.0, 0.0, 0.0)))),
        u32(in_view(view, MeshletBounds(vec4f(0.0, 10.5, 0.0, 1.0), cone, vec3f(-0.5, 9.5, -0.5), vec3f(0.5, 11.5, 0.5)))),
        u32(in_view(view, MeshletBounds(vec4f(0.0, 12.0, 0.0, 4.0), cone, vec3f(-0.1, 11.0, -0.1), vec3f(0.1, 13.0, 0.1)))),
        u32(in_view(view, MeshletBounds(vec4f(0.0, 12.0, 0.0, 0.5), cone, vec3f(-9.0, 9.0, -9.0), vec3f(9.0, 15.0, 9.0)))),
    );
}
