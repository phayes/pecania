//! Choose how much detail to draw and skip meshlets the camera cannot see. All tests
//! run in mesh space, so instances can share the original tables. You can test nodes
//! and meshlets in any order.
//!
//! 1. Build one [`meshlet_view`] per instance.
//! 2. Optionally start at node 0 and follow only branches that pass [`visits_node`].
//! 3. Keep meshlets that pass both [`picks_meshlet`] and [`sees_meshlet`].
//! 4. If you have depth data from surfaces already drawn, skip meshlets that pass
//!    [`hides_meshlet`].
//!
//! Use the same view for every [`picks_meshlet`] call on an instance. Otherwise
//! neighboring parts may switch levels of detail at different times and leave gaps. You
//! can omit or replace [`sees_meshlet`], which only checks visibility.
//!
//! For speed, pass the view straight from its buffer, as in
//! `sees_meshlet(views[i], bounds[m])`. Copying it to a variable first can load parts
//! you don't need.
//!
//! On Metal, compile the passes with strict math. In Rust,
//! `pecania::geometry_pipeline_options` enables it.

import nibe_gpu::geom::box::Box_3d_f32;
import nibe_gpu::geom::frustum::{Frustum, frustum_from_matrix};
import nibe_gpu::geom::plane::{Plane, plane_normalize, plane_signed_distance};
import nibe_gpu::geom::screen_bounds::{box_screen_bounds, box_screen_bounds_reversed};
import nibe_gpu::sampling::depth_pyramid::{depth_pyramid_hidden_texture, depth_pyramid_hidden_texture_reversed};
import nibe_gpu::transforms::affine::affine_inverse;
import package::meshlets::bounds::{MeshletBounds, faces_away};
import package::meshlets::layout::{Meshlet, MeshletGroup, MeshletNode, NO_GROUP};
import package::meshlets::select::{NO_ERROR, draws, projected_error};

/// Camera data for one mesh instance. Build it with [`meshlet_view`] and share it
/// across passes in a buffer. Each view takes 176 bytes.
public struct MeshletView {
    /// The visible region in mesh space.
    frustum: Frustum,
    /// Converts offsets from the camera to vectors used to measure view-space distance.
    /// Usually the upper-left 3 by 3 part of the mesh-to-view matrix.
    axes: mat3x3f,
    /// Camera in mesh space. Perspective views store the position in `xyz` and 1 in
    /// `w`. Orthographic views store the unit viewing direction in `xyz` and 0 in `w`.
    eye: vec4f,
    /// Distance to the near plane in view space. Orthographic views ignore it.
    near: f32,
    /// Pixels per view-space unit, at distance 1 for a perspective view.
    scale: f32,
    /// Upper bound on the factor by which the instance can stretch a vector.
    stretch: f32,
    /// Largest acceptable error in pixels.
    threshold: f32,
}

/// Returns the view for one mesh instance and a perspective or orthographic camera.
///
/// Use the same matrices to build the view and draw the mesh. In the shader, compute
/// `clip_from_view * view_from_mesh` first, then multiply each vertex by that matrix.
/// The visibility tests allow for rounding in that order.
///
/// `view_from_mesh` must be invertible. It can move, rotate, mirror, scale or shear the
/// mesh. Limit translation to about 2^30 units and enlargement or reduction to a factor
/// of about a million. Keep the ratio of the largest stretch to the smallest below
/// about 1,000. Above 8, the view may select extra detail and [`sees_meshlet`] skips
/// the check for triangles facing away.
///
/// For reliable results, rounding should move the mesh by much less than a pixel.
/// A 32-bit float stores about seven significant digits. Keep fine details near the
/// mesh origin if you plan to zoom in. In large worlds, compute `view_from_mesh`
/// relative to the camera.
///
/// `clip_from_view` maps depth to the range 0 to 1 in either direction. The projection
/// may be off-center, rolled, mirrored or oblique. Orthographic cameras must look along
/// negative z in view space.
///
/// With standard depth, rounding can let the GPU draw meshlets beyond the far plane.
/// The view keeps those meshlets. For an instance at the far plane, the test extends
/// the viewing distance by about 6% when the far plane is 10,000 times as far from the
/// camera as the near plane, and by about 60% at a ratio of 100,000. The margin grows
/// for instances farther away. Use reversed depth to avoid this loss of precision.
///
/// Pass the image size in pixels as `image` and the distance to the near plane as
/// `near` (at least `1e-6`). Choose a pixel error budget of `0 <= threshold < 1e30`.
/// It applies straight ahead. At angle `a` off axis, the same error can span up to
/// `1 / cos(a)^2` times as many pixels. That's about 2.4 times as many in the corners
/// of a wide image with a vertical field of view of 60 degrees.
public fn meshlet_view(
    view_from_mesh: mat4x4f, clip_from_view: mat4x4f, image: vec2f, near: f32, threshold: f32,
) -> MeshletView {
    let mesh_from_view = affine_inverse(view_from_mesh);
    var axes = linear_part(view_from_mesh);
    let stretch = longest_stretch(axes);

    // With very uneven scaling, rounding can reverse the distance order of a group and
    // its source. A single scale preserves their order in mesh space. Using the
    // shortest stretch keeps both distance estimates from exceeding the true distances.
    let shortest = 1.0 / longest_stretch(linear_part(mesh_from_view));
    if stretch > MOST_UNEVEN * shortest {
        axes = mat3x3f(shortest, 0.0, 0.0, 0.0, shortest, 0.0, 0.0, 0.0, shortest);
    }

    // Find the camera after combining the matrices. Moving the instance can cancel a
    // projection offset, such as the shift for one eye in a headset. Rescale each row
    // to keep products in range without changing where the viewing rays meet.
    let drawn = transpose(clip_from_view * view_from_mesh);
    let rows = transpose(clip_from_view);
    let perspective = any(rows[3].xyz != vec3f(0.0));
    var last = vec4f(0.0, 0.0, 0.0, sign(rows[3].w));
    if perspective { last = drawn[3] / largest(drawn[3].xyz); }
    let middle = center_of(drawn[0] / largest(drawn[0].xyz), drawn[1] / largest(drawn[1].xyz), last);
    var eye = vec4f();
    var across = rows[0].xyz;
    var down = rows[1].xyz;
    // Dividing by this weight keeps the pixel scale unchanged when the entire
    // projection matrix is scaled.
    var weight = abs(rows[3].w);
    if perspective {
        eye = vec4f(middle.xyz / middle.w, 1.0);
        // A point straight ahead stays at the same pixel as it moves toward the
        // camera. Remove that direction from both rows, even for a rotated projection.
        weight = length(rows[3].xyz);
        let ahead = rows[3].xyz / weight;
        across -= dot(across, ahead) * ahead;
        down -= dot(down, ahead) * ahead;
    } else {
        let backward = dot(vec3f(view_from_mesh[0].z, view_from_mesh[1].z, view_from_mesh[2].z), middle.xyz) > 0.0;
        eye = vec4f(normalize(select(middle.xyz, -middle.xyz, backward)), 0.0);
    }

    let scale = longest_in_image(0.5 * image.x / weight * across, 0.5 * image.y / weight * down);
    let frustum = frustum_in_mesh(view_from_mesh, clip_from_view);
    return MeshletView(frustum, axes, eye, near, scale, stretch, threshold);
}

fn largest(v: vec3f) -> f32 { return max(abs(v.x), max(abs(v.y), abs(v.z))); }

// Returns the most pixels a one-unit step can span in any direction. This is the
// largest singular value of the matrix with rows `across` and `down`.
fn longest_in_image(across: vec3f, down: vec3f) -> f32 {
    // Scale the components to fit in [-1, 1] before squaring. Restore the scale last.
    let size = max(largest(across), largest(down));
    let x = across / size;
    let y = down / size;
    let xx = dot(x, x);
    let yy = dot(y, y);
    return size * sqrt(0.5 * (xx + yy) + length(vec2f(0.5 * (xx - yy), dot(x, y))));
}

// Finds where all viewing rays meet by setting clip x, y and w to zero. For parallel
// rays the result is a direction at infinity, with zero w and the ray axis in xyz.
fn center_of(x: vec4f, y: vec4f, w: vec4f) -> vec4f {
    let yw = cross(y.xyz, w.xyz);
    return vec4f(
        x.w * yw + y.w * cross(w.xyz, x.xyz) + w.w * cross(x.xyz, y.xyz),
        -dot(x.xyz, yw),
    );
}

// Above this ratio of longest to shortest stretch, rounding can change the order
// of distance estimates and make the camera position too uncertain to test facing.
const MOST_UNEVEN = 8.0;

// Allow for rounding during culling and drawing. Apply this fraction to the sizes
// of the terms in each clip coordinate, since large terms can nearly cancel.
const PLANE_MARGIN = 1e-6;

// This cutoff is slightly higher than Nibe's minimum length for normalizing a vector.
const SHORTEST_NORMAL = 1e-15;

fn linear_part(m: mat4x4f) -> mat3x3f { return mat3x3f(m[0].xyz, m[1].xyz, m[2].xyz); }

// Find the view boundaries before moving them into mesh space. Combining the
// matrices first can lose precision when locating a distant far plane.
fn frustum_in_mesh(view_from_mesh: mat4x4f, clip_from_view: mat4x4f) -> Frustum {
    var frustum = frustum_from_matrix(clip_from_view);
    let rows = transpose(clip_from_view);
    for (var i = 0u; i < 6u; i++) {
        // An infinite far plane has a zero normal. If the normal is too short to
        // use reliably, give every point a positive distance so it passes this plane.
        let first = select(rows[3], vec4f(0.0), i == 4u);
        let second = select(rows[i / 2u], -rows[i / 2u], (i & 1u) == 1u);
        let raw = length(first.xyz + second.xyz);
        if raw < SHORTEST_NORMAL {
            frustum.planes[i] = Plane(vec3f(), 1.0);
            continue;
        }

        let plane = frustum.planes[i];
        let turned = vec4f(plane.normal, plane.offset) * view_from_mesh;
        let moved = plane_normalize(Plane(turned.xyz, turned.w));

        // Near a boundary, two large clip coordinates can differ by very little.
        // Allow for rounding in both and move the plane outward by the equivalent
        // distance in mesh units.
        let reach = abs(plane.offset) + 2.0 * length(view_from_mesh[3].xyz);
        let sizes = (length(first.xyz) + length(second.xyz)) * reach + abs(first.w) + abs(second.w);
        let margin = PLANE_MARGIN * sizes / raw / length(turned.xyz);
        frustum.planes[i] = Plane(moved.normal, moved.offset + margin);
    }
    return frustum;
}

// Bounds how much the matrix can stretch a unit vector. The largest absolute row sum of
// `transpose(m) * m` bounds the squared stretch and is exact for perpendicular columns.
fn longest_stretch(m: mat3x3f) -> f32 {
    let squares = transpose(m) * m;
    let sums = vec3f(
        dot(abs(squares[0]), vec3f(1.0)), dot(abs(squares[1]), vec3f(1.0)), dot(abs(squares[2]), vec3f(1.0)),
    );
    return sqrt(max(sums.x, max(sums.y, sums.z)));
}

/// Estimates a group or node's error in pixels straight ahead of the camera, where the
/// [`meshlet_view`] threshold applies. Pass its stored `sphere` and `error`. Groups
/// without a replacement return `1e30`.
public fn view_error(view: MeshletView, sphere: vec4f, error: f32) -> f32 {
    let scale = view.scale * view.stretch;
    if view.eye.w == 0.0 { return projected_error(error, 1.0, 1.0, scale); }
    // Subtract before transforming to preserve precision far from the camera.
    let apart = length(view.axes * (sphere.xyz - view.eye.xyz));
    return projected_error(error, apart - view.stretch * sphere.w, view.near, scale);
}

/// Returns false when you can skip the entire branch because it lies outside the view
/// or coarser detail suffices. On true, visit the children. At a leaf, test the
/// meshlets in `node.group`.
public fn visits_node(view: MeshletView, node: MeshletNode) -> bool {
    // Allow for pipelines rounding the error differently so this test keeps the branch
    // open if `picks_meshlet` could select a meshlet below it.
    return view_error(view, node.sphere, node.error) * (1.0 + 1.0 / 65536.0) > view.threshold
        && overlaps_sphere(view.frustum, node.sphere.xyz, node.sphere.w + slack_at(node.sphere));
}

/// Returns true if the view selects this meshlet's level of detail. Use the meshlet's
/// own group table and the same view throughout the instance so exactly one version of
/// each surface region passes. Meshlets without a group always pass.
public fn picks_meshlet(
    view: MeshletView, groups: ptr<storage, array<MeshletGroup>, read>, meshlet: Meshlet,
) -> bool {
    if meshlet.group == NO_GROUP { return true; }
    let own = view_error(view, (*groups)[meshlet.group].sphere, (*groups)[meshlet.group].error);
    var finer = NO_ERROR;
    if meshlet.source != NO_GROUP {
        finer = view_error(view, (*groups)[meshlet.source].sphere, (*groups)[meshlet.source].error);
    }
    return draws(finer, own, view.threshold);
}

/// Returns false when the test can rule out the meshlet because it lies outside the view
/// or all its triangles face away. A true result means it might be visible. The test
/// can keep meshlets just outside the view or with triangles facing many directions.
/// With very uneven scaling, it checks only the view boundaries (see [`meshlet_view`]).
///
/// Front faces must wind counterclockwise in mesh space. Use [`in_view`] instead for
/// clockwise front faces or when drawing both sides.
///
/// Mirroring either the instance or the projection reverses the winding on screen.
/// Switch the front face setting or swap two corners of each triangle. If both are
/// mirrored, leave the winding unchanged.
///
/// For a roughly pixel-sized triangle seen almost edge-on, rounding can reverse the
/// winding. The GPU may draw a pixel that this test skips.
public fn sees_meshlet(view: MeshletView, bounds: MeshletBounds) -> bool {
    return !turned_away(view, bounds) && in_view(view, bounds);
}

/// Returns true if the meshlet may be in view, regardless of which way it faces.
/// Meshlets just outside the view can pass. This test clips at the near plane, so avoid
/// it for shadow casters drawn with depth clipping disabled.
public fn in_view(view: MeshletView, bounds: MeshletBounds) -> bool {
    let slack = slack_at(bounds.sphere);
    return overlaps_sphere(view.frustum, bounds.sphere.xyz, bounds.sphere.w + slack)
        && overlaps_box(view.frustum, bounds.low - slack, bounds.high + slack);
}

// These tests give the same answers as Nibe's `frustum_overlaps_sphere` and
// `frustum_overlaps_box`, except that the box must not be inverted. Nibe's loop over the
// planes made culling much slower on an M1 Max, so name each plane here.
private fn overlaps_sphere(frustum: Frustum, center: vec3f, radius: f32) -> bool {
    let sides = vec4f(
        plane_signed_distance(frustum.planes[0], center), plane_signed_distance(frustum.planes[1], center),
        plane_signed_distance(frustum.planes[2], center), plane_signed_distance(frustum.planes[3], center),
    );
    let ends = vec2f(
        plane_signed_distance(frustum.planes[4], center), plane_signed_distance(frustum.planes[5], center),
    );
    return !(any(sides < vec4f(-radius)) | any(ends < vec2f(-radius)));
}

private fn overlaps_box(frustum: Frustum, low: vec3f, high: vec3f) -> bool {
    let sides = vec4f(
        farthest_inward(frustum.planes[0], low, high), farthest_inward(frustum.planes[1], low, high),
        farthest_inward(frustum.planes[2], low, high), farthest_inward(frustum.planes[3], low, high),
    );
    let ends = vec2f(
        farthest_inward(frustum.planes[4], low, high), farthest_inward(frustum.planes[5], low, high),
    );
    return !(any(sides < vec4f(0.0)) | any(ends < vec2f(0.0)));
}

// Returns the signed distance of the box corner that lies farthest inside the plane.
private fn farthest_inward(plane: Plane, low: vec3f, high: vec3f) -> f32 {
    return plane_signed_distance(plane, select(low, high, plane.normal > vec3f(0.0)));
}

// Far from the mesh origin, rounding can shift a point across a view plane. Expand
// the bounds to cover this error in addition to the margin on the plane itself.
fn slack_at(sphere: vec4f) -> f32 { return 2.0 * PLANE_MARGIN * (largest(sphere.xyz) + sphere.w); }

fn turned_away(view: MeshletView, bounds: MeshletBounds) -> bool {
    // For very uneven scaling, meshlet_view sets every axis length to the shortest
    // stretch. Otherwise the first axis is at least that long. This comparison
    // therefore skips the facing test only in the first case.
    let even = view.stretch <= MOST_UNEVEN * length(view.axes[0]);
    let parallel = dot(view.eye.xyz, bounds.cone.xyz) > bounds.cone.w;
    // Keep this as one expression. With early returns, `sees_meshlet` gave wrong results on
    // Metal. See "Early returns can change results on Metal" in docs/known_issues.md.
    return even & select(faces_away(bounds, view.eye.xyz), parallel, view.eye.w == 0.0);
}

/// Returns true only when surfaces in the depth buffer hide the entire meshlet. Use
/// standard depth (0 at the near plane, 1 at the far plane). Check [`sees_meshlet`]
/// first because meshlets outside the image return false here.
///
/// Build `pyramid` from the depth buffer with `nibe_gpu::sampling::depth_pyramid`. Its
/// full-resolution level must match the viewport exactly. For a viewport inside a
/// larger texture, such as half a split screen, copy just that region into its own
/// pyramid. Keep the viewport depth range at 0 to 1. With multisampling, store the
/// farthest sample of each pixel.
///
/// Use the instance's mesh-to-clip matrix for the frame that produced the depth buffer.
/// When drawing, multiply vertices directly by that same `clip_from_mesh` matrix. Two
/// separate transforms through view space can round differently and hide a visible
/// meshlet.
///
/// For a previous frame, use the instance's matrix from that frame. A hidden meshlet
/// may now be visible. Retest it against the current frame's depth before skipping it.
///
/// This test uses `bounds` to predict where the meshlet can appear and how close it
/// can be to the camera. It can hide visible pixels if those predictions are wrong.
/// Don't use it if you move vertices outside `bounds`, write depth in the fragment
/// shader, bias depth toward the camera or disable depth clipping.
///
/// `depth_step` accounts for the spacing between stored depth values. Use 0 for
/// `depth32float`, `1.0 / 65535.0` for `depth16unorm` and `1.0 / 16777215.0` for
/// 24-bit depth. For `depth24plus` with unknown precision, use the 24-bit value.
public fn hides_meshlet(
    pyramid: texture_2d<f32>, clip_from_mesh: mat4x4f, bounds: MeshletBounds, depth_step: f32,
) -> bool {
    let seen = box_screen_bounds(clip_from_mesh, Box_3d_f32(bounds.low, bounds.high));
    return seen.bounded && depth_pyramid_hidden_texture(pyramid, seen.rect, seen.nearest_depth - depth_step);
}

/// Tests for hidden meshlets like [`hides_meshlet`] with depth reversed (1 at the near
/// plane, 0 at the far plane). The same requirements apply.
public fn hides_meshlet_reversed(
    pyramid: texture_2d<f32>, clip_from_mesh: mat4x4f, bounds: MeshletBounds, depth_step: f32,
) -> bool {
    let seen = box_screen_bounds_reversed(clip_from_mesh, Box_3d_f32(bounds.low, bounds.high));
    return seen.bounded && depth_pyramid_hidden_texture_reversed(pyramid, seen.rect, seen.nearest_depth + depth_step);
}
