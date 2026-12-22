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
//! On Metal, compile the passes with strict math. In Rust,
//! `pecania::geometry_pipeline_options` enables it.

import nibe_gpu::geom::box::Box_3d_f32;
import nibe_gpu::geom::frustum::{
    Frustum, frustum_all_planes, frustum_from_matrix, frustum_overlaps_box, frustum_overlaps_sphere,
};
import nibe_gpu::geom::plane::{Plane, plane_normalize};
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
/// `view_from_mesh` must be invertible. It may translate, rotate, mirror, scale or
/// shear the mesh. Limit scaling in either direction to about a factor of a million and
/// translation to about 2^30 units. In large worlds, compute the transform relative to
/// the camera to preserve precision. If one direction stretches more than 8 times as
/// much as another, the view may select extra detail.
///
/// `clip_from_view` projects to depths between 0 and 1 in either direction. It may be
/// off-center, rolled, mirrored or oblique. Orthographic cameras must look along
/// negative z in view space.
///
/// With standard depth, rounding can make meshlets just beyond a distant far plane
/// visible, so the view keeps them. If the far plane is more than about 100,000 times
/// as distant as the near plane, the view skips few meshlets there. Reversed depth
/// avoids this problem.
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

    // Use the drawing matrix to locate the camera. The instance transform can cancel a
    // projection offset, such as the offset for one eye in a headset.
    let drawn = transpose(clip_from_view * view_from_mesh);
    let middle = center_of(drawn[0], drawn[1], drawn[3]);
    let rows = transpose(clip_from_view);
    var eye = vec4f();
    var across = rows[0].xyz;
    var down = rows[1].xyz;
    // Dividing by this weight keeps the pixel scale unchanged when the entire
    // projection matrix is scaled.
    var weight = length(rows[3].xyz);
    if weight > 0.0 {
        eye = vec4f(middle.xyz / middle.w, 1.0);
        // On the viewing axis, motion along z leaves the pixel position unchanged.
        across.z = 0.0;
        down.z = 0.0;
    } else {
        let backward = dot(vec3f(view_from_mesh[0].z, view_from_mesh[1].z, view_from_mesh[2].z), middle.xyz) > 0.0;
        eye = vec4f(normalize(select(middle.xyz, -middle.xyz, backward)), 0.0);
        weight = abs(rows[3].w);
    }

    let scale = longest_in_image(0.5 * image.x / weight * across, 0.5 * image.y / weight * down);
    let frustum = frustum_in_mesh(view_from_mesh, clip_from_view, length(mesh_from_view[3].xyz));
    return MeshletView(frustum, axes, eye, near, scale, stretch, threshold);
}

// Returns the longest image of a unit vector in pixels. This is the largest singular
// value of the matrix whose rows map offsets to horizontal and vertical pixels.
fn longest_in_image(x: vec3f, y: vec3f) -> f32 {
    let xx = dot(x, x);
    let yy = dot(y, y);
    return sqrt(0.5 * (xx + yy) + length(vec2f(0.5 * (xx - yy), dot(x, y))));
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

// Maximum ratio of longest to shortest stretch for which the table margins cover
// rounding in `axes * (center - eye)`.
const MOST_UNEVEN = 8.0;

// Fraction of the relevant distances added to expand the view planes outward. This
// covers rounding both here and during drawing.
const PLANE_MARGIN = 1e-6;

fn linear_part(m: mat4x4f) -> mat3x3f { return mat3x3f(m[0].xyz, m[1].xyz, m[2].xyz); }

// Extract planes in view space before moving them into mesh space. Combining the
// matrices first loses precision at a distant far plane. `away` measures the distance
// between the two origins in mesh space.
fn frustum_in_mesh(view_from_mesh: mat4x4f, clip_from_view: mat4x4f, away: f32) -> Frustum {
    var frustum = frustum_from_matrix(clip_from_view);
    let rows = transpose(clip_from_view);
    for (var i = 0u; i < 6u; i++) {
        let plane = vec4f(frustum.planes[i].normal, frustum.planes[i].offset) * view_from_mesh;
        let moved = plane_normalize(Plane(plane.xyz, plane.w));

        // Standard depth puts the far plane at the difference of two nearly equal rows.
        // Allow extra room for rounding in that subtraction.
        var loss = 1.0;
        if i == 5u {
            loss = max(1.0, (length(rows[3].xyz) + length(rows[2].xyz)) / length(rows[3].xyz - rows[2].xyz));
        }
        let margin = PLANE_MARGIN * (loss * abs(moved.offset) + away);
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
        && frustum_overlaps_sphere(view.frustum, node.sphere.xyz, node.sphere.w, frustum_all_planes);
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

/// Returns false when the meshlet is outside the view or all its triangles face away. A
/// meshlet just outside the view can still pass.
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
    return frustum_overlaps_sphere(view.frustum, bounds.sphere.xyz, bounds.sphere.w, frustum_all_planes)
        && frustum_overlaps_box(view.frustum, Box_3d_f32(bounds.low, bounds.high), frustum_all_planes);
}

fn turned_away(view: MeshletView, bounds: MeshletBounds) -> bool {
    if view.eye.w == 0.0 { return dot(view.eye.xyz, bounds.cone.xyz) > bounds.cone.w; }
    return faces_away(bounds, view.eye.xyz);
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
