//! Decide which meshlets one camera needs to draw. Work out the camera once per mesh
//! instance, then test tree nodes and meshlets in any order. Every test runs in the
//! mesh's own space, so the tables stay as they were built.
//!
//! 1. Call [`meshlet_view`] once for each instance.
//! 2. Optionally walk the tree from node 0. Follow only the nodes that pass
//!    [`visits_node`].
//! 3. Keep a meshlet if [`picks_meshlet`] and [`sees_meshlet`] both return true.
//!
//! [`picks_meshlet`] chooses the level of detail. It has to use the same view for all
//! meshlets of an instance, or gaps can open. [`sees_meshlet`] only skips meshlets that
//! cannot appear in the image, so you can leave it out or replace it.
//!
//! On Metal, compile the passes with strict math. In Rust,
//! `pecania::geometry_pipeline_options` turns it on.

import nibe_gpu::geom::box::Box_3d_f32;
import nibe_gpu::geom::frustum::{
    Frustum, frustum_all_planes, frustum_from_matrix, frustum_overlaps_box, frustum_overlaps_sphere,
};
import nibe_gpu::geom::plane::{Plane, plane_normalize};
import nibe_gpu::transforms::affine::affine_inverse;
import package::meshlets::bounds::{MeshletBounds, faces_away};
import package::meshlets::layout::{Meshlet, MeshletGroup, MeshletNode, NO_GROUP};
import package::meshlets::select::{NO_ERROR, draws, projected_error};

/// One camera as seen from one mesh instance. Build it with [`meshlet_view`]. You can
/// store it in a buffer and share it between passes. It takes 176 bytes.
public struct MeshletView {
    /// The visible region in mesh space.
    frustum: Frustum,
    /// Turns offsets from the camera into view-space distances. Usually the first three
    /// columns of the matrix from mesh to view space.
    axes: mat3x3f,
    /// The camera in mesh space. For a perspective view, `xyz` is its position and `w`
    /// is 1. For an orthographic view, `xyz` is the unit viewing direction and `w` is 0.
    eye: vec4f,
    /// Distance to the near plane in view space. Orthographic views ignore it.
    near: f32,
    /// Pixels per view-space unit, at distance 1 for a perspective view.
    scale: f32,
    /// The most that the instance's transform can lengthen a vector.
    stretch: f32,
    /// Largest acceptable error in pixels.
    threshold: f32,
}

/// Prepares a perspective or orthographic camera for one mesh instance.
///
/// `view_from_mesh` places the instance in view space. It must be invertible and may
/// move, rotate, mirror, scale and shear. It must not shrink or enlarge the mesh by more
/// than about a million times or move it by more than about 2^30 units. For large worlds,
/// compute it relative to the camera to keep it accurate. An instance that is stretched
/// more than 8 times as much in one direction as in another can get more detail than it
/// needs.
///
/// `clip_from_view` is the projection, with depth from 0 to 1 in either direction. It can
/// be off-center, rolled, mirrored or oblique. An orthographic camera must look towards
/// negative z in view space. With standard depth, a far plane more than about 100,000
/// times as far as the near plane is inaccurate, so prefer reversed depth.
///
/// `image` is the size of the image in pixels. `near` is the distance to the near plane,
/// at least 1e-6. `threshold` is the error to accept in pixels, from 0 up to but not
/// including `1e30`. It holds straight ahead of the camera. At an angle `a` to the side,
/// an error can cover up to `1 / cos(a)^2` times as many pixels, about 2.4 times in the
/// corners of a wide image with a vertical field of view of 60 degrees.
public fn meshlet_view(
    view_from_mesh: mat4x4f, clip_from_view: mat4x4f, image: vec2f, near: f32, threshold: f32,
) -> MeshletView {
    let mesh_from_view = affine_inverse(view_from_mesh);
    var axes = linear_part(view_from_mesh);
    let stretch = longest_stretch(axes);

    // Rounding in a very uneven transform could put a group's distance and its source's in
    // the wrong order. Distances in the mesh keep their order. Scaled by the shortest
    // stretch, they are never too long.
    let shortest = 1.0 / longest_stretch(linear_part(mesh_from_view));
    if stretch > MOST_UNEVEN * shortest {
        axes = mat3x3f(shortest, 0.0, 0.0, 0.0, shortest, 0.0, 0.0, 0.0, shortest);
    }

    // Move the camera into the mesh. The projection can hold an offset, such as one for each
    // eye of a headset.
    let rows = transpose(clip_from_view);
    let middle = center_of(rows[0], rows[1], rows[3]);
    var eye = vec4f();
    // Dividing by the weight gives multiples of one projection the same scale.
    var weight = length(rows[3].xyz);
    if weight > 0.0 {
        eye = vec4f((mesh_from_view * vec4f(middle.xyz / middle.w, 1.0)).xyz, 1.0);
    } else {
        let ahead = select(middle.xyz, -middle.xyz, middle.z > 0.0);
        eye = vec4f(normalize(linear_part(mesh_from_view) * ahead), 0.0);
        weight = abs(rows[3].w);
    }

    // The length of a row stays the same when the projection turns the image. Its third
    // entry only shifts the image.
    let half = 0.5 * image * vec2f(length(rows[0].xy), length(rows[1].xy)) / weight;
    return MeshletView(
        frustum_in_mesh(view_from_mesh, clip_from_view), axes, eye, near, max(half.x, half.y), stretch, threshold,
    );
}

// Returns the point with clip x, y and w all zero, in homogeneous coordinates. All viewing
// rays pass through it. If they are parallel, its `w` is zero and `xyz` their direction.
fn center_of(x: vec4f, y: vec4f, w: vec4f) -> vec4f {
    let yw = cross(y.xyz, w.xyz);
    return vec4f(
        x.w * yw + y.w * cross(w.xyz, x.xyz) + w.w * cross(x.xyz, y.xyz),
        -dot(x.xyz, yw),
    );
}

// Largest ratio of stretches for which the margins in the tables cover the rounding in
// `axes * (center - eye)`.
const MOST_UNEVEN = 8.0;

// Moves the planes outward by this fraction of their distance to cover rounding.
const PLANE_MARGIN = 1e-6;

fn linear_part(m: mat4x4f) -> mat3x3f { return mat3x3f(m[0].xyz, m[1].xyz, m[2].xyz); }

// Finds the planes in view space first. Taking them from the product of the matrices would
// lose most digits of a distant far plane.
fn frustum_in_mesh(view_from_mesh: mat4x4f, clip_from_view: mat4x4f) -> Frustum {
    var frustum = frustum_from_matrix(clip_from_view);
    for (var i = 0u; i < 6u; i++) {
        let plane = vec4f(frustum.planes[i].normal, frustum.planes[i].offset) * view_from_mesh;
        let moved = plane_normalize(Plane(plane.xyz, plane.w));
        frustum.planes[i] = Plane(moved.normal, moved.offset + PLANE_MARGIN * abs(moved.offset));
    }
    return frustum;
}

// Bounds the largest singular value. The largest row sum of `transpose(m) * m` bounds its
// square, and equals it when the columns are perpendicular.
fn longest_stretch(m: mat3x3f) -> f32 {
    let squares = transpose(m) * m;
    let sums = vec3f(
        dot(abs(squares[0]), vec3f(1.0)), dot(abs(squares[1]), vec3f(1.0)), dot(abs(squares[2]), vec3f(1.0)),
    );
    return sqrt(max(sums.x, max(sums.y, sums.z)));
}

/// Estimates the error of a group or tree node in pixels. Pass its `sphere` and `error`
/// as stored. Groups without a replacement return `1e30`. Like the threshold of
/// [`meshlet_view`], the estimate holds straight ahead of the camera.
public fn view_error(view: MeshletView, sphere: vec4f, error: f32) -> f32 {
    let scale = view.scale * view.stretch;
    if view.eye.w == 0.0 { return projected_error(error, 1.0, 1.0, scale); }
    // Subtract in mesh space first. View-space positions lose digits far from the camera.
    let apart = length(view.axes * (sphere.xyz - view.eye.xyz));
    return projected_error(error, apart - view.stretch * sphere.w, view.near, scale);
}

/// Returns false if nothing below this tree node needs drawing, because finer detail is
/// not needed there or it lies outside the view. Otherwise go on with its children. If
/// it has none, test the meshlets of `node.group`.
public fn visits_node(view: MeshletView, node: MeshletNode) -> bool {
    // Another pipeline may round the same error differently. The margin keeps a node open
    // whenever `picks_meshlet` could still choose one of its meshlets.
    return view_error(view, node.sphere, node.error) * (1.0 + 1.0 / 65536.0) > view.threshold
        && frustum_overlaps_sphere(view.frustum, node.sphere.xyz, node.sphere.w, frustum_all_planes);
}

/// Returns true if this meshlet has the right level of detail for the view. Exactly one
/// version of each part of the surface passes. Pass the group table that belongs to the
/// meshlet. Meshlets without a group always pass.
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

/// Returns false if the meshlet cannot appear in the image, because it lies outside the
/// view or all its triangles face away. Near the edges of the view it can return true for
/// a meshlet that is just outside.
///
/// Front faces have counterclockwise winding in mesh space. If the mesh has clockwise
/// front faces, or you draw back faces too, call [`in_view`] instead.
///
/// A mirrored instance turns counterclockwise triangles clockwise in the image. Draw it
/// with the other front face, or exchange two corners of each triangle.
public fn sees_meshlet(view: MeshletView, bounds: MeshletBounds) -> bool {
    return !turned_away(view, bounds) && in_view(view, bounds);
}

/// Returns false if the meshlet lies outside the view. Near the edges it can return true
/// for a meshlet that is just outside. The view ends at the near plane, so do not use this
/// for shadow casters that you draw with depth clipping turned off.
public fn in_view(view: MeshletView, bounds: MeshletBounds) -> bool {
    return frustum_overlaps_sphere(view.frustum, bounds.sphere.xyz, bounds.sphere.w, frustum_all_planes)
        && frustum_overlaps_box(view.frustum, Box_3d_f32(bounds.low, bounds.high), frustum_all_planes);
}

fn turned_away(view: MeshletView, bounds: MeshletBounds) -> bool {
    if view.eye.w == 0.0 { return dot(view.eye.xyz, bounds.cone.xyz) > bounds.cone.w; }
    return faces_away(bounds, view.eye.xyz);
}
