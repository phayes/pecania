//! Choose the coarsest meshlets that meet a pixel error budget. Each group's error
//! estimates how far its replacement lies from the original surface.
//!
//! 1. Compute [`view_scale`] once for the view.
//! 2. Compute [`seen_error`] for the meshlet's group and its finer source group.
//! 3. Pass the source error first to [`draws`], or [`NO_ERROR`] for original meshlets.
//!
//! Test meshlets in any order. Use the same camera and threshold throughout the view
//! so a group and its replacement agree on when to switch. To skip whole branches,
//! start at the root and skip any node whose [`seen_error`] is at most the threshold.
//!
//! For moved or scaled instances and orthographic views, `meshlets::cull` does these
//! steps for you.

/// Pass this as `finer` to [`draws`] when the meshlet has no source group.
public const NO_ERROR = 0.0;

const NOT_REPLACED = 1e30;

/// Returns pixels per unit at a distance of one unit in a perspective view. Pass the
/// image height in pixels and the tangent of half the vertical field of view. Both must
/// be positive.
public fn view_scale(height: f32, half_angle_tangent: f32) -> f32 {
    return height / (2.0 * half_angle_tangent);
}

/// Estimates a group or node's error in pixels. Use [`view_scale`] for `scale`. Give
/// the sphere's center (`xyz`), radius (`w`) and camera position `eye` in the same
/// space. Pass a positive distance to the near plane.
///
/// The estimate uses the closest point on the sphere, clamped to the near plane. It
/// assumes the center of the image. Error may cover more pixels near the corners of a
/// wide view.
///
/// With the same `eye`, `near` and `scale`, a coarser group's error stays at least as
/// large as its source's. Groups with no replacement return `1e30` at any distance.
public fn seen_error(sphere: vec4f, error: f32, eye: vec3f, near: f32, scale: f32) -> f32 {
    return projected_error(error, distance(sphere.xyz, eye) - sphere.w, near, scale);
}

/// Returns the size in pixels of an error at a distance, in the middle of the image. Use
/// it when [`seen_error`] does not fit your camera. Distances below `near` count as
/// `near`, which must be positive. `scale` is the pixels per unit at distance one. An
/// `error` of `1e30` or more returns `1e30` at any distance.
public fn projected_error(error: f32, closest: f32, near: f32, scale: f32) -> f32 {
    // Keep the last available level visible even at great distances.
    if error >= NOT_REPLACED { return NOT_REPLACED; }
    return min(error / max(closest, near) * scale, NOT_REPLACED);
}

/// Returns true when the finer group's replacement meets the pixel budget but the
/// current group's replacement exceeds it. Pass the source group's projected error (or
/// [`NO_ERROR`]) as `finer` and the current group's as `own`. Use one nonnegative
/// `threshold` below `1e30` for the whole view.
public fn draws(finer: f32, own: f32, threshold: f32) -> bool {
    return finer <= threshold && own > threshold;
}
