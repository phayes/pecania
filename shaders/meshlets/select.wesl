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
//! Use `meshlets::cull` to handle these steps for moved or scaled instances and for
//! orthographic views.

/// Pass this as `finer` to [`draws`] when the meshlet has no source group.
public const NO_ERROR = 0.0;

const NOT_REPLACED = 1e30;

/// Returns pixels per unit at a distance of one unit in a perspective view. Pass the
/// image height in pixels and the tangent of half the vertical field of view. Both must
/// be positive.
public fn view_scale(height: f32, half_angle_tangent: f32) -> f32 {
    return height / (2.0 * half_angle_tangent);
}

/// Estimates a group or tree node's error in pixels. Pass [`view_scale`] as `scale` and
/// a positive near-plane distance as `near`. Use the same coordinate space for the
/// sphere's center (`xyz`), radius (`w`) and camera position `eye`.
///
/// The estimate uses the distance to the nearest point on the sphere, clamped to at
/// least `near`. It applies at the image center. The same error may span more pixels
/// near the corners of a wide view.
///
/// For fixed `eye`, `near` and `scale`, a coarser group's error is at least its source
/// group's error. Groups without a replacement return `1e30` at every distance.
public fn seen_error(sphere: vec4f, error: f32, eye: vec3f, near: f32, scale: f32) -> f32 {
    return projected_error(error, distance(sphere.xyz, eye) - sphere.w, near, scale);
}

/// Returns the error in pixels at the image center. Use this when you need to supply
/// your own distance `closest` instead of using [`seen_error`]. Distances below `near`
/// count as `near`, which must be positive. Set `scale` to pixels per unit at distance
/// one. An `error` of at least `1e30` returns `1e30` at any distance.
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
