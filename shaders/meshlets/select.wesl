//! Choose which meshlets of a level-of-detail hierarchy to draw. The hierarchy
//! stores how far each simplified group may be from the original surface. A
//! renderer draws the coarsest version whose error is too small to see.
//!
//! Every meshlet can be tested on its own. Meshlets that are replaced together see
//! the same error and sphere, so they agree, and the drawn surface has no gaps.
//!
//! ### Choose meshlets
//!
//! 1. Compute a [`view_scale`] once per view.
//! 2. For the group that a meshlet belongs to, and for the finer group it was made
//!    from, compute the [`seen_error`].
//! 3. Draw the meshlet if [`draws`] returns true for these errors.
//!
//! To avoid testing every meshlet, walk the tree of the hierarchy from the root and
//! skip each node whose own [`seen_error`] is at most the threshold. No meshlet of
//! the groups below it can be drawn.

/// The error of a meshlet that was not simplified. Use it with [`draws`] when a
/// meshlet has no finer group.
public const NO_ERROR = 0.0;

const NOT_REPLACED = 1e30;

/// Returns the number of pixels that a length of 1 covers at a distance of 1, for
/// a perspective view. `height` is the height of the image in pixels and
/// `half_angle_tangent` the tangent of half the vertical field of view, both
/// positive.
public fn view_scale(height: f32, half_angle_tangent: f32) -> f32 {
    return height / (2.0 * half_angle_tangent);
}

/// Returns about how many pixels an error covers in a perspective view. `sphere`
/// holds the center and radius of the group or node that has the error, in the same
/// space as `eye`. `near` is the distance to the near plane and must be positive.
///
/// The error counts as if it were at the closest point of the sphere, in the middle
/// of the image. Towards the corners of a wide view it can cover more pixels.
///
/// As long as every call uses the same `eye`, `near` and `scale`, a coarser group
/// never has a smaller seen error than the group it replaces. The result for a group
/// that nothing replaces is 1e30, so keep thresholds below that.
public fn seen_error(sphere: vec4f, error: f32, eye: vec3f, near: f32, scale: f32) -> f32 {
    // Distance must not make this group look acceptable.
    if error >= NOT_REPLACED { return NOT_REPLACED; }
    let closest = distance(sphere.xyz, eye) - sphere.w;
    return min(error / max(closest, near) * scale, NOT_REPLACED);
}

/// Returns whether to draw a meshlet. `finer` is the seen error of the group it was
/// made from, or [`NO_ERROR`]. `own` is the seen error of the group it belongs to.
/// `threshold` is the largest acceptable error in pixels, and must be the same for
/// all meshlets of a view.
public fn draws(finer: f32, own: f32, threshold: f32) -> bool {
    return finer <= threshold && own > threshold;
}
