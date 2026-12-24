//! Estimate the mean, root mean square and largest distance from one mesh to another.
//!
//! Draw points on the first mesh with `surface::area_samples::draw_samples_step`. Use
//! [`sample_job`] to request a nearest-point search on the second mesh for each point. Pass the
//! search results to [`surface_distance_step`].
//!
//! This measures only one direction. For example, an extra piece on the second mesh may leave every
//! distance at zero. Swap the meshes and repeat to check both directions.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::{reduce_argmax_f32, reduce_min_u32, reduce_sum_vec2f};
import nibe_gpu::dispatch::linear_invocation_index;
import package::geom::source::{HIT, RESOURCE};
import package::mesh::layout::INVALID;
import package::spatial::prepared::{PointJob, Prepared, QueryHit};
import package::surface::area_samples::SurfaceSample;

/// Summarize each workgroup's search results.
public const DISTANCE_RUN = 0u;
/// Merge the workgroup summaries into a single report.
public const DISTANCE_FINISH = 1u;

/// Selects a stage of [`surface_distance_step`] and the number of results to include.
public struct DistanceStep {
    /// Run `DISTANCE_RUN` first and `DISTANCE_FINISH` second.
    action: u32,
    /// Total number of points searched across all workgroups.
    samples: u32,
    padding0: u32,
    padding1: u32,
}

/// Summarizes the distance from each sample to its nearest point on the target mesh. All three
/// distances are zero on failure.
public struct SurfaceDistance {
    /// `HIT` on success, the first failed search's status on a search error, or `RESOURCE` if the
    /// results cannot be combined.
    status: u32,
    /// Index of the farthest sample, choosing the lowest index on ties. On failure, the first
    /// failed search's index or `INVALID` if no single search caused the failure.
    sample: u32,
    /// Sum of the distances divided by the sample count.
    mean: f32,
    /// Root mean square distance. Squaring the distances before averaging and taking the square
    /// root gives larger gaps more influence.
    rms: f32,
    /// Greatest distance found. Sampling can miss a larger gap between points.
    largest: f32,
    padding: array<u32, 3>,
}

/// Creates a job to find the nearest point on `mesh` to `sample` at any distance. The job uses the
/// current snapshot in `surface`. An out-of-range mesh index, a sample with face `INVALID` or an
/// unwritten sample produces a job for mesh `INVALID`. Its search returns `RESOURCE`.
public fn sample_job(surface: Prepared, sample: SurfaceSample, mesh: u32) -> PointJob {
    var job = PointJob(sample.point, INVALID, 3.40282346638528859812e38, 0u);
    // A zero-filled row can look like a point on face zero. Valid corner weights sum to one.
    let written = sample.face != INVALID && any(sample.barycentric != vec3f());
    if written && mesh < arrayLength(surface) {
        job.mesh = mesh;
        job.epoch = (*surface)[mesh].epoch;
    }
    return job;
}

/// Writes a distance summary to `report[0]`. Provide at least one sample, one `QueryHit` per sample
/// in `hits`, one `vec4u` in `parts` per `WORKGROUP_SIZE` samples (round up) and one
/// [`SurfaceDistance`] in `report`. Reserve four ordinary scratch words per lane.
///
/// Dispatch `DISTANCE_RUN` with at least one lane per sample, then `DISTANCE_FINISH` with one
/// workgroup. Keep the same buffers, sample count and workgroup size. Every lane must call in
/// uniform control flow with the same `step` within each dispatch. The function supplies the
/// workgroup barriers.
///
/// A failed search sets all distances to zero. Zero samples, short `hits` or `parts` buffers or
/// insufficient scratch in the final stage give `RESOURCE` and sample `INVALID`.
public fn surface_distance_step(step: DistanceStep,
        hits: ptr<storage, array<QueryHit>, read>,
        parts: ptr<storage, array<vec4u>, read_write>,
        report: ptr<storage, array<SurfaceDistance>, read_write>,
        group: vec3u, groups: vec3u, ctx: WorkgroupContext) {
    let rows = (step.samples + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
    let i = linear_invocation_index(group, groups, ctx.index, WORKGROUP_SIZE);

    // Each row stores the sums of distances and squared distances, the largest squared distance and
    // its sample index. A negative maximum flags a failure and the index identifies the first
    // failed search.
    var sum = vec2f();
    var largest = -1.0;
    var index = INVALID;
    var failed = INVALID;
    if step.action == DISTANCE_RUN {
        if i < min(step.samples, arrayLength(hits)) {
            let squared = (*hits)[i].distance_squared;
            index = i;
            if (*hits)[i].status == HIT {
                sum = vec2f(sqrt(squared), squared);
                largest = squared;
            } else {
                failed = i;
            }
        }
    } else {
        for (var k = ctx.index; k < min(rows, arrayLength(parts)); k += WORKGROUP_SIZE) {
            let part = (*parts)[k];
            let squared = bitcast<f32>(part.z);
            if squared < 0.0 {
                failed = min(failed, part.w);
                continue;
            }
            sum += bitcast<vec2f>(part.xy);
            if squared > largest {
                largest = squared;
                index = part.w;
            }
        }
    }
    sum = reduce_sum_vec2f(sum, ctx);
    let most = reduce_argmax_f32(largest, index, ctx);
    failed = reduce_min_u32(failed, ctx);
    let missing = scratch_max_missing(ctx);
    if ctx.index != 0u { return; }

    let part = i / WORKGROUP_SIZE;
    if step.action == DISTANCE_RUN {
        if part < min(rows, arrayLength(parts)) {
            var row = vec4u(bitcast<vec2u>(sum), bitcast<u32>(most.value), most.index);
            if failed != INVALID { row = vec4u(0u, 0u, bitcast<u32>(-1.0), failed); }
            (*parts)[part] = row;
        }
        return;
    }
    if group.x != 0u || group.y != 0u { return; }
    var result: SurfaceDistance;
    let fits = step.samples != 0u && step.samples <= arrayLength(hits)
        && rows <= arrayLength(parts) && missing == 0u;
    if !fits {
        result.status = RESOURCE;
        result.sample = INVALID;
    } else if failed != INVALID {
        result.status = (*hits)[failed].status;
        result.sample = failed;
    } else {
        let mean = sum / f32(step.samples);
        result = SurfaceDistance(HIT, most.index, mean.x, sqrt(mean.y), sqrt(most.value),
                                 array<u32, 3>());
    }
    (*report)[0] = result;
}
