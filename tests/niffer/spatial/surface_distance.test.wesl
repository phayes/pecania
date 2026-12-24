// Check which mesh snapshot each job searches and how the report summarizes the hits.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::{SCRATCH_SIZE, scratch_acquire, scratch_max_missing, scratch_release};
import pecania::geom::source::{HIT, RESOURCE};
import pecania::spatial::prepared::{PreparedDesc, QueryHit};
import pecania::spatial::surface_distance::{
    DISTANCE_FINISH, DISTANCE_RUN, DistanceStep, SurfaceDistance, sample_job, surface_distance_step,
};
import pecania::surface::area_samples::SurfaceSample;

@group(1) @binding(0) var<storage, read_write> descriptors: array<PreparedDesc>;
@group(1) @binding(1) var<storage, read> surface: array<PreparedDesc>;

const INVALID = 0xffffffffu;

fn set_epochs(ctx: WorkgroupContext) {
    if ctx.index != 0u { return; }
    descriptors[0].epoch = 3u;
    descriptors[1].epoch = 8u;
}

@buffer(descriptors, 32u, 0u)
@buffer_view(surface, descriptors)
@setup(set_epochs)
@expects(0u)
fn test_jobs_follow_the_chosen_snapshot() -> u32 {
    let sample = SurfaceSample(vec3f(1.0, 2.0, 3.0), 4u, vec3f(1.0, 0.0, 0.0));
    let job = sample_job(&surface, sample, 1u);
    if job.mesh != 1u || job.epoch != 8u { return 1u; }
    if any(job.point != vec3f(1.0, 2.0, 3.0)) { return 2u; }

    // The search should accept squared distances up to the largest finite `f32`.
    if bitcast<u32>(job.max_d2) != 0x7f7fffffu { return 3u; }

    // Reject an out-of-range mesh, a failed draw and an unwritten sample.
    if sample_job(&surface, sample, 2u).mesh != INVALID { return 4u; }
    if sample_job(&surface, SurfaceSample(vec3f(), INVALID, vec3f()), 1u).mesh != INVALID {
        return 5u;
    }
    if sample_job(&surface, SurfaceSample(), 1u).mesh != INVALID { return 6u; }
    return 0u;
}

@group(1) @binding(2) var<storage, read_write> found: array<QueryHit>;
@group(1) @binding(3) var<storage, read> hits: array<QueryHit>;
@group(1) @binding(4) var<storage, read_write> parts: array<vec4u>;
@group(1) @binding(5) var<storage, read_write> report: array<SurfaceDistance>;

// Distances 1, 4, 2, 4 and 0 give a tie for the maximum at indices 1 and 3.
fn place_hits(ctx: WorkgroupContext) {
    if ctx.index != 0u { return; }
    let squared = array(1.0, 16.0, 4.0, 16.0, 0.0);
    for (var i = 0u; i < 5u; i++) {
        found[i].distance_squared = squared[i];
        found[i].status = HIT;
    }
}

// Simulate enough groups to cover every result even with one lane, then merge their summaries.
fn combine(samples: u32, ctx: WorkgroupContext) {
    let groups = vec3u((samples + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE, 1u, 1u);
    for (var g = 0u; g < groups.x; g++) {
        surface_distance_step(DistanceStep(DISTANCE_RUN, samples, 0u, 0u), &hits, &parts, &report,
                              vec3u(g, 0u, 0u), groups, ctx);
    }
    storageBarrier();
    surface_distance_step(DistanceStep(DISTANCE_FINISH, samples, 0u, 0u), &hits, &parts, &report,
                          vec3u(), vec3u(1u), ctx);
    storageBarrier();
}

@buffer(found, 60u, 0u)
@buffer_view(hits, found)
@buffer(parts, 20u, 77u)
@buffer(report, 8u, 77u)
@setup(place_hits)
@expects(0u)
fn test_distances_combine(ctx: WorkgroupContext) -> u32 {
    combine(5u, ctx);

    // Claim all scratch memory to verify that both stages released it.
    let rest = scratch_acquire(SCRATCH_SIZE, ctx);
    scratch_release(rest, ctx);
    if scratch_max_missing(ctx) != 0u { return 1u; }

    if report[0].status != HIT || report[0].sample != 1u { return 2u; }
    if abs(report[0].mean - 11.0 / 5.0) > 1e-6 { return 3u; }
    if abs(report[0].rms * report[0].rms - 37.0 / 5.0) > 1e-5 { return 4u; }
    if report[0].largest != 4.0 { return 5u; }
    return 0u;
}

@buffer(found, 60u, 0u)
@buffer_view(hits, found)
@buffer(parts, 20u, 77u)
@buffer(report, 8u, 77u)
@setup(place_hits)
@expects(0u)
fn test_distances_need_hits_and_scratch(ctx: WorkgroupContext) -> u32 {
    // Delay returning the first error so all lanes participate in every collective call.
    var failure = 0u;

    // Check an empty request and a request for six hits from a five-row buffer.
    for (var samples = 0u; samples <= 6u; samples += 6u) {
        combine(samples, ctx);
        if failure == 0u && !failed_report() { failure = 1u + samples; }
    }

    // Hold the entire scratch allocation while combining five valid results.
    let held = scratch_acquire(SCRATCH_SIZE, ctx);
    combine(5u, ctx);
    scratch_release(held, ctx);
    if failure == 0u && !failed_report() { failure = 5u; }
    return failure;
}

fn failed_report() -> bool {
    let found = report[0];
    return found.status == RESOURCE && found.sample == INVALID && found.mean == 0.0
        && found.rms == 0.0 && found.largest == 0.0;
}
