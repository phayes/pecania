// Summaries can feed a later collective without storage or a new dispatch.
import pecania::workgroup::summary::{
    SummaryReport, summarize_mesh, SUMMARY_READY, SUMMARY_REFUSED, SUMMARY_INSUFFICIENT_SCRATCH,
};
import pecania::workgroup::layout::set_mesh_revision;
import package::flat_support::build_mesh;
import workgroup::context::{WorkgroupContext, WORKGROUP_SIZE};
import workgroup::scratch::{SCRATCH_SIZE, scratch_acquire, scratch_release, scratch_max_missing};
import nibe_gpu::collectives::broadcast::broadcast_u32;
import nibe_gpu::collectives::reduce::reduce_sum_u32;

@group(1) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(1) @binding(1) var<storage, read_write> tris: array<u32>;

fn triangle(ctx: WorkgroupContext) {
    if ctx.index == 0u {
        tris[0] = 0u;
        tris[1] = 1u;
        tris[2] = 2u;
        build_mesh(&mesh, &tris, 1u, 4u);
        set_mesh_revision(&mesh, 0u, 17u);
    }
    storageBarrier();
}

fn cleared(r: SummaryReport) -> bool {
    let c = r.counts;
    return r.revision == 0u && c.vertices == 0u && c.isolated == 0u &&
        c.edges == 0u && c.faces == 0u && c.boundary_edges == 0u;
}

@buffer(mesh, 43u, 0xffffffffu)
@buffer(tris, 3u, 0u)
@expects(1u)
fn test_every_lane_can_consume_the_report(ctx: WorkgroupContext) -> u32 {
    triangle(ctx);
    let r = summarize_mesh(&mesh, 0u, ctx);
    let c = r.counts;
    let good = r.status == SUMMARY_READY && r.revision == 17u && r.missing == 0u &&
        c.vertices == 3u && c.isolated == 1u && c.edges == 3u &&
        c.faces == 1u && c.boundary_edges == 3u;
    if broadcast_u32(u32(good), 0u, ctx) == 0u { return 0u; }
    let votes = reduce_sum_u32(u32(good), ctx);
    // A second small reduction alone might miss a leaked allocation.
    let all_words = scratch_acquire(SCRATCH_SIZE, ctx);
    let released = scratch_release(all_words, ctx);
    let missing = scratch_max_missing(ctx);
    return u32(votes == WORKGROUP_SIZE && released && missing == 0u);
}

@buffer(mesh, 43u, 0xffffffffu)
@buffer(tris, 3u, 0u)
@expects(1u)
fn test_shortfall_survives_release_and_refusal_has_priority(ctx: WorkgroupContext) -> u32 {
    triangle(ctx);
    let held = scratch_acquire(SCRATCH_SIZE, ctx);
    let short = summarize_mesh(&mesh, 0u, ctx);
    scratch_release(held, ctx);
    let refused = summarize_mesh(&mesh, 1u, ctx);
    let again = summarize_mesh(&mesh, 0u, ctx);
    return u32(short.status == SUMMARY_INSUFFICIENT_SCRATCH && cleared(short) &&
        short.missing == 2u * WORKGROUP_SIZE && refused.status == SUMMARY_REFUSED &&
        refused.missing == 0u && cleared(refused) &&
        again.status == SUMMARY_INSUFFICIENT_SCRATCH && cleared(again) && again.missing == short.missing);
}
