// Two faces share a diagonal. Capture the indexed surface through the same
// ordered dispatches a caller would use, then compare BVH and linear queries.
import package::support::mesh::build_mesh;
import workgroup::context::WorkgroupContext;
import nibe_gpu::spatial::bvh::BvhNode;
import nibe_gpu::spatial::bvh_build::{BvhItem, BvhBranch};
import pecania::mesh::positions::{VertexReport, position_slot, mark_written};
import pecania::geom::source::{SourceTriangle, HIT, EMPTY, BAD_INPUT, RESOURCE};
import pecania::surface::capture::{SurfaceReport, capture_surface};
import pecania::spatial::prepare::{
    Reservation, begin_snapshot, gather_surface, sort_surface, plan_surface, fit_surface,
};
import pecania::spatial::prepared::{
    PreparedDesc, FaceFeatures, PointJob, nearest, feature_mask, STALE, INDEX, FEATURES, prepared_status,
};
import pecania::spatial::query::{BoxJob, overlaps, RayJob, raycast, CAPACITY};

@group(1) @binding(0) var<storage,read_write> mesh: array<u32>;
@group(1) @binding(1) var<storage,read_write> tris: array<u32>;
@group(1) @binding(2) var<storage,read_write> xyz: array<vec4f>;
@group(1) @binding(3) var<storage,read> points: array<vec4f>;
@group(1) @binding(4) var<storage,read_write> stamp: array<VertexReport>;
@group(1) @binding(5) var<storage,read> source: array<VertexReport>;
@group(1) @binding(6) var<storage,read_write> captured: array<SourceTriangle>;
@group(1) @binding(7) var<storage,read> triangles: array<SourceTriangle>;
@group(1) @binding(8) var<storage,read_write> reports: array<SurfaceReport>;
@group(1) @binding(9) var<storage,read> surface: array<SurfaceReport>;
@group(1) @binding(10) var<storage,read> ranges: array<Reservation>;
@group(1) @binding(11) var<storage,read_write> features: array<FaceFeatures>;
@group(1) @binding(12) var<storage,read_write> leaves: array<BvhItem>;
@group(1) @binding(13) var<storage,read> items: array<BvhItem>;
@group(1) @binding(14) var<storage,read_write> descriptors: array<PreparedDesc>;
@group(1) @binding(15) var<storage,read> snapshot: array<PreparedDesc>;
@group(1) @binding(16) var<storage,read_write> branches: array<BvhBranch>;
@group(1) @binding(17) var<storage,read> plan: array<BvhBranch>;
@group(1) @binding(18) var<storage,read_write> tree: array<BvhNode>;
@group(1) @binding(19) var<storage,read> nodes: array<BvhNode>;
@group(1) @binding(20) var<storage,read_write> ids: array<u32>;
@group(1) @binding(21) var<storage,read_write> sorted: array<BvhItem>;
@group(1) @binding(22) var<storage,read_write> words: array<u32>;

fn init(ctx: WorkgroupContext) {
    begin_snapshot(0u,&descriptors,ctx);
    if ctx.index != 0u { return; }
    build_mesh(&mesh,&tris,2u,4u);
    xyz[0] = vec4f();
    xyz[1] = vec4f(1,0,0,0);
    xyz[2] = vec4f(1,1,0,0);
    xyz[3] = vec4f(0,1,0,0);
    stamp[0] = position_slot(1u);
    mark_written(&mesh,0u,4u,&stamp);
}

fn capture(ctx: WorkgroupContext) {
    capture_surface(&mesh,0u,&points,&source,2u,&captured,&reports,ctx);
}
fn gather(ctx: WorkgroupContext) {
    gather_surface(&mesh,0u,&surface,&triangles,&ranges,&features,&leaves,&descriptors,ctx);
}
fn sort(ctx: WorkgroupContext) { sort_surface(0u,&leaves,&words,&sorted,&descriptors,ctx); }
fn build(ctx: WorkgroupContext) { plan_surface(0u,&items,&branches,&descriptors,ctx); }
fn fit(ctx: WorkgroupContext) { fit_surface(0u,&items,&plan,&tree,&descriptors,ctx); }

@buffer(mesh,58u,0xffffffffu)
@buffer(tris,array(0u,1u,2u,0u,2u,3u))
@buffer(xyz,16u,0u)
@buffer_view(points,xyz)
@buffer(stamp,6u,0u)
@buffer_view(source,stamp)
@buffer(captured,32u,0u)
@buffer_view(triangles,captured)
@buffer(reports,11u,0u)
@buffer_view(surface,reports)
@buffer(ranges,array(0u,2u,7u))
@buffer(features,16u,0u)
@buffer(leaves,16u,0u)
@buffer(sorted,16u,0u)
@buffer_view(items,sorted)
@buffer(descriptors,16u,0u)
@buffer_view(snapshot,descriptors)
@buffer(branches,4u,0u)
@buffer_view(plan,branches)
@buffer(tree,16u,0u)
@buffer_view(words,tree)
@buffer_view(nodes,tree)
@buffer(ids,3u,0xffffffffu)
@setup(init)
@setup(capture)
@setup(gather)
@setup(sort)
@setup(build)
@setup(fit)
@expects(0u)
fn test_snapshot_queries_bounds_ties_and_epoch(ctx: WorkgroupContext) -> u32 {
    if ctx.index != 0u { return 0u; }
    let d = snapshot[0];
    if prepared_status(d,1u,INDEX|FEATURES,2u,1u) != HIT
        || prepared_status(d,1u,INDEX,2u,0u) != RESOURCE
        || any(features[1].vertices != vec3u(0u,2u,3u)) { return 1u; }
    let p = vec3f(0.25,0.75,1);
    for (var i = 0u; i < 2u; i++) {
        let indexed = i != 0u;
        let q = nearest(&snapshot,&triangles,&nodes,PointJob(p,0u,1.0,1u),indexed);
        if q.status != HIT || q.face != 1u || q.distance_squared != 1.0
            || any(q.point != vec3f(p.xy,0)) || feature_mask(q) != 7u { return 2u; }
        let tie = nearest(&snapshot,&triangles,&nodes,PointJob(vec3f(0.5,0.5,0),0u,0.0,1u),indexed);
        if tie.status != HIT || tie.face != 0u || feature_mask(tie) != 5u { return 3u; }
        if nearest(&snapshot,&triangles,&nodes,PointJob(p,0u,0.99,1u),indexed).status != EMPTY
            || nearest(&snapshot,&triangles,&nodes,PointJob(p,0u,-1.0,1u),indexed).status != BAD_INPUT
            || nearest(&snapshot,&triangles,&nodes,PointJob(p,0u,1.0,2u),indexed).status != STALE { return 4u; }
        let ray = RayJob(p,0u,vec3f(0,0,-1),1u,0.0,2.0);
        let r = raycast(&snapshot,&triangles,&nodes,ray,indexed);
        if r.status != HIT || r.face != 1u || r.t != 1.0 || r.front != 1u { return 5u; }
        let box = BoxJob(vec3f(),0u,vec3f(1),1u);
        let short = overlaps(&snapshot,&triangles,&nodes,box,indexed,0u,1u,&ids);
        let full = overlaps(&snapshot,&triangles,&nodes,box,indexed,0u,2u,&ids);
        if short.status != CAPACITY || short.count != 2u || full.status != HIT || full.count != 2u
            || min(ids[0],ids[1]) != 0u || max(ids[0],ids[1]) != 1u || ids[2] != 0xffffffffu { return 6u; }
    }
    return 0u;
}
