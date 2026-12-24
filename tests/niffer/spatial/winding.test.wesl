// Prepare a tetrahedron in the same sequence of GPU passes a caller uses. Check the expected
// winding at each point with both a full scan and an indexed search.
import package::support::mesh::build_mesh;
import workgroup::context::WorkgroupContext;
import nibe_gpu::spatial::bvh::BvhNode;
import nibe_gpu::spatial::bvh_build::{BvhItem, BvhBranch};
import pecania::mesh::positions::{VertexReport, position_slot, mark_written};
import pecania::geom::source::{SourceTriangle, HIT, BAD_INPUT, RESOURCE};
import pecania::surface::capture::{SurfaceReport, capture_surface};
import pecania::spatial::prepare::{
    Reservation, begin_snapshot, gather_surface, sort_surface, plan_surface, fit_surface,
};
import pecania::spatial::prepared::{PreparedDesc, FaceFeatures, PointJob, STALE};
import pecania::spatial::winding::winding_at;

@group(1) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(1) @binding(1) var<storage, read_write> tris: array<u32>;
@group(1) @binding(2) var<storage, read_write> xyz: array<vec4f>;
@group(1) @binding(3) var<storage, read> points: array<vec4f>;
@group(1) @binding(4) var<storage, read_write> stamp: array<VertexReport>;
@group(1) @binding(5) var<storage, read> source: array<VertexReport>;
@group(1) @binding(6) var<storage, read_write> captured: array<SourceTriangle>;
@group(1) @binding(7) var<storage, read> triangles: array<SourceTriangle>;
@group(1) @binding(8) var<storage, read_write> reports: array<SurfaceReport>;
@group(1) @binding(9) var<storage, read> surface: array<SurfaceReport>;
@group(1) @binding(10) var<storage, read> ranges: array<Reservation>;
@group(1) @binding(11) var<storage, read_write> features: array<FaceFeatures>;
@group(1) @binding(12) var<storage, read_write> leaves: array<BvhItem>;
@group(1) @binding(13) var<storage, read> items: array<BvhItem>;
@group(1) @binding(14) var<storage, read_write> descriptors: array<PreparedDesc>;
@group(1) @binding(15) var<storage, read> snapshot: array<PreparedDesc>;
@group(1) @binding(16) var<storage, read_write> branches: array<BvhBranch>;
@group(1) @binding(17) var<storage, read> plan: array<BvhBranch>;
@group(1) @binding(18) var<storage, read_write> tree: array<BvhNode>;
@group(1) @binding(19) var<storage, read> nodes: array<BvhNode>;
@group(1) @binding(20) var<storage, read_write> sorted: array<BvhItem>;
@group(1) @binding(21) var<storage, read_write> words: array<u32>;

// The first two groups of three line up vertically with the top vertex and a sloping edge,
// respectively. The next two points sit below a base edge and a base vertex. The last three share a
// vertex's y coordinate, so the horizontal crossing test must handle an exact tie.
const COUNT = 11u;
const PLACES = array<vec3f, COUNT>(
    vec3f(1, 1, 1), vec3f(1, 1, -1), vec3f(1, 1, 5),
    vec3f(2.5, 0.5, 1), vec3f(2.5, 0.5, -1), vec3f(2.5, 0.5, 3),
    vec3f(1, 0, -1), vec3f(0, 0, -1),
    vec3f(0.5, 1, 1), vec3f(0.5, 1, -1), vec3f(-2, 4, -1),
);
const INSIDE = array<bool, COUNT>(
    true, false, false, true, false, false, false, false, true, false, false,
);

// All four faces point outward. The top vertex projects strictly inside the base.
fn init(ctx: WorkgroupContext) {
    begin_snapshot(0u, &descriptors, ctx);
    if ctx.index != 0u { return; }
    build_mesh(&mesh, &tris, 4u, 4u);
    xyz[0] = vec4f();
    xyz[1] = vec4f(4, 0, 0, 0);
    xyz[2] = vec4f(0, 4, 0, 0);
    xyz[3] = vec4f(1, 1, 4, 0);
    stamp[0] = position_slot(1u);
    mark_written(&mesh, 0u, 4u, &stamp);
}
fn capture(ctx: WorkgroupContext) {
    capture_surface(&mesh, 0u, &points, &source, 4u, &captured, &reports, ctx);
}
fn gather(ctx: WorkgroupContext) {
    gather_surface(&mesh, 0u, &surface, &triangles, &ranges, &features, &leaves, &descriptors, ctx);
}
fn sort(ctx: WorkgroupContext) { sort_surface(0u, &leaves, &words, &sorted, &descriptors, ctx); }
fn build(ctx: WorkgroupContext) { plan_surface(0u, &items, &branches, &descriptors, ctx); }
fn fit(ctx: WorkgroupContext) { fit_surface(0u, &items, &plan, &tree, &descriptors, ctx); }

@buffer(mesh, 88u, 0xffffffffu)
@buffer(tris, array(0u, 2u, 1u, 0u, 1u, 3u, 0u, 3u, 2u, 1u, 2u, 3u))
@buffer(xyz, 16u, 0u)
@buffer_view(points, xyz)
@buffer(stamp, 6u, 0u)
@buffer_view(source, stamp)
@buffer(captured, 64u, 0u)
@buffer_view(triangles, captured)
@buffer(reports, 11u, 0u)
@buffer_view(surface, reports)
@buffer(ranges, array(0u, 4u, 7u))
@buffer(features, 32u, 0u)
@buffer(leaves, 32u, 0u)
@buffer(sorted, 32u, 0u)
@buffer_view(items, sorted)
@buffer(descriptors, 16u, 0u)
@buffer_view(snapshot, descriptors)
@buffer(branches, 12u, 0u)
@buffer_view(plan, branches)
@buffer(tree, 48u, 0u)
@buffer_view(words, tree)
@buffer_view(nodes, tree)
@setup(init)
@setup(capture)
@setup(gather)
@setup(sort)
@setup(build)
@setup(fit)
@expects(0u)
fn test_winding_finds_points_inside(ctx: WorkgroupContext) -> u32 {
    if ctx.index != 0u { return 0u; }
    let places = PLACES;
    let inside = INSIDE;
    for (var i = 0u; i < 2u * COUNT; i++) {
        let k = i % COUNT;
        let indexed = i >= COUNT;
        // Set the nearest-point distance limit to zero to verify that winding ignores it.
        let job = PointJob(places[k], 0u, 0.0, 1u);
        let hit = winding_at(&snapshot, &triangles, &nodes, job, indexed);
        if hit.status != HIT || hit.epoch != 1u || hit.winding != i32(inside[k]) { return 1u + i; }
        if (hit.visits != 0u) != indexed { return 30u; }
    }

    // Distinguish a missing mesh from a mismatched epoch and a coordinate beyond ±2^30.
    let far = vec3f(2147483648.0, 0, 0);
    if winding_at(&snapshot, &triangles, &nodes, PointJob(places[0], 1u, 0.0, 1u), true).status
        != RESOURCE { return 31u; }
    if winding_at(&snapshot, &triangles, &nodes, PointJob(places[0], 0u, 0.0, 2u), true).status
        != STALE { return 32u; }
    if winding_at(&snapshot, &triangles, &nodes, PointJob(far, 0u, 0.0, 1u), true).status
        != BAD_INPUT { return 33u; }
    return 0u;
}
