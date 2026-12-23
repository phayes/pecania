// Six triangles lie along the x-axis. PLACES gives each face's x-coordinate
// in input order.
import package::support::mesh::build_mesh;
import workgroup::context::WorkgroupContext;
import nibe_gpu::spatial::bvh::BvhNode;
import nibe_gpu::spatial::bvh_build::{BvhItem, BvhBranch};
import pecania::mesh::positions::{VertexReport, position_slot, mark_written};
import pecania::geom::source::{SourceTriangle, HIT, RESOURCE};
import pecania::surface::capture::{SurfaceReport, capture_surface};
import pecania::spatial::prepare::{
    Reservation, begin_snapshot, gather_surface, sort_surface, plan_surface, fit_surface,
};
import pecania::spatial::prepared::{PreparedDesc, FaceFeatures, INDEX, REFIT};
import pecania::spatial::query::{RayJob, raycast};

const FACES = 6u;
const PLACES = array(5u,0u,3u,1u,4u,2u);
// Expected face IDs from left to right.
const ORDER = array(1u,3u,5u,2u,4u,0u);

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
@group(1) @binding(13) var<storage,read_write> sorted: array<BvhItem>;
@group(1) @binding(14) var<storage,read> items: array<BvhItem>;
@group(1) @binding(15) var<storage,read_write> descriptors: array<PreparedDesc>;
@group(1) @binding(16) var<storage,read> snapshot: array<PreparedDesc>;
@group(1) @binding(17) var<storage,read_write> branches: array<BvhBranch>;
@group(1) @binding(18) var<storage,read> plan: array<BvhBranch>;
@group(1) @binding(19) var<storage,read_write> tree: array<BvhNode>;
@group(1) @binding(20) var<storage,read_write> words: array<u32>;
@group(1) @binding(21) var<storage,read> nodes: array<BvhNode>;

fn place_face(f: u32, x: f32) {
    xyz[3u*f] = vec4f(x,0,0,0);
    xyz[3u*f + 1u] = vec4f(x + 0.5,0,0,0);
    xyz[3u*f + 2u] = vec4f(x,0.5,0,0);
}
fn create() {
    for (var i = 0u; i < 3u*FACES; i++) { tris[i] = i; }
    build_mesh(&mesh,&tris,FACES,3u*FACES);
    stamp[0] = position_slot(1u);
}
fn publish() { mark_written(&mesh,0u,3u*FACES,&stamp); }

fn init_scattered(ctx: WorkgroupContext) {
    begin_snapshot(0u,&descriptors,ctx);
    if ctx.index != 0u { return; }
    create();
    let places = PLACES;
    for (var f = 0u; f < FACES; f++) { place_face(f,f32(places[f])); }
    publish();
}
fn init_stacked(ctx: WorkgroupContext) {
    begin_snapshot(0u,&descriptors,ctx);
    if ctx.index != 0u { return; }
    create();
    for (var f = 0u; f < FACES; f++) { place_face(f,0.0); }
    publish();
}
// Reverse the positions. Only a fresh sort should reverse the stored order.
fn mirror(ctx: WorkgroupContext) {
    begin_snapshot(0u,&descriptors,ctx);
    if ctx.index != 0u { return; }
    let places = PLACES;
    for (var f = 0u; f < FACES; f++) { place_face(f,5.0 - f32(places[f])); }
    publish();
}
fn capture(ctx: WorkgroupContext) {
    capture_surface(&mesh,0u,&points,&source,FACES,&captured,&reports,ctx);
}
fn gather(ctx: WorkgroupContext) {
    gather_surface(&mesh,0u,&surface,&triangles,&ranges,&features,&leaves,&descriptors,ctx);
}
fn sort(ctx: WorkgroupContext) { sort_surface(0u,&leaves,&words,&sorted,&descriptors,ctx); }
fn build(ctx: WorkgroupContext) { plan_surface(0u,&items,&branches,&descriptors,ctx); }
fn fit(ctx: WorkgroupContext) { fit_surface(0u,&items,&plan,&tree,&descriptors,ctx); }

// A ray through each triangle should recover its original face ID.
fn check_rays(epoch: u32, mirrored: bool) -> u32 {
    let order = ORDER;
    for (var i = 0u; i < FACES; i++) {
        let place = select(i,FACES - 1u - i,mirrored);
        let ray = RayJob(vec3f(f32(place) + 0.125,0.125,1),0u,vec3f(0,0,-1),epoch,0.0,2.0);
        let hit = raycast(&snapshot,&triangles,&nodes,ray,true);
        if hit.status != HIT || hit.face != order[i] || hit.t != 1.0 { return 10u + i; }
    }
    return 0u;
}

@buffer(mesh,132u,0xffffffffu)
@buffer(tris,18u,0u)
@buffer(xyz,72u,0u)
@buffer_view(points,xyz)
@buffer(stamp,6u,0u)
@buffer_view(source,stamp)
@buffer(captured,96u,0u)
@buffer_view(triangles,captured)
@buffer(reports,11u,0u)
@buffer_view(surface,reports)
@buffer(ranges,array(0u,6u,4u))
@buffer(features,8u,0u)
@buffer(leaves,48u,0u)
@buffer(sorted,48u,0u)
@buffer_view(items,sorted)
@buffer(descriptors,16u,0u)
@buffer_view(snapshot,descriptors)
@buffer(branches,20u,0u)
@buffer_view(plan,branches)
@buffer(tree,80u,0u)
@buffer_view(words,tree)
@buffer_view(nodes,tree)
@setup(init_scattered)
@setup(capture)
@setup(gather)
@setup(sort)
@setup(build)
@setup(fit)
@expects(0u)
fn test_tree_follows_position_not_file_order(ctx: WorkgroupContext) -> u32 {
    if ctx.index != 0u { return 0u; }
    let d = snapshot[0];
    if d.status != HIT || (d.ready & INDEX) == 0u { return 1u; }
    let order = ORDER;
    for (var i = 0u; i < FACES; i++) {
        if items[i].id != order[i] || items[i].low.x != f32(i) { return 2u; }
    }
    return check_rays(1u,false);
}

@buffer(mesh,132u,0xffffffffu)
@buffer(tris,18u,0u)
@buffer(xyz,72u,0u)
@buffer_view(points,xyz)
@buffer(stamp,6u,0u)
@buffer_view(source,stamp)
@buffer(captured,96u,0u)
@buffer_view(triangles,captured)
@buffer(reports,11u,0u)
@buffer_view(surface,reports)
@buffer(ranges,array(0u,6u,4u))
@buffer(features,8u,0u)
@buffer(leaves,48u,0u)
@buffer(sorted,48u,0u)
@buffer_view(items,sorted)
@buffer(descriptors,16u,0u)
@buffer_view(snapshot,descriptors)
@buffer(branches,20u,0u)
@buffer_view(plan,branches)
@buffer(tree,80u,0u)
@buffer_view(words,tree)
@buffer_view(nodes,tree)
@setup(init_stacked)
@setup(capture)
@setup(gather)
@setup(sort)
@setup(build)
@setup(fit)
@expects(0u)
fn test_triangles_in_one_place_keep_file_order(ctx: WorkgroupContext) -> u32 {
    if ctx.index != 0u { return 0u; }
    let d = snapshot[0];
    if d.status != HIT || (d.ready & INDEX) == 0u { return 1u; }
    for (var i = 0u; i < FACES; i++) {
        if items[i].id != i { return 2u; }
    }
    let ray = RayJob(vec3f(0.125,0.125,1),0u,vec3f(0,0,-1),1u,0.0,2.0);
    let hit = raycast(&snapshot,&triangles,&nodes,ray,true);
    if hit.status != HIT || hit.face != 0u || hit.tested != FACES { return 3u; }
    return 0u;
}

@buffer(mesh,132u,0xffffffffu)
@buffer(tris,18u,0u)
@buffer(xyz,72u,0u)
@buffer_view(points,xyz)
@buffer(stamp,6u,0u)
@buffer_view(source,stamp)
@buffer(captured,96u,0u)
@buffer_view(triangles,captured)
@buffer(reports,11u,0u)
@buffer_view(surface,reports)
@buffer(ranges,array(0u,6u,12u))
@buffer(features,8u,0u)
@buffer(leaves,48u,0u)
@buffer(sorted,48u,0u)
@buffer_view(items,sorted)
@buffer(descriptors,16u,0u)
@buffer_view(snapshot,descriptors)
@buffer(branches,20u,0u)
@buffer_view(plan,branches)
@buffer(tree,80u,0u)
@buffer_view(words,tree)
@buffer_view(nodes,tree)
@setup(init_scattered)
@setup(capture)
@setup(gather)
@setup(sort)
@setup(build)
@setup(fit)
@setup(mirror)
@setup(capture)
@setup(gather)
@setup(sort)
@setup(build)
@setup(fit)
@expects(0u)
fn test_refit_moves_boxes_and_keeps_order(ctx: WorkgroupContext) -> u32 {
    if ctx.index != 0u { return 0u; }
    let d = snapshot[0];
    if d.status != HIT || d.epoch != 2u || (d.ready & (INDEX | REFIT)) != (INDEX | REFIT) { return 1u; }
    let order = ORDER;
    for (var i = 0u; i < FACES; i++) {
        if items[i].id != order[i] || items[i].low.x != 5.0 - f32(i) { return 2u; }
    }
    return check_rays(2u,true);
}

@buffer(mesh,132u,0xffffffffu)
@buffer(tris,18u,0u)
@buffer(xyz,72u,0u)
@buffer_view(points,xyz)
@buffer(stamp,6u,0u)
@buffer_view(source,stamp)
@buffer(captured,96u,0u)
@buffer_view(triangles,captured)
@buffer(reports,11u,0u)
@buffer_view(surface,reports)
@buffer(ranges,array(0u,6u,4u))
@buffer(features,8u,0u)
@buffer(leaves,48u,0u)
@buffer(sorted,48u,0u)
@buffer_view(items,sorted)
@buffer(descriptors,16u,0u)
@buffer_view(snapshot,descriptors)
@buffer(branches,20u,0u)
@buffer_view(plan,branches)
@buffer(tree,80u,0u)
@setup(init_scattered)
@setup(capture)
@setup(gather)
@setup(build)
@setup(fit)
@expects(0u)
fn test_missing_sort_is_refused(ctx: WorkgroupContext) -> u32 {
    if ctx.index != 0u { return 0u; }
    let d = snapshot[0];
    return u32(d.status != RESOURCE || d.ready != 0u);
}
