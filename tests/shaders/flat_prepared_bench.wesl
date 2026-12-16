// Controlled comparison for tests only. One validated, dense heightfield,
// 1..4096 usable faces and one job per face. The scene box and source
// face for each synthetic query are supplied by the benchmark fixture.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import nibe_gpu::geom::box::{Box_3d_f32,box_overlaps_3d_f32};
import nibe_gpu::geom::triangle::triangle_ray_intersection;
import nibe_gpu::collectives::sort::sort_segment;
import nibe_gpu::spatial::morton::morton_code_3d;
import nibe_gpu::spatial::bvh::{
    BvhNode,bvh_view,bvh_nearest,bvh_nearest_step,bvh_nearest_accept,bvh_overlap,bvh_overlap_step,
};
import nibe_gpu::spatial::bvh_build::{
    BvhItem,BvhBranch,bvh_item,bvh_build_plan,bvh_refit,
};
import pecania::workgroup::layout::{mesh_desc,INVALID};
import pecania::workgroup::query::face_corners;
import pecania::workgroup::prepared::{projection_bounds,triangle_bounds};
import pecania::workgroup::source::{SourceTriangle, HIT, source_triangle};
import pecania::workgroup::projection::project_triangle;

@group(0) @binding(0) var<storage,read> mesh: array<u32>;
@group(0) @binding(1) var<storage,read> original: array<vec4f>;
@group(0) @binding(2) var<storage,read_write> vertices: array<vec4f>;
@group(0) @binding(3) var<storage,read_write> indexed: array<vec4u>;
@group(0) @binding(4) var<storage,read_write> expanded: array<SourceTriangle>;
@group(0) @binding(5) var<storage,read> queries: array<vec4f>;
@group(0) @binding(6) var<storage,read_write> keys: array<u32>;
@group(0) @binding(7) var<storage,read> config: array<u32>;
@group(0) @binding(8) var<storage,read_write> order: array<u32>;
@group(0) @binding(9) var<storage,read_write> leaves: array<BvhItem>;
@group(0) @binding(10) var<storage,read> items: array<BvhItem>;
@group(0) @binding(11) var<storage,read_write> branches: array<BvhBranch>;
@group(0) @binding(12) var<storage,read> plan: array<BvhBranch>;
@group(0) @binding(13) var<storage,read_write> nodes: array<BvhNode>;
@group(0) @binding(14) var<storage,read_write> output: array<vec4u>;
@group(0) @binding(15) var<storage,read> inverse: array<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn capture_rows(ctx: WorkgroupContext) {
    let d = mesh_desc(&mesh,0u);
    for (var i = ctx.index; i < d.face_count; i += WORKGROUP_SIZE) {
        let f = face_corners(&mesh,d,i);
        expanded[i] = source_triangle(original[f.x].xyz,original[f.y].xyz,original[f.z].xyz);
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn capture_ids(ctx: WorkgroupContext) {
    let d = mesh_desc(&mesh,0u);
    for (var i = ctx.index; i < d.vertex_count; i += WORKGROUP_SIZE) {
        vertices[i] = original[i];
    }
    for (var i = ctx.index; i < d.face_count; i += WORKGROUP_SIZE) {
        let f = face_corners(&mesh,d,i);
        let t = source_triangle(original[f.x].xyz,original[f.y].xyz,original[f.z].xyz);
        indexed[i] = vec4u(f,t.kind);
    }
}

// Upper 20 of the 30 Morton bits leave space for a 12-bit stable ID.
fn key(code: u32, id: u32) -> u32 { return ((code >> 10u) << 12u) | id; }
fn scene() -> Box_3d_f32 {
    let side = f32(config[0]);
    return Box_3d_f32(vec3f(0.0,0.0,-side*0.5),vec3f(side,side,side*0.5));
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn sort_faces(ctx: WorkgroupContext) {
    let box = scene();
    let n = arrayLength(&expanded);
    for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
        keys[i] = key(bvh_item(projection_bounds(expanded[i]),i,box).key,i);
    }
    sort_segment(&keys,0u,&order,0u,n,ctx);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn sort_queries(ctx: WorkgroupContext) {
    let box = scene();
    let n = arrayLength(&queries);
    for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
        keys[i] = key(morton_code_3d(queries[i].xyz,box.low,box.high),i);
    }
    sort_segment(&keys,0u,&order,0u,n,ctx);
}

// Here each point was generated from a known face. Use the inverse
// map to scatter the job IDs into leaf order without another sort.
@compute @workgroup_size(WORKGROUP_SIZE)
fn leaf_queries(ctx: WorkgroupContext) {
    for (var i = ctx.index; i < arrayLength(&items); i += WORKGROUP_SIZE) {
        order[i] = inverse[items[i].id];
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn make_items(ctx: WorkgroupContext) {
    for (var i = ctx.index; i < arrayLength(&order); i += WORKGROUP_SIZE) {
        let id = order[i] & 4095u;
        let b = projection_bounds(expanded[id]);
        let code = select(0u,order[i] >> 12u,config[0] != 0u);
        leaves[i] = BvhItem(b.low,id,b.high,code);
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn make_plan(ctx: WorkgroupContext) {
    let tree = bvh_view(0u,arrayLength(&items));
    for (var i = ctx.index; i + 1u < tree.count; i += WORKGROUP_SIZE) {
        bvh_build_plan(tree,i,0u,&items,&branches);
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn fit(ctx: WorkgroupContext) {
    let tree = bvh_view(0u,arrayLength(&items));
    for (var i = ctx.index; i + 1u < tree.count; i += WORKGROUP_SIZE) {
        bvh_refit(tree,i,config[0],0u,&items,&plan,&nodes);
    }
}

fn triangle(i: u32) -> SourceTriangle {
    if (config[0] & 1u) == 0u { return expanded[i]; }
    let f = indexed[i];
    return source_triangle(vertices[f.x].xyz,vertices[f.y].xyz,vertices[f.z].xyz);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn closest(@builtin(global_invocation_id) pos: vec3u) {
    if pos.x >= arrayLength(&queries) { return; }
    let id = order[pos.x] & 4095u;
    let p = queries[id].xyz;
    let tree = bvh_view(0u,arrayLength(&expanded));
    var q = bvh_nearest(tree,p,bitcast<f32>(0x7f7fffffu));
    var visits = 0u;
    var tests = 0u;
    var best = vec2u(INVALID);
    // Movement trial. The job carries the previous winning face ID in w.
    // Reproject it here and use only the radius, keeping inclusive ties.
    if config[0] == 2u {
        let h = project_triangle(triangle(u32(queries[id].w)),p);
        if h.status != HIT { output[id] = vec4u(INVALID); return; }
        q.distance_squared = h.distance_squared;
        tests++;
    }
    while !q.cursor.done {
        if visits >= 3u*tree.count { best = vec2u(INVALID); break; }
        visits++;
        if !bvh_nearest_step(&q,nodes[q.cursor.index]) { continue; }
        tests++;
        let h = project_triangle(triangle(q.id),p);
        if h.status != HIT { best = vec2u(INVALID); break; }
        if bvh_nearest_accept(&q,h.distance_squared) {
            best = vec2u(q.id,bitcast<u32>(h.distance_squared));
        }
    }
    output[id] = vec4u(best,visits,tests);
}

// Each vertical column intersects exactly two triangle boxes and one
// triangle interior on the fixture. Record both IDs, the ray face and t.
@compute @workgroup_size(WORKGROUP_SIZE)
fn column(@builtin(global_invocation_id) pos: vec3u) {
    if pos.x >= arrayLength(&queries) { return; }
    let id = order[pos.x] & 4095u;
    let p = queries[id].xy;
    let origin = vec3f(p,4.0);
    let region = Box_3d_f32(vec3f(p,-4.0),origin);
    let tree = bvh_view(0u,arrayLength(&expanded));
    var q = bvh_overlap(tree,region);
    var visits = 0u;
    var candidates = 0u;
    var hits = 0u;
    var answer = vec4u(INVALID,0u,INVALID,0u);
    while !q.cursor.done {
        if visits >= 3u*tree.count { hits = 0u; break; }
        visits++;
        if !bvh_overlap_step(&q,nodes[q.cursor.index]) { continue; }
        let t = triangle(q.id);
        if !box_overlaps_3d_f32(triangle_bounds(t),region) { continue; }
        candidates++;
        answer.x = min(answer.x,q.id);
        answer.y = max(answer.y,q.id);
        let s = 1.0/t.unit;
        let h = triangle_ray_intersection(t.a*s,t.b*s,t.c*s,origin*s,vec3f(0.0,0.0,-s),0.0,8.0);
        if h.hit {
            hits++;
            answer.z = q.id;
            answer.w = bitcast<u32>(h.t);
        }
    }
    output[id] = select(vec4u(INVALID),answer,hits == 1u && candidates == 2u);
}
