// Experiment on trusted, validated topology and disjoint capacity-sized
// allocations. Keep one index per mesh. Reallocate and clear the index
// on relocation, and never reuse revisions within the same allocation.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import nibe_gpu::collectives::reduce::{reduce_argmax_u32, reduce_sum_vec3f};
import nibe_gpu::collectives::scan::inclusive_scan_sum_total;
import nibe_gpu::geom::triangle::triangle_area_vector;
import nibe_gpu::math::vector::normalize_or_zero_vec3f;
import pecania::workgroup::layout::{MeshDesc, mesh_desc_checked_rows, INVALID};
import pecania::workgroup::query::{face_corners, vertex_is_boundary};
import pecania::workgroup::positions::{VertexReport, POSITIONS_READY, VERTEX_NO_SCRATCH};
import pecania::workgroup::positions::{begin_vertices, vertex_result};
import pecania::workgroup::smooth::normal_vertex;

struct Index {
    ready: u32,
    revision: u32,
    vertices: u32,
    faces: u32,
    center: u32,
    count: u32,
}

struct Job {
    mesh_id: u32,
    first: u32,
    end: u32,
}

struct Params {
    slot: u32,
    limit: u32,
    lanes: u32,
}

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read> positions: array<vec4f>;
@group(0) @binding(2) var<storage, read> source: array<VertexReport>;
@group(0) @binding(3) var<storage, read_write> normals: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> failures: array<u32>;
@group(0) @binding(5) var<storage, read_write> indices: array<Index>;
@group(0) @binding(6) var<storage, read_write> incident: array<u32>;
@group(0) @binding(7) var<storage, read_write> degree: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read> jobs: array<Job>;
@group(0) @binding(9) var<storage, read> config: array<Params>;

fn current(d: MeshDesc, index: Index) -> bool {
    return index.ready == 1u && index.revision == d.revision
        && index.vertices == d.vertex_count && index.faces == d.face_count
        && index.count <= d.face_count
        && (index.center < d.vertex_count || (d.vertex_count == 0u && index.center == INVALID));
}

// One group per mesh. Count incident triangles including at boundary
// vertices. Prefer the lowest id on ties. A single ordered scan places
// the contiguous face ranges in increasing id order.
@compute @workgroup_size(WORKGROUP_SIZE)
fn refresh(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let checked = mesh_desc_checked_rows(&mesh, m);
    let d = checked.desc;
    if broadcast_u32(u32(checked.ok && current(d, indices[m])), 0u, ctx) != 0u { return; }
    storageBarrier();
    if ctx.index == 0u { indices[m] = Index(); }
    if broadcast_u32(u32(checked.ok), 0u, ctx) == 0u { return; }
    for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
        atomicStore(&degree[d.vertex_base + v], 0u);
    }
    storageBarrier();
    for (var f = ctx.index; f < d.face_count; f += WORKGROUP_SIZE) {
        let ids = face_corners(&mesh, d, f);
        if ids.x != INVALID {
            for (var j = 0u; j < 3u; j += 1u) {
                atomicAdd(&degree[d.vertex_base + ids[j]], 1u);
            }
        }
    }
    storageBarrier();
    var best = 0u;
    var vertex = INVALID;
    for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
        let n = atomicLoad(&degree[d.vertex_base + v]);
        if n > best || vertex == INVALID { best = n; vertex = v; }
    }
    let hub = reduce_argmax_u32(best, vertex, ctx);
    let width = (d.face_count + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
    let first = width * ctx.index;
    let end = min(first + width, d.face_count);
    var n = 0u;
    for (var f = first; f < end; f += 1u) {
        n += u32(any(face_corners(&mesh, d, f) == vec3u(hub.index)));
    }
    let scan = inclusive_scan_sum_total(n, ctx);
    let missing = scratch_max_missing(ctx);
    if broadcast_u32(u32(missing != 0u || scan.total != hub.value), 0u, ctx) != 0u { return; }
    var offset = scan.through - n;
    for (var f = first; f < end; f += 1u) {
        if any(face_corners(&mesh, d, f) == vec3u(hub.index)) {
            incident[d.face_base + offset] = f;
            offset += 1u;
        }
    }
    storageBarrier();
    if ctx.index == 0u {
        indices[m] = Index(1u, d.revision, d.vertex_count, d.face_count, hub.index, scan.total);
    }
}

// Both query dispatches call this predicate with identical immutable
// inputs. A missing or stale index restores the full linked walk.
fn selected(d: MeshDesc, index: Index) -> u32 {
    return select(INVALID, index.center, current(d, index));
}

fn record(slot: u32, r: VertexReport) {
    failures[slot] = select(r.failed, INVALID, r.status == VERTEX_NO_SCRATCH);
}

// Exclude the chosen vertex. Each mesh has one extra failure slot at
// the end of its contiguous job range for the special dispatch.
@compute @workgroup_size(WORKGROUP_SIZE)
fn ordinary(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let j = jobs[group.x];
    let m = j.mesh_id;
    let step = begin_vertices(&mesh, m, &positions, &source, arrayLength(&normals), arrayLength(&indices));
    let d = step.desc;
    let center = selected(d, indices[m]);
    var failed = 0u;
    if step.status == POSITIONS_READY {
        for (var v = j.first + ctx.index; v < min(j.end, d.vertex_count); v += WORKGROUP_SIZE) {
            if v == center { continue; }
            let row = normal_vertex(&mesh, d, &positions, v, config[m].limit);
            if row.ok {
                normals[d.vertex_base + v] = row.value;
            } else {
                failed += 1u;
            }
        }
    }
    let result = vertex_result(step, failed, ctx);
    if ctx.index == 0u { record(group.x + m, result); }
}

// Same pipeline for linked (0), indexed (1..WORKGROUP_SIZE) and
// omitted (INVALID). The omitted case deliberately fails the mesh.
// One diagnostic word per mesh after all failure counts records which
// path ran. The shared publication kernel never sums those words.
@compute @workgroup_size(WORKGROUP_SIZE)
fn special(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let step = begin_vertices(&mesh, m, &positions, &source, arrayLength(&normals), arrayLength(&indices));
    let d = step.desc;
    let index = indices[m];
    let center = selected(d, index);
    let params = config[m];
    let lanes = params.lanes;
    let process = step.status == POSITIONS_READY && center != INVALID;
    var failed = 0u;
    var area = vec3f();
    var linked = vec4f();
    if process {
        if lanes == 0u {
            if ctx.index == 0u {
                let row = normal_vertex(&mesh, d, &positions, center, params.limit);
                failed = u32(!row.ok);
                linked = row.value;
            }
        } else if lanes > WORKGROUP_SIZE
            || index.count + u32(vertex_is_boundary(&mesh, d, center)) > params.limit {
            failed = u32(ctx.index == 0u);
        } else if ctx.index < lanes {
            for (var i = ctx.index; i < index.count; i += lanes) {
                let f = incident[d.face_base + i];
                let ids = face_corners(&mesh, d, f);
                if ids.x == INVALID || !any(ids == vec3u(center)) {
                    failed = 1u;
                    continue;
                }
                let rows = d.vertex_base + ids;
                area += triangle_area_vector(positions[rows.x].xyz, positions[rows.y].xyz, positions[rows.z].xyz);
            }
        }
    }
    let sum = reduce_sum_vec3f(area, ctx);
    let result = vertex_result(step, failed, ctx);
    if ctx.index == 0u {
        if process && result.status == POSITIONS_READY {
            let normal = vec4f(normalize_or_zero_vec3f(sum), 0.0);
            normals[d.vertex_base + center] = select(normal, linked, lanes == 0u);
        }
        // Count a single bad row even if several lanes rejected faces.
        var row = result;
        row.failed = min(1u, row.failed);
        record(params.slot, row);
        failures[arrayLength(&failures) - 1u - m] = select(0u, 1u + min(WORKGROUP_SIZE + 1u, lanes), process);
    }
}
