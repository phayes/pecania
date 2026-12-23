//! Compute the centroid, area and normal of each triangle.
//! Compile with `mesh_read_only` on. Requires validated, disjoint meshes,
//! immutable topology and positions, and whole buffers at offset zero.
//! Use by_mesh (one workgroup per mesh) or by_job (one group per Job).
//! Each report is (1, revision, live face count, 0) on successful setup
//! or (2, 0, 0, 0) on refusal. This is a range check, not validation.
//! Consume only the reported live rows in a subsequent pass. Positions
//! must satisfy the numeric preconditions of Nibe's triangle functions.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::geom::triangle::{triangle_centroid_3d, triangle_area_3d, triangle_normal};
import package::mesh::layout::{INVALID, attribute_rows_fit, mesh_desc_checked_rows};
import package::mesh::query::face_corners;

/// Trusted schedule. For each mesh include every part in 0..parts
/// exactly once with identical parts. Use 1 <= parts <= max(1,
/// ceil(face_capacity / WORKGROUP_SIZE)). Include empty meshes.
/// Malformed or incomplete schedules can race or leave stale outputs.
public struct Job {
    mesh_id: u32,
    part: u32,
    parts: u32,
}

public struct Geometry {
    centroid_area: vec4f,
    normal: vec4f,
}

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read> positions: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> geometry: array<Geometry>;
@group(0) @binding(3) var<storage, read_write> reports: array<vec4u>;
@group(0) @binding(4) var<storage, read> jobs: array<Job>;

fn process_faces(ctx: WorkgroupContext, job: Job) {
    let m = job.mesh_id;
    if m >= arrayLength(&reports) || job.part >= job.parts
        || job.parts > (0x7fffffffu / WORKGROUP_SIZE) { return; }
    let checked = mesh_desc_checked_rows(&mesh, m);
    let d = checked.desc;
    let ok = checked.ok && attribute_rows_fit(d.vertex_base, d.vertex_count, arrayLength(&positions))
        && attribute_rows_fit(d.face_base, d.face_count, arrayLength(&geometry));
    // Only consume the report in a subsequent pass. All groups read
    // identical immutable inputs, so all agree on the preflight result.
    if job.part == 0u && ctx.index == 0u {
        if ok {
            reports[m] = vec4u(1u, d.revision, d.face_count, 0u);
        } else {
            reports[m] = vec4u(2u, 0u, 0u, 0u);
        }
    }
    if !ok { return; }
    let first = job.part * WORKGROUP_SIZE + ctx.index;
    let stride = job.parts * WORKGROUP_SIZE;
    for (var f = first; f < d.face_count; f += stride) {
        let ids = face_corners(&mesh, d, f);
        var result: Geometry;
        if ids.x != INVALID {
            let v = d.vertex_base + ids;
            let a = positions[v.x].xyz;
            let b = positions[v.y].xyz;
            let c = positions[v.z].xyz;
            result = Geometry(vec4f(triangle_centroid_3d(a,b,c), triangle_area_3d(a,b,c)),
                vec4f(triangle_normal(a,b,c), 0.0));
        }
        geometry[d.face_base + f] = result;
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn by_mesh(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    process_faces(ctx, Job(group.x, 0u, 1u));
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn by_job(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if group.x < arrayLength(&jobs) {
        process_faces(ctx, jobs[group.x]);
    }
}
