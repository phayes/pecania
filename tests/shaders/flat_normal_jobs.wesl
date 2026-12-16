// Test-only split of immutable vertex queries. The host supplies a
// trusted list of disjoint ranges covering every vertex capacity once,
// and one contiguous span of jobs per mesh (including empty meshes).
// Only the second dispatch can publish a normal report.
import workgroup::context::{WorkgroupContext, WORKGROUP_SIZE};
import nibe_gpu::collectives::reduce::reduce_max_u32;
import pecania::workgroup::positions::{VertexReport, POSITIONS_READY, VERTEX_NO_SCRATCH};
import pecania::workgroup::positions::{begin_field, vertex_result};
import pecania::workgroup::smooth::{normal_vertex, finish_normals};

struct Job {
    mesh_id: u32,
    first: u32,
    end: u32,
}

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read> positions: array<vec4f>;
@group(0) @binding(2) var<storage, read> source: array<VertexReport>;
@group(0) @binding(3) var<storage, read_write> normals: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> reports: array<VertexReport>;
@group(0) @binding(5) var<storage, read_write> failures: array<u32>;
@group(0) @binding(6) var<storage, read> jobs: array<Job>;
@group(0) @binding(7) var<storage, read> limit: u32;
@group(0) @binding(8) var<storage, read> spans: array<vec2u>;

const NO_SCRATCH = 0xffffffffu;

@compute @workgroup_size(WORKGROUP_SIZE)
fn measure(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let j = jobs[group.x];
    let step = begin_field(&mesh, j.mesh_id, &positions, &source, &normals, &reports);
    let d = step.desc;
    var failed = 0u;
    if step.status == POSITIONS_READY {
        let end = min(j.end, d.vertex_count);
        for (var v = j.first + ctx.index; v < end; v += WORKGROUP_SIZE) {
            let row = normal_vertex(&mesh, d, &positions, v, limit);
            if row.ok {
                normals[d.vertex_base + v] = row.value;
            } else {
                failed += 1u;
            }
        }
    }
    let result = vertex_result(step, failed, ctx);
    if ctx.index == 0u {
        failures[group.x] = select(result.failed, NO_SCRATCH, result.status == VERTEX_NO_SCRATCH);
    }
}

// Every group reads the same immutable inputs, so preflight agrees
// across jobs. Combine walk failures and scratch shortfalls separately.
@compute @workgroup_size(WORKGROUP_SIZE)
fn publish(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    var step = begin_field(&mesh, m, &positions, &source, &normals, &reports);
    let span = spans[m];
    var failed = 0u;
    var missing = 0u;
    for (var i = span.x + ctx.index; i < span.y; i += WORKGROUP_SIZE) {
        let count = failures[i];
        if count == NO_SCRATCH {
            missing = 1u;
        } else {
            failed += count;
        }
    }
    let short = reduce_max_u32(missing, ctx);
    if step.status == POSITIONS_READY && short != 0u {
        step.status = VERTEX_NO_SCRATCH;
    }
    finish_normals(step, failed, &reports, ctx);
}
