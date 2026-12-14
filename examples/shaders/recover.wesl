// One requested breakline per mesh. Validate after any untrusted producer.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import pecania::workgroup::layout::{INVALID, mesh_desc_checked_rows, set_mesh_revision};
import pecania::workgroup::validate::{ValidationReport, VALIDATION_OK};
import pecania::workgroup::segment::{SegmentResult, SegmentState, SEGMENT_INVALID, recover_segment_grid};

struct Request {
    ends: vec2u,
    label: u32,
    budget: u32,
}
@group(0) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage, read> checks: array<ValidationReport>;
@group(0) @binding(2) var<storage, read> points: array<vec2i>;
@group(0) @binding(3) var<storage, read_write> labels: array<u32>;
@group(0) @binding(4) var<storage, read> requests: array<Request>;
@group(0) @binding(5) var<storage, read_write> results: array<SegmentResult>;
var<workgroup> state: SegmentState;

@compute @workgroup_size(WORKGROUP_SIZE)
fn recover(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let check = mesh_desc_checked_rows(&mesh, m);
    let ok = check.ok && m < arrayLength(&checks) && checks[m].status == VALIDATION_OK
        && m < arrayLength(&requests) && m < arrayLength(&results);
    if broadcast_u32(select(0u,1u,ok), 0u, ctx) == 0u {
        if ctx.index == 0u && m < arrayLength(&results) {
            results[m] = SegmentResult(SEGMENT_INVALID, INVALID, 0u);
        }
        return;
    }
    let request = requests[m];
    let out = recover_segment_grid(&mesh, check.desc, &points, &labels,
        request.ends, request.label, request.budget, &state, ctx);
    if ctx.index == 0u {
        if out.flips != 0u {
            set_mesh_revision(&mesh, m, check.desc.revision + 1u);
        }
        results[m] = out;
    }
}
