// Link with mesh_read_only. Dispatch one workgroup per attempted mesh
// along x. Bind disjoint claim ranges and one 20-word report per group.
// Every attempted mesh with a slot gets a fresh result even on refusal.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import package::shaders::flat::validate::{ValidationReport, ValidationState, validate_mesh};

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> claims: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> reports: array<ValidationReport>;
var<workgroup> state: ValidationState;

@compute @workgroup_size(WORKGROUP_SIZE)
fn validate(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if m >= arrayLength(&reports) {
        return;
    }
    let result = validate_mesh(&mesh, m, &claims, &state, ctx);
    if ctx.index == 0u {
        reports[m] = result;
    }
}
