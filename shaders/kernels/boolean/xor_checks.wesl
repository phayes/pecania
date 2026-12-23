//! Require both halves of a symmetric difference to pass the solid checks.
//! Keep the actual failure witness, but retire a passing peer too.
//! The preceding capture gate already checked both inputs together.
import workgroup::context::WORKGROUP_SIZE;
import package::spatial::solid::{SolidReport,SOLID,NO_FACES,UNAVAILABLE};
import package::mesh::layout::INVALID;
@group(0) @binding(0) var<storage,read_write> rows: array<SolidReport>;

fn good(r:SolidReport)->bool {
    return r.epoch!=0u && (r.status==SOLID || r.status==NO_FACES);
}

fn block(i:u32,r:SolidReport) {
    if good(r) { rows[i]=SolidReport(UNAVAILABLE,r.epoch,0u,0u,0u,0u,INVALID,INVALID); }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_xor_checks(@builtin(global_invocation_id) id:vec3u) {
    let i=2u*id.x;
    if i>=arrayLength(&rows) { return; }
    let a=rows[i];
    if i+1u>=arrayLength(&rows) { block(i,a); return; }
    let b=rows[i+1u];
    if !good(a) || !good(b) {
        block(i,a);
        block(i+1u,b);
    }
}
