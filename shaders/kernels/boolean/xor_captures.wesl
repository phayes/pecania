//! Check that both halves of a symmetric difference were captured together.
//! A reusable XOR snapshot always represents both output slots. Run
//! after the last refit, including on recapture. One invocation per pair.
import workgroup::context::WORKGROUP_SIZE;
import package::spatial::prepared::{PreparedDesc,SNAPSHOT,INDEX,FEATURES};
import package::geom::source::{HIT,EMPTY,RESOURCE};
@group(0) @binding(0) var<storage,read_write> rows: array<PreparedDesc>;

fn ready(d:PreparedDesc)->bool {
    let bits=SNAPSHOT|FEATURES|INDEX;
    return d.epoch!=0u && (d.ready&bits)==bits &&
        d.capture.usable==d.capture.faces && (d.status==HIT || d.status==EMPTY);
}

fn block(i:u32,d:PreparedDesc) {
    if d.status==HIT || d.status==EMPTY {
        rows[i].ready=0u;
        rows[i].status=RESOURCE;
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_xor_captures(@builtin(global_invocation_id) id:vec3u) {
    let i=2u*id.x;
    if i>=arrayLength(&rows) { return; }
    let a=rows[i];
    if i+1u>=arrayLength(&rows) { block(i,a); return; }
    let b=rows[i+1u];
    if !ready(a) || !ready(b) {
        block(i,a);
        block(i+1u,b);
    }
}
