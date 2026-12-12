// An application pass downstream of the prepared split. These are
// application bindings. No patch maps, candidate plans or selectors.
import package::junction_result::{
    SplitRequest, SplitReport, NO_REPORT, APPLIED, split_outcome, split_can_retry,
};

@group(0) @binding(2) var<storage, read> pending: array<SplitRequest>;
@group(0) @binding(4) var<storage, read> results: array<SplitReport>;
@group(0) @binding(1) var<storage, read_write> observations: array<vec4u>;

@compute @workgroup_size(1)
fn observe_splits(@builtin(workgroup_id) group: vec3u) {
    let i = group.x;
    let q = pending[i];
    let r = results[i];
    let state = split_outcome(r, q);
    if state == NO_REPORT {
        observations[i] = vec4u();
        return;
    }
    observations[i] = vec4u(state, r.revision,
        select(0xffffffffu, r.midpoint, state == APPLIED), u32(split_can_retry(r, q)));
}
