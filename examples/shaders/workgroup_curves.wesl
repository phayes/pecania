// Consume direct intersections without choosing a Boolean operation.
// One group per job. Reserve one Links per candidate slot, including
// unused capacity. A vec4u contains the two endpoint keys (xy and zw).
import pecania::workgroup::prepared::PreparedDesc;
import pecania::workgroup::pair::{PairReport,INTERSECTIONS,pair_current};
import pecania::workgroup::intersection::TriangleCut;
import pecania::workgroup::cuts::linked;
import pecania::workgroup::layout::{INVALID,attribute_rows_fit};

struct Links {
    edges: array<vec4u,6>,
}

@group(0) @binding(0) var<storage,read> surfaces: array<PreparedDesc>;
@group(0) @binding(1) var<storage,read> reports: array<PairReport>;
@group(0) @binding(2) var<storage,read> cuts: array<TriangleCut>;
@group(0) @binding(3) var<storage,read_write> output: array<Links>;

@compute @workgroup_size(64)
fn curves(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    if group.x >= arrayLength(&reports) { return; }
    let report = reports[group.x];
    if !attribute_rows_fit(report.base,report.capacity,arrayLength(&output)) { return; }
    let ok = report.status == INTERSECTIONS && pair_current(report.job,&surfaces)
        && report.count <= report.capacity && attribute_rows_fit(report.base,report.count,arrayLength(&cuts));
    for (var k = lane; k < report.capacity; k += 64u) {
        var row: Links;
        for (var j = 0u; j < 6u; j++) { row.edges[j] = vec4u(INVALID); }
        if ok && k < report.count {
            let c = cuts[report.base+k];
            var n = 0u;
            for (var i = 0u; i < c.count; i++) {
                let a = c.vertices[i];
                for (var j = i+1u; j < c.count; j++) {
                    let b = c.vertices[j];
                    if linked(a,b,c.kind) {
                        row.edges[n] = vec4u(a.key,b.key);
                        n++;
                    }
                }
            }
        }
        output[report.base+k] = row;
    }
}
