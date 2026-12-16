// Which length violations are outside the protected network?
// Read after remeshing. Link with mesh_read_only. One invocation per mesh.
import pecania::workgroup::layout::{INVALID, mesh_desc_checked_rows};
import pecania::workgroup::positions::VertexReport;
import pecania::workgroup::remeshing::{RemeshingReport, remeshing_matches};

@group(0) @binding(0) var<storage,read> mesh: array<u32>;
@group(0) @binding(1) var<storage,read> positions: array<VertexReport>;
@group(0) @binding(2) var<storage,read> reports: array<RemeshingReport>;
@group(0) @binding(3) var<storage,read_write> violations: array<u32>;

@compute @workgroup_size(1)
fn count_unprotected(@builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let checked = mesh_desc_checked_rows(&mesh,m);
    let r = reports[m];
    var count = INVALID;
    if checked.ok && remeshing_matches(checked.desc,positions[m],r) {
        let q = r.geometry;
        count = q.short_edges + q.long_edges - q.protected_violations;
    }
    violations[m] = count;
}
