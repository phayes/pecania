// Single-pair diagnostics only. No output report binding.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import pecania::workgroup::prepared::PreparedDesc;
import pecania::workgroup::corefine::RefinementReport;
import pecania::workgroup::split_face::FaceSplit;
import pecania::workgroup::fragment::Neighbors;
import pecania::workgroup::verify_split::{verify, probe_begin, probe_read};

@group(0) @binding(0) var<storage,read> descs: array<PreparedDesc>;
@group(0) @binding(1) var<storage,read> prior: array<RefinementReport>;
@group(0) @binding(2) var<storage,read> faces: array<FaceSplit>;
@group(0) @binding(3) var<storage,read_write> scratch: array<Neighbors>;
@group(0) @binding(5) var<storage,read> stage: u32;
@group(0) @binding(6) var<storage,read_write> counts: array<vec4u>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn fragment_probe(ctx: WorkgroupContext) {
    probe_begin(stage);
    let r = verify(0u,&descs,&prior,&faces,&scratch,ctx);
    counts[ctx.index+1u] = probe_read();
    if ctx.index == 0u { counts[0] = vec4u(r.status,r.checks,r.first,r.reason); }
}
