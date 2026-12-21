// Observe eligibility independently of any timing or contact result.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import pecania::workgroup::prepared::PreparedDesc;
import pecania::workgroup::corefine::RefinementReport;
import pecania::workgroup::split_face::FaceSplit;
import pecania::workgroup::internal::reuse_contacts::{record,proven};

@group(0) @binding(0) var<storage,read> descs: array<PreparedDesc>;
@group(0) @binding(1) var<storage,read> reports: array<RefinementReport>;
@group(0) @binding(2) var<storage,read> faces: array<FaceSplit>;
@group(0) @binding(3) var<storage,read_write> output: array<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn check_proof(ctx:WorkgroupContext,@builtin(workgroup_id) group:vec3u){
    var r=reports[0];
    // Alternate live and stale jobs in a single dispatch. Each group
    // must start with an empty proof mask.
    if group.x%2u == 1u { r.job.epoch_a=0u; r.job.epoch_b=0u; }
    if ctx.index < 24u { record(r,&descs,&faces,ctx.index); }
    workgroupBarrier();
    if ctx.index < 24u { output[group.x*24u+ctx.index]=u32(proven(ctx.index)); }
}
