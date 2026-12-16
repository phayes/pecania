// This test kernel gets the same descriptors, split and solid reports
// from one immutable PreparedSolid or PackedSolids allocation.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import nibe_gpu::collectives::reduce::reduce_sum_u32;
import pecania::workgroup::prepared::PreparedDesc;
import pecania::workgroup::solid::SolidReport;
import pecania::workgroup::pair::{certified,pair_current};
import pecania::workgroup::corefine::{RefinementReport,SPLIT};
import pecania::workgroup::split_face::FaceSplit;
import pecania::workgroup::fragment::Neighbors;
import pecania::workgroup::verify_split::{verify, enable_reuse, eligible_contacts};

@group(0) @binding(0) var<storage,read> descs: array<PreparedDesc>;
@group(0) @binding(1) var<storage,read> prior: array<RefinementReport>;
@group(0) @binding(2) var<storage,read> faces: array<FaceSplit>;
@group(0) @binding(3) var<storage,read_write> neighbors: array<Neighbors>;
@group(0) @binding(4) var<storage,read> solids: array<SolidReport>;
@group(0) @binding(5) var<storage,read_write> counts: array<u32>;
@group(0) @binding(6) var<storage,read_write> reports: array<RefinementReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_verify(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if m < arrayLength(&prior) {
        let p = prior[m];
        let j = p.job;
        if p.status == SPLIT && pair_current(j,&descs) && max(j.a,j.b) < arrayLength(&solids)
                && certified(descs[j.a],solids[j.a]) && certified(descs[j.b],solids[j.b]) {
            enable_reuse(p);
        }
    }
    let r = verify(m,&descs,&prior,&faces,&neighbors,ctx);
    let n = reduce_sum_u32(eligible_contacts(),ctx);
    if ctx.index == 0u && m < arrayLength(&reports) {
        reports[m] = r;
        counts[m] = n;
    }
}
