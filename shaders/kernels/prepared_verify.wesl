public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import super::super::workgroup::prepared::PreparedDesc;
import super::super::workgroup::corefine::RefinementReport;
import super::super::workgroup::split_face::FaceSplit;
import super::super::workgroup::fragment::Neighbors;
import super::super::workgroup::verify_split::verify_scheduled;
@if(bench_proof_probe)
import super::super::workgroup::verify_split::skipped_contacts;

// Independent controls for the exact schedule comparison.
@id(1002) override STRIPED: bool = true;
@id(1003) override EARLY_BOXES: bool = true;

@group(0) @binding(0) var<storage,read> descs: array<PreparedDesc>;
@group(0) @binding(1) var<storage,read> prior: array<RefinementReport>;
@group(0) @binding(2) var<storage,read> faces: array<FaceSplit>;
@group(0) @binding(3) var<storage,read_write> neighbors: array<Neighbors>;
@if(!indexed_verify && !reuse_contacts)
@group(0) @binding(4) var<storage,read_write> reports: array<RefinementReport>;
@if(reuse_contacts)
@group(0) @binding(7) var<storage,read_write> reports: array<RefinementReport>;
@if(indexed_verify)
@group(0) @binding(6) var<storage,read_write> reports: array<RefinementReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_verify(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let r = verify_scheduled(m,&descs,&prior,&faces,&neighbors,STRIPED,EARLY_BOXES,ctx);
    @if(bench_proof_probe)
    { workgroupBarrier(); }
    if ctx.index == 0u && m < arrayLength(&reports) {
        reports[m] = r;
        @if(bench_proof_probe)
        { reports[m].reserved = skipped_contacts(); }
    }
}
