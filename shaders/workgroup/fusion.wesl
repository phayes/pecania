// One workgroup, one pair. Use the fused_boolean WESL feature to
// bind intermediate arrays read-write throughout the caller's shader.
// All lanes call each function together on identical arguments.
import workgroup::context::WorkgroupContext;
import super::prepared::{Prepared,Nodes,FaceFeatures};
import super::source::Surface;
import super::solid::Solids;
import super::pair_job::PairJob;
import super::pair::{PairReport, Candidates};
import super::candidates::{PairLimits,pair_candidates};
import super::cuts::{Cuts,construct_candidates};
import super::split_face::Splits;
import super::corefine::{RefinementReport,split_intersections};
import super::fragment::Links;
import super::verify_split::verify_faces;
@if(bench_table_borrow)
import super::graph_table::borrowed;
@if(bench_table_trace)
import super::graph_table::traffic_counts;
import super::classification::{ClassificationReport,classify_faces,Sides,CLASSIFIED};
import super::selection::{Selection,select_classified};
@if(one_shot || bench_first_only)
import super::early::mark_originals;
@if(one_shot || bench_one_seams)
import super::early::check_seams;
@if(one_shot || bench_one_fans)
import super::one_shot_topology::check_fans;
import super::construction::{Origins,BooleanReport};
@if(one_shot)
import super::construction::{INDEXED,REVERSE_DIFFERENCE,UNION};
@if(one_shot)
import super::corefine::{SELECTED_CELLS,split_for_operation};
@if((one_shot && !bench_recovery_control) || bench_route_edges)
import super::direct_eligibility::route;
import super::index_faces::index_selection;
@if(one_shot && !bench_cells)
import super::corefine::{start as preflight,SPLIT};
@if(one_shot && !bench_cells)
import super::direct_boundary::construct as construct_boundary;
@if(bench_narrow_stats)
import super::local_span::{clear,report,route};
@if((bench_cells && !one_shot) || (bench_recovery_control && !bench_cells))
const_assert false;
@if(bench_narrow_stats && (!subgroups || !local_links || bench_first_only))
const_assert false;

@if(((bench_one_seams || bench_one_frame) && !one_shot && (!bench_first_only || !linked_only)) || (bench_one_fault && !bench_one_seams))
const_assert false;

@if((bench_one_fans && !bench_one_seams) || (bench_one_marks && !bench_one_fans) ||
    ((bench_fan_fault || bench_fan_pinch) && !bench_one_marks))
const_assert false;

public struct Pair {
    cuts: PairReport,
    refinement: RefinementReport,
    classification: ClassificationReport,
}

public struct Result {
    pair: Pair,
    mesh: BooleanReport,
}

@if(bench_table_borrow)
alias LinkArg=u32;
@if(!bench_table_borrow)
alias LinkArg=Links;
alias Jobs = ptr<storage,array<PairJob>,read>;
alias Features = ptr<storage,array<FaceFeatures>,read>;
alias Words = ptr<storage,array<u32>,read_write>;
alias Scratch = ptr<storage,array<atomic<u32>>,read_write>;
alias Positions = ptr<storage,array<vec4f>,read_write>;
alias Counts = ptr<storage,array<vec2u>,read_write>;

// Replicate the staged lane-zero publication without a report buffer.
// A uniform load also lets the caller put collectives under the returned
// status check. The workgroup context and all writes belong to one pair.
var<workgroup> result: Result;

// Phase transitions transfer reports by value. Every producer
// completes its storage writes before the next phase reads them.
// Never use row contents as authorization after a refusal.
@if(fused_boolean)
public fn prepare_pair(index: u32, jobs: Jobs, surfaces: Prepared, triangles: Surface,
        features: Features, nodes: Nodes, checks: Solids, limits: PairLimits,
        ids: Candidates, cuts: Cuts, faces: Splits, links: LinkArg,
        labels: Words, temp: Scratch, sides: Sides, ctx: WorkgroupContext) -> Pair {
    let count = arrayLength(jobs);
    let found = pair_candidates(index,jobs,surfaces,triangles,nodes,checks,limits,ids,ctx);
    if ctx.index == 0u { result.pair.cuts = found; }
    storageBarrier();
    let candidates = workgroupUniformLoad(&result.pair.cuts);
    @if(bench_narrow_stats) {clear();}
    let pair = construct_candidates(index,surfaces,triangles,candidates,ids,limits.capacity,features,cuts,ctx);
    @if(bench_narrow_stats) let cut_signs=report();
    if ctx.index == 0u { result.pair.cuts = pair; }
    storageBarrier();
    let resolved = workgroupUniformLoad(&result.pair.cuts);
    let split = split_intersections(index,count,surfaces,triangles,features,resolved,ids,cuts,faces,ctx);
    if ctx.index == 0u { result.pair.refinement = split; }
    storageBarrier();
    let split_report = workgroupUniformLoad(&result.pair.refinement);
    // The storage barrier above ends every lane's table ownership.
    @if(bench_table_borrow) let verifier_links=&borrowed;
    @if(!bench_table_borrow) let verifier_links=links;
    let verified = verify_faces(index,count,surfaces,split_report,faces,verifier_links,true,true,ctx);
    @if(bench_narrow_stats) let contacts=report();
    if ctx.index == 0u { result.pair.refinement = verified; }
    storageBarrier();
    let verified_report = workgroupUniformLoad(&result.pair.refinement);
    let classified = classify_faces(index,count,surfaces,verified_report,faces,verifier_links,labels,temp,sides,ctx);
    @if(bench_table_trace) {
        // Untimed diagnostics use the expired classification scratch.
        storageBarrier();
        let words=arrayLength(temp)/max(count,1u);
        if index<count && ctx.index<words/4u {
            let values=traffic_counts();
            for(var i=0u;i<4u;i++){
                atomicStore(&(*temp)[index*words+4u*ctx.index+i],values[i]);
            }
        }
    }
    @if(bench_narrow_stats) {
        // This single-job diagnostic owns temporary classification
        // storage only after all lanes have finished using it.
        let rays=report();
        let rank=subgroupExclusiveAdd(1u);
        storageBarrier();
        let base=208u*ctx.index;
        if count==1u && index==0u && base+208u<=arrayLength(temp) {
            let group=vec4u(ctx.subgroup_size,ctx.subgroup_id,rank,ctx.index);
            for(var i=0u;i<4u;i++){
                atomicStore(&(*temp)[base+i],group[i]);
                atomicStore(&(*temp)[base+4u+i],cut_signs[i]);
                atomicStore(&(*temp)[base+8u+i],contacts[i]);
                atomicStore(&(*temp)[base+12u+i],rays[i]);
            }
            for(var i=0u;i<192u;i++){atomicStore(&(*temp)[base+16u+i],route(i));}
        }
    }
    if ctx.index == 0u { result.pair.classification = classified; }
    storageBarrier();
    return workgroupUniformLoad(&result.pair);
}

// Isolated cost experiment. Only transverse or untouched components,
// without independent embedding, linking or validation.
@if(bench_first_only && !one_shot)
fn selected_pair(index: u32, jobs: Jobs, surfaces: Prepared, triangles: Surface,
        features: Features, nodes: Nodes, checks: Solids, limits: PairLimits,
        ids: Candidates, cuts: Cuts, faces: Splits, temp: Scratch, sides: Sides,
        op: u32, ctx: WorkgroupContext) -> Pair {
    let count = arrayLength(jobs);
    let found = pair_candidates(index,jobs,surfaces,triangles,nodes,checks,limits,ids,ctx);
    if ctx.index == 0u { result.pair.cuts = found; }
    storageBarrier();
    let candidates = workgroupUniformLoad(&result.pair.cuts);
    let cut = construct_candidates(index,surfaces,triangles,candidates,ids,limits.capacity,features,cuts,ctx);
    if ctx.index == 0u { result.pair.cuts = cut; }
    storageBarrier();
    var resolved = workgroupUniformLoad(&result.pair.cuts);
    resolved.visits = 0x53454c00u | op;
    let split = split_intersections(index,count,surfaces,triangles,features,resolved,ids,cuts,faces,ctx);
    if ctx.index == 0u { result.pair.refinement = split; }
    storageBarrier();
    var partial = workgroupUniformLoad(&result.pair.refinement);
    @if(bench_one_seams) {
        let ok=check_seams(partial,faces,ids,cuts,resolved,op,ctx);
        if !ok {
            // Private rejection. No partial arrangement is reusable.
            partial.status=0x5345414du;
            partial.pieces_a=0u;
            partial.pieces_b=0u;
            if ctx.index==0u {result.pair.refinement=partial;}
        }
    }
    let selected = mark_originals(partial,faces,temp,sides,op,surfaces,triangles,nodes,resolved,ctx);
    if ctx.index == 0u { result.pair.classification = selected; }
    storageBarrier();
    return workgroupUniformLoad(&result.pair);
}

// Restrict this entry point to one materialized output per input pair.
// The staged XOR convention may need two output slots. Keep the counts
// and reports authoritative, even on a failed reuse of the same slot.
@if(fused_boolean)
public fn select_pair(index: u32, count: u32, surfaces: Prepared,
        prior: ClassificationReport, faces: Splits, sides: Sides,
        selection: Selection, origins: Origins, scratch: Scratch, positions: Positions,
        indices: Words, counts: Counts, ctx: WorkgroupContext) -> BooleanReport {
    let stride = arrayLength(faces)/max(1u,count);
    let matches = prior.status != CLASSIFIED ||
        (prior.base == index*stride && prior.capacity == stride &&
         prior.faces_a <= stride && prior.faces_b <= stride-prior.faces_a);
    let valid = matches &&
        selection.capacity <= 65536u && selection.capacity == arrayLength(origins)/max(1u,count);
    // An empty job range follows the ordinary resource failure path,
    // without silently changing the operation reported to the caller.
    let choice = select_classified(index,select(0u,count,valid),surfaces,prior,faces,
        sides,selection,origins,ctx);
    if ctx.index == 0u { result.mesh = choice; }
    storageBarrier();
    let selected = workgroupUniformLoad(&result.mesh);
    let mesh = index_selection(index,count,selected,faces,origins,scratch,positions,indices,counts,ctx);
    if ctx.index == 0u { result.mesh = mesh; }
    storageBarrier();
    return workgroupUniformLoad(&result.mesh);
}

// One Fast result. Reserve complete storage for the retry.
// Every job retains its original cuts. Both attempts use a single
// ranked splitter and a single indexer. Only verified votes from the
// first attempt or fresh links from the second may reach selection.
@if(one_shot && (!fused_boolean || !ranked_ears || !linked_only || !deferred_quality ||
    !path_split || !packed_split || !local_links ||
    bench_first_only || bench_survivors || bench_general_events || bench_linear_scan ||
    bench_row_sides || bench_table_borrow || bench_team_ears ||
    bench_ear_retry || bench_shared_trace || bench_paths_only))
const_assert false;
@if(bench_stream_recovery)
@group(0) @binding(21) var<storage,read> forced_jobs:array<u32>;
@if((bench_recovery_control || bench_force_recovery || bench_mixed_recovery || bench_route_events || bench_stream_recovery) && !one_shot)
const_assert false;
@if(one_shot)
fn try_fast(index:u32, jobs:Jobs, surfaces:Prepared, triangles:Surface,
        features:Features, nodes:Nodes, checks:Solids, limits:PairLimits,
        ids:Candidates, cuts:Cuts, faces:Splits, links:Links, labels:Words,
        temp:Scratch, sides:Words, selection:Selection, origins:Origins, scratch:Scratch,
        positions:Positions, indices:Words, counts:Counts, weights:bool, ctx:WorkgroupContext)->Result {
    let count=arrayLength(jobs);
    let found=pair_candidates(index,jobs,surfaces,triangles,nodes,checks,limits,ids,ctx);
    if ctx.index==0u {result.pair.cuts=found;}
    storageBarrier();
    let candidates=workgroupUniformLoad(&result.pair.cuts);
    let cut=construct_candidates(index,surfaces,triangles,candidates,ids,limits.capacity,features,cuts,ctx);
    if ctx.index==0u {result.pair.cuts=cut;}
    storageBarrier();
    let resolved=workgroupUniformLoad(&result.pair.cuts);
    let op=selection.operation;
    var reason=0u;
    // Only skip the first pass for known unsupported events. This
    // decision never authorizes selection and cannot skip the retry.
    @if((one_shot && !bench_recovery_control) || bench_route_edges) let blocked=route();
    @if((one_shot && !bench_recovery_control) || bench_route_edges) if blocked!=0u {reason=0x70000000u | blocked;}
    @if((one_shot && !bench_recovery_control) || bench_route_events) if resolved.points!=0u || resolved.areas!=0u {reason=0x60000000u;}
    @if(one_shot && !bench_cells)
    // A loop without a parent edge can be a retained island. Only this
    // route may attempt it. Oversized rows need spare pages. The
    // vertex pass still validates every crossing vote and event.
    let dense=reason==0x70000004u;
    @if(one_shot && !bench_cells)
    if (reason==0u || reason==0x70000002u || dense) && op>=UNION && op<=REVERSE_DIFFERENCE {
        let bounds=preflight(index,count,surfaces,resolved,min(arrayLength(triangles),arrayLength(features)),
            min(arrayLength(ids),arrayLength(cuts)),arrayLength(faces)/max(1u,count));
        if ctx.index==0u {result.pair.refinement=bounds;}
        let input=workgroupUniformLoad(&result.pair.refinement);
        let n=input.faces_a+input.faces_b;
        if input.status==SPLIT && (!dense || n<input.capacity) {
            let direct=construct_boundary(index,count,input,resolved,surfaces,triangles,
                features,nodes,ids,cuts,faces,links,labels,temp,sides,selection,origins,
                scratch,positions,indices,counts,weights,dense || n>4096u,ctx);
            if ctx.index==0u {result.mesh=direct;}
            // End every provisional read and write before full recovery.
            storageBarrier();
            let done=workgroupUniformLoad(&result.mesh.status);
            if done==INDEXED {return workgroupUniformLoad(&result);}
        }
    }
    @if(one_shot && !bench_cells) let start=1u;
    @if(bench_cells) let start=u32(reason!=0u || op<UNION || op>REVERSE_DIFFERENCE);
    for(var attempt=start;attempt<2u;attempt++){
        // Start over from immutable cuts for the complete attempt.
        let operation=select(op,0u,attempt==1u);
        let split=split_for_operation(index,count,surfaces,triangles,features,resolved,
            ids,cuts,faces,operation,ctx);
        if ctx.index==0u {result.pair.refinement=split;}
        storageBarrier();
        var report=workgroupUniformLoad(&result.pair.refinement);
        if attempt==0u {
            let ok=check_seams(report,faces,ids,cuts,resolved,op,ctx);
            if report.status!=SELECTED_CELLS {
                reason=0x10000000u | ((report.reason&255u)<<20u) | (report.first&0xfffffu);
            }
            if !ok {
                reason=0x20000000u;
                report.status=0u;
                report.pieces_a=0u;
                report.pieces_b=0u;
            }
            let marked=mark_originals(report,faces,temp,sides,op,surfaces,triangles,nodes,resolved,ctx);
            if marked.status!=CLASSIFIED && reason==0u {reason=0x30000000u;}
            if ctx.index==0u {result.pair.classification=marked;}
        } else {
            let verified=verify_faces(index,count,surfaces,report,faces,links,true,true,ctx);
            if ctx.index==0u {result.pair.refinement=verified;}
            storageBarrier();
            let full=workgroupUniformLoad(&result.pair.refinement);
            let marked=classify_faces(index,count,surfaces,full,faces,links,labels,temp,sides,ctx);
            if ctx.index==0u {result.pair.classification=marked;}
        }
        storageBarrier();
        let marked=workgroupUniformLoad(&result.pair.classification);
        let mesh=select_pair(index,count,surfaces,marked,faces,sides,selection,origins,
                scratch,positions,indices,counts,ctx);
        if attempt==0u {
            let checked=check_fans(index,mesh,faces,origins,indices,scratch,counts,ctx);
            if reason==0u && checked.status!=INDEXED {reason=0x40000000u | checked.status;}
            if ctx.index==0u {
                result.mesh=checked;
                @if(bench_force_recovery) {result.mesh.status=0u;}
                @if(bench_mixed_recovery) if index==1u {result.mesh.status=0u;}
                @if(bench_stream_recovery)
                if index<arrayLength(&forced_jobs) && forced_jobs[index]!=0u {result.mesh.status=0u;}
            }
        }
        // All reads of the first split end before any retry can write
        // those rows. A failed attempt is never visible to another job.
        storageBarrier();
        let outcome=workgroupUniformLoad(&result.mesh.status);
        if outcome==INDEXED {break;}
        if attempt==0u && reason==0u {reason=0x50000000u;}
    }
    @if(bench_recovery_control) {
        // Only the profiling harness reads the internal decline reason.
        var output=workgroupUniformLoad(&result);
        output.pair.classification.status=2u;
        output.pair.classification.rounds=reason;
        return output;
    }
    @if(!bench_recovery_control) {return workgroupUniformLoad(&result);}
}

// With weights=false only the indexed mesh is public. Retry from the
// original cuts on any unsupported or ambiguous boundary.
@if(one_shot && !bench_cells)
public fn mesh_boolean_boundary(index:u32,jobs:Jobs,surfaces:Prepared,triangles:Surface,
        features:Features,nodes:Nodes,checks:Solids,limits:PairLimits,
        ids:Candidates,cuts:Cuts,faces:Splits,links:LinkArg,labels:Words,
        temp:Scratch,sides:Words,selection:Selection,origins:Origins,scratch:Scratch,
        positions:Positions,indices:Words,counts:Counts,weights:bool,ctx:WorkgroupContext)->BooleanReport {
    return try_fast(index,jobs,surfaces,triangles,features,nodes,checks,limits,ids,cuts,
        faces,links,labels,temp,sides,selection,origins,scratch,positions,indices,counts,weights,ctx).mesh;
}

// The only reusable output of this call is the indexed mesh and its
// donors. No partial refinement or classification leaves the workgroup.
@if(one_shot)
public fn mesh_boolean_one(index: u32, jobs: Jobs, surfaces: Prepared, triangles: Surface,
        features: Features, nodes: Nodes, checks: Solids, limits: PairLimits,
        ids: Candidates, cuts: Cuts, faces: Splits, links: LinkArg, labels: Words,
        temp: Scratch, sides: Sides, selection: Selection, origins: Origins, scratch: Scratch,
        positions: Positions, indices: Words, counts: Counts, ctx: WorkgroupContext) -> BooleanReport {
    return try_fast(index,jobs,surfaces,triangles,features,nodes,checks,limits,ids,cuts,
        faces,links,labels,temp,sides,selection,origins,scratch,positions,indices,counts,true,ctx).mesh;
}

@if(fused_boolean)
public fn mesh_boolean(index: u32, jobs: Jobs, surfaces: Prepared, triangles: Surface,
        features: Features, nodes: Nodes, checks: Solids, limits: PairLimits,
        ids: Candidates, cuts: Cuts, faces: Splits, links: LinkArg, labels: Words,
        temp: Scratch, sides: Sides, selection: Selection, origins: Origins, scratch: Scratch,
        positions: Positions, indices: Words, counts: Counts, ctx: WorkgroupContext) -> Result {
    @if(bench_recovery_control)
    return try_fast(index,jobs,surfaces,triangles,features,nodes,checks,limits,ids,cuts,
        faces,links,labels,temp,sides,selection,origins,scratch,positions,indices,counts,true,ctx);
    @if(!bench_recovery_control && !bench_first_only)
    let pair = prepare_pair(index,jobs,surfaces,triangles,features,nodes,checks,limits,
        ids,cuts,faces,links,labels,temp,sides,ctx);
    @if(bench_first_only)
    let pair = selected_pair(index,jobs,surfaces,triangles,features,nodes,checks,limits,
        ids,cuts,faces,temp,sides,selection.operation,ctx);
    @if(!bench_recovery_control)
    let mesh = select_pair(index,arrayLength(jobs),surfaces,pair.classification,faces,sides,
        selection,origins,scratch,positions,indices,counts,ctx);
    @if(bench_first_only) {
        // Deliberately do not expose a reusable classification.
        var consumed = pair;
        consumed.classification.status = 2u;
        @if(bench_row_sides) { consumed.classification.rounds=0u; }
        @if(bench_one_fans) {
            let checked=check_fans(index,mesh,faces,origins,indices,scratch,counts,ctx);
            if ctx.index==0u {result.mesh=checked;}
            return Result(consumed,workgroupUniformLoad(&result.mesh));
        }
        @if(!bench_one_fans) {return Result(consumed,mesh);}
    }
    @if(!bench_recovery_control && !bench_first_only) { return Result(pair,mesh); }
}
