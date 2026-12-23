//! Construct a Boolean boundary from two prepared meshes in one workgroup.
//! One workgroup, one pair. Use the fused_boolean WESL feature to
//! bind intermediate arrays read-write throughout the caller's shader.
//! All lanes call each function together on identical arguments.
import workgroup::context::WorkgroupContext;
import package::spatial::prepared::{Prepared,Nodes,FaceFeatures};
import package::geom::source::Surface;
import package::spatial::solid::Solids;
import package::boolean::pair_job::PairJob;
import package::boolean::pair::{PairReport, Candidates};
import package::boolean::candidates::{PairLimits,pair_candidates};
import package::boolean::cuts::{Cuts,construct_candidates};
import package::boolean::split_face::Splits;
import package::boolean::corefine::{RefinementReport,split_intersections};
import package::boolean::fragment::Links;
import package::boolean::verify::verify_faces;
import package::boolean::classification::{ClassificationReport,classify_faces,Sides,CLASSIFIED};
import package::boolean::selection::{Selection,select_classified};
import package::boolean::construction::{Origins,BooleanReport};
@if(one_shot)
import package::boolean::construction::{INDEXED,REVERSE_DIFFERENCE,UNION};
@if(one_shot)
import package::boolean::internal::direct_eligibility::route;
import package::boolean::index_faces::index_selection;
@if(one_shot)
import package::boolean::corefine::{start as preflight,SPLIT};
@if(one_shot)
import package::boolean::internal::direct_boundary::construct as construct_boundary;

public struct Pair {
    cuts: PairReport,
    refinement: RefinementReport,
    classification: ClassificationReport,
}

public struct Result {
    pair: Pair,
    mesh: BooleanReport,
}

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

/// Phase transitions transfer reports by value. Every producer
/// completes its storage writes before the next phase reads them.
/// Never use row contents as authorization after a refusal.
@if(fused_boolean)
public fn prepare_pair(index: u32, jobs: Jobs, surfaces: Prepared, triangles: Surface,
        features: Features, nodes: Nodes, checks: Solids, limits: PairLimits,
        ids: Candidates, cuts: Cuts, faces: Splits, links: Links,
        labels: Words, temp: Scratch, sides: Sides, ctx: WorkgroupContext) -> Pair {
    let count = arrayLength(jobs);
    let found = pair_candidates(index,jobs,surfaces,triangles,nodes,checks,limits,ids,ctx);
    if ctx.index == 0u { result.pair.cuts = found; }
    storageBarrier();
    let candidates = workgroupUniformLoad(&result.pair.cuts);
    let pair = construct_candidates(index,surfaces,triangles,candidates,ids,limits.capacity,features,cuts,ctx);
    if ctx.index == 0u { result.pair.cuts = pair; }
    storageBarrier();
    let resolved = workgroupUniformLoad(&result.pair.cuts);
    return complete_pair(index,count,surfaces,triangles,features,resolved,ids,cuts,
        faces,links,labels,temp,sides,ctx);
}

@if(fused_boolean)
fn complete_pair(index:u32, count:u32, surfaces:Prepared, triangles:Surface, features:Features,
        resolved:PairReport, ids:Candidates, cuts:Cuts, faces:Splits, links:Links,
        labels:Words, temp:Scratch, sides:Sides, ctx:WorkgroupContext) -> Pair {
    let split = split_intersections(index,count,surfaces,triangles,features,resolved,ids,cuts,faces,ctx);
    if ctx.index == 0u { result.pair.refinement = split; }
    storageBarrier();
    let split_report = workgroupUniformLoad(&result.pair.refinement);
    let verified = verify_faces(index,count,surfaces,split_report,faces,links,ctx);
    if ctx.index == 0u { result.pair.refinement = verified; }
    storageBarrier();
    let verified_report = workgroupUniformLoad(&result.pair.refinement);
    let classified = classify_faces(index,count,surfaces,verified_report,faces,links,labels,temp,sides,ctx);
    if ctx.index == 0u { result.pair.classification = classified; }
    storageBarrier();
    return workgroupUniformLoad(&result.pair);
}

/// Restrict this entry point to one materialized output per input pair.
/// The staged XOR convention may need two output slots. Keep the counts
/// and reports authoritative, even on a failed reuse of the same slot.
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
@if(one_shot && (!fused_boolean || !ranked_ears || !linked_only || !deferred_quality || !path_split || !packed_split || !local_links))
const_assert false;
@if(one_shot)
fn try_fast(index:u32, jobs:Jobs, surfaces:Prepared, triangles:Surface,
        features:Features, nodes:Nodes, checks:Solids, limits:PairLimits,
        ids:Candidates, cuts:Cuts, faces:Splits, links:Links, labels:Words,
        temp:Scratch, sides:Words, selection:Selection, origins:Origins, scratch:Scratch,
        positions:Positions, indices:Words, counts:Counts, weights:bool, ctx:WorkgroupContext)->BooleanReport {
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
    // A loop without a parent edge can be a retained island. Only this
    // route may attempt it. Oversized rows need spare pages. The
    // vertex pass still validates every crossing vote and event.
    let blocked=route();
    let dense=blocked==4u;
    if resolved.points==0u && resolved.areas==0u && (blocked==0u || dense)
            && op>=UNION && op<=REVERSE_DIFFERENCE {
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
            let done=workgroupUniformLoad(&result.mesh);
            if done.status==INDEXED {return done;}
        }
    }
    // Rebuild both sides from the original exact cuts. Only the
    // complete split may authorize a reusable classification.
    let full=complete_pair(index,count,surfaces,triangles,features,resolved,ids,cuts,
        faces,links,labels,temp,sides,ctx);
    return select_pair(index,count,surfaces,full.classification,faces,sides,selection,origins,
        scratch,positions,indices,counts,ctx);
}

/// With weights=false only the indexed mesh is public. Retry from the
/// original cuts on any unsupported or ambiguous boundary.
@if(one_shot)
public fn mesh_boolean_boundary(index:u32,jobs:Jobs,surfaces:Prepared,triangles:Surface,
        features:Features,nodes:Nodes,checks:Solids,limits:PairLimits,
        ids:Candidates,cuts:Cuts,faces:Splits,links:Links,labels:Words,
        temp:Scratch,sides:Words,selection:Selection,origins:Origins,scratch:Scratch,
        positions:Positions,indices:Words,counts:Counts,weights:bool,ctx:WorkgroupContext)->BooleanReport {
    return try_fast(index,jobs,surfaces,triangles,features,nodes,checks,limits,ids,cuts,
        faces,links,labels,temp,sides,selection,origins,scratch,positions,indices,counts,weights,ctx);
}

/// The only reusable output of this call is the indexed mesh and its
/// donors. No partial refinement or classification leaves the workgroup.
@if(one_shot)
public fn mesh_boolean_one(index: u32, jobs: Jobs, surfaces: Prepared, triangles: Surface,
        features: Features, nodes: Nodes, checks: Solids, limits: PairLimits,
        ids: Candidates, cuts: Cuts, faces: Splits, links: Links, labels: Words,
        temp: Scratch, sides: Sides, selection: Selection, origins: Origins, scratch: Scratch,
        positions: Positions, indices: Words, counts: Counts, ctx: WorkgroupContext) -> BooleanReport {
    return try_fast(index,jobs,surfaces,triangles,features,nodes,checks,limits,ids,cuts,
        faces,links,labels,temp,sides,selection,origins,scratch,positions,indices,counts,true,ctx);
}

@if(fused_boolean)
public fn mesh_boolean(index: u32, jobs: Jobs, surfaces: Prepared, triangles: Surface,
        features: Features, nodes: Nodes, checks: Solids, limits: PairLimits,
        ids: Candidates, cuts: Cuts, faces: Splits, links: Links, labels: Words,
        temp: Scratch, sides: Sides, selection: Selection, origins: Origins, scratch: Scratch,
        positions: Positions, indices: Words, counts: Counts, ctx: WorkgroupContext) -> Result {
    let pair = prepare_pair(index,jobs,surfaces,triangles,features,nodes,checks,limits,
        ids,cuts,faces,links,labels,temp,sides,ctx);
    let mesh = select_pair(index,arrayLength(jobs),surfaces,pair.classification,faces,sides,
        selection,origins,scratch,positions,indices,counts,ctx);
    return Result(pair,mesh);
}
