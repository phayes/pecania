//! Flip independent edges in one pass with your own rule and attribute
//! transfer.
//! One group owns a validated mesh and disjoint attribute, claim and edit
//! ranges. Check attribute bindings and strides separately. Order earlier
//! storage writes before entry. No Nibe arena scratch. For custom rankings
//! or multi-pass publication, use batch and select directly.
//!
//! All lanes call begin, select and end in uniform control flow with the
//! same arguments except for the unchanged entry-point context. Use the
//! returned batch unchanged throughout. The other calls are per lane.
//! Even on refusal, run all three phases. Both loops then have zero trips.
import workgroup::context::WorkgroupContext;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import package::mesh::layout::{MeshWords, ClaimWords, EditWords, MeshDesc, mesh_desc_checked, set_mesh_revision};
public import package::mesh::quad::{Quad, FlipDelta};
public import package::edit::policy::{FlipCorners, flip_corners, FlipRows, flip_rows};
public import package::edit::select::FlipState;
import package::edit::select::{FlipScratch, flip_scratch, flip_select as select_candidates};
import package::edit::batch::{
    flip_begin as begin_pass, flip_offer as offer, flip_request as request, flip_candidate_count,
    flip_selected as selected, flip_apply_one as apply_one, flip_applied, flip_end as finish_pass,
};

public const FLIP_COMMITTED = 1u;
public const FLIP_REFUSED_LAYOUT = 2u;
public const FLIP_STALE = 3u;

/// On refusal desc is empty. No descriptor-relative scratch may be read.
public struct FlipBatch {
    mesh_index: u32,
    desc: MeshDesc,
    scratch: FlipScratch,
    /// Zero means ready for offers.
    refusal: u32,
}

/// On validated topology, requested = flips + conflicts + undecided + joined.
/// Rebuild offers after edits. When flips == 0, repeating the same
/// requests will leave the same candidates undecided. Change the rule
/// or use flip_select_with to change the round limit or seed.
/// A joined request would duplicate an existing edge. A refusal has only
/// a status and leaves topology, revision and storage scratch unchanged.
public struct FlipReport {
    status: u32,
    revision: u32,
    requested: u32,
    /// Selected winners, each of which the caller must apply.
    flips: u32,
    conflicts: u32,
    undecided: u32,
    joined: u32,
}

fn begin(
    mesh: MeshWords, claims: ClaimWords, edits: EditWords, m: u32,
    check_revision: bool, expected_revision: u32,
    state: ptr<workgroup, FlipState>, ctx: WorkgroupContext,
) -> FlipBatch {
    let checked = mesh_desc_checked(mesh, m, arrayLength(claims), arrayLength(edits));
    var refusal = 0u;
    if !checked.ok {
        refusal = FLIP_REFUSED_LAYOUT;
    } else if check_revision && checked.desc.revision != expected_revision {
        refusal = FLIP_STALE;
    }
    var batch: FlipBatch;
    batch.refusal = broadcast_u32(refusal, 0u, ctx);
    if batch.refusal == 0u {
        batch.mesh_index = m;
        batch.desc = checked.desc;
        batch.scratch = flip_scratch(checked.desc);
        begin_pass(claims, edits, batch.desc, batch.scratch, 0u, state, ctx);
    }
    return batch;
}

/// Check the descriptor and both scratch ranges. The caller validates
/// topology and establishes that ranges across meshes are disjoint.
public fn flip_begin(
    mesh: MeshWords, claims: ClaimWords, edits: EditWords, m: u32,
    state: ptr<workgroup, FlipState>, ctx: WorkgroupContext,
) -> FlipBatch {
    return begin(mesh, claims, edits, m, false, 0u, state, ctx);
}

/// Also require a matching topology revision, e.g. from a ready summary.
/// Geometry changes require a separate application-managed revision.
public fn flip_begin_at(
    mesh: MeshWords, claims: ClaimWords, edits: EditWords, m: u32,
    expected_revision: u32, state: ptr<workgroup, FlipState>, ctx: WorkgroupContext,
) -> FlipBatch {
    return begin(mesh, claims, edits, m, true, expected_revision, state, ctx);
}

/// For every e < batch.desc.edge_count exactly one lane obtains an
/// offer and records its decision with flip_request, even when false.
public fn flip_offer(mesh: MeshWords, batch: FlipBatch, e: u32) -> Quad {
    return offer(mesh, batch.desc, e);
}

public fn flip_request(
    edits: EditWords, batch: FlipBatch, q: Quad, wanted: bool, state: ptr<workgroup, FlipState>,
) {
    request(edits, batch.scratch, q, wanted, state);
}

/// Full fan walks. Returns the number of candidates including non-winners.
/// With zero rounds every candidate remains undecided. Changing seed changes
/// priority but cannot guarantee progress. The mesh is still unchanged.
public fn flip_select_with(
    mesh: MeshWords, claims: ClaimWords, edits: EditWords, batch: FlipBatch,
    rounds: u32, seed: u32, state: ptr<workgroup, FlipState>, ctx: WorkgroupContext,
) -> u32 {
    if broadcast_u32(batch.refusal, 0u, ctx) != 0u { return 0u; }
    let limit = broadcast_u32(rounds, 0u, ctx);
    select_candidates(mesh, claims, edits, batch.desc, batch.scratch,
                      limit, seed, batch.desc.edge_count, state, ctx);
    return flip_candidate_count(state);
}

/// Default selection uses at most four rounds with hash seed zero.
public fn flip_select(
    mesh: MeshWords, claims: ClaimWords, edits: EditWords, batch: FlipBatch,
    state: ptr<workgroup, FlipState>, ctx: WorkgroupContext,
) -> u32 {
    return flip_select_with(mesh, claims, edits, batch, 4u, 0u, state, ctx);
}

/// Visit every candidate index exactly once. Only q.ok grants ownership.
/// Read only the selected quad's rows while other lanes are writing.
public fn flip_selected(mesh: MeshWords, edits: EditWords, batch: FlipBatch, i: u32) -> Quad {
    return selected(mesh, edits, batch.desc, batch.scratch, i);
}

/// Apply each winner exactly once. Snapshot old values before overwriting
/// them and finish all transfers on the owning lane before flip_end.
public fn flip_apply_one(mesh: MeshWords, edits: EditWords, batch: FlipBatch, q: Quad) -> FlipDelta {
    return apply_one(mesh, edits, batch.desc, batch.scratch, q);
}

/// Synchronize all writes and publish the revision once if anything
/// changed. Invalidate caches before wrap. All lanes get the same result.
/// State and storage scratch may be reused immediately after return.
public fn flip_end(
    mesh: MeshWords, edits: EditWords, batch: FlipBatch,
    state: ptr<workgroup, FlipState>, ctx: WorkgroupContext,
) -> FlipReport {
    var report: FlipReport;
    report.status = broadcast_u32(batch.refusal, 0u, ctx);
    if report.status != 0u {
        storageBarrier();
        return report;
    }
    flip_applied(state, ctx);
    finish_pass(edits, batch.scratch, state, ctx);
    report.status = FLIP_COMMITTED;
    report.revision = batch.desc.revision;
    report.requested = atomicLoad(&(*state).candidates);
    report.flips = atomicLoad(&(*state).selected);
    report.conflicts = atomicLoad(&(*state).lost);
    report.undecided = atomicLoad(&(*state).retry);
    report.joined = atomicLoad(&(*state).joined);
    if report.flips != 0u {
        report.revision++;
        if ctx.index == 0u { set_mesh_revision(mesh, batch.mesh_index, report.revision); }
    }
    workgroupBarrier();
    storageBarrier();
    return report;
}
