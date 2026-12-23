//! The usual choice for vertex, edge and face counts and the mesh revision.
//! Use one workgroup per live, validated mesh. The caller owns the bindings
//! and decides where to store the result, if anywhere.
import workgroup::context::WorkgroupContext;
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import package::mesh::layout::{MeshWords, mesh_desc_checked_rows};
import package::mesh::reduce::{TopologyCounts, mesh_topology_counts};

/// Zero means no measurement (unwritten or skipped by the caller).
/// Only `SUMMARY_READY` carries a revision and counts.
public const SUMMARY_READY = 1u;
public const SUMMARY_REFUSED = 2u;
public const SUMMARY_INSUFFICIENT_SCRATCH = 3u;

/// In Rust, `workgroup::SummaryReport::from_words` decodes the eight words.
/// `counts.vertices` counts vertices with edges. Rust adds `counts.isolated`
/// when computing the total live vertex count.
public struct SummaryReport {
    status: u32,
    missing: u32,
    revision: u32,
    counts: TopologyCounts,
}

/// Returns the topology counts and revision of a validated mesh.
/// Every lane calls with the same mesh and index in uniform control
/// flow. Pass the unchanged entry-point context. Check batch disjointness
/// and topology separately. No storage barrier here. Order other lanes'
/// earlier writes and subsequent overwrites with `storageBarrier()`.
///
/// Needs zero-initialized workgroup memory and `2 * WORKGROUP_SIZE` free
/// ordinary scratch words. No storage scratch. Descriptor refusal takes
/// precedence. Otherwise missing reports the largest recorded ordinary
/// scratch shortfall in this workgroup, including earlier collectives.
/// All lanes receive the same values. Only the caller writes storage.
/// WGSL can still treat fields as nonuniform because they depend on
/// storage reads. Broadcast status before branching around a collective.
public fn summarize_mesh(mesh: MeshWords, m: u32, ctx: WorkgroupContext) -> SummaryReport {
    let checked = mesh_desc_checked_rows(mesh, m);
    if broadcast_u32(select(0u, 1u, checked.ok), 0u, ctx) == 0u {
        return SummaryReport(SUMMARY_REFUSED, 0u, 0u, TopologyCounts());
    }

    let counts = mesh_topology_counts(mesh, checked.desc, ctx);
    let missing = scratch_max_missing(ctx);
    if missing != 0u {
        return SummaryReport(SUMMARY_INSUFFICIENT_SCRATCH, missing, 0u, TopologyCounts());
    }
    return SummaryReport(SUMMARY_READY, 0u, checked.desc.revision, counts);
}
