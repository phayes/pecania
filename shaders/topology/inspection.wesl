//! Validate a mesh and count its elements, boundary loops and connected
//! components.
//! Inspect one mesh with disjoint topology, claims and vertex ranges.
//! Connectivity may be untrusted. All lanes call with the same inputs,
//! rules and unchanged context. Supply one workgroup ValidationState,
//! distinct storage arrays and two free ordinary scratch words per lane.
import workgroup::context::WorkgroupContext;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import package::mesh::layout::{MeshWords, ClaimWords, MeshDesc, INVALID};
import package::topology::validate::{
    ValidationReport, ValidationState, ValidationRules, validate_mesh_with_rules, VALIDATION_OK,
};
import package::mesh::reduce::TopologyCounts;
import package::mesh::summary::{summarize_mesh, SUMMARY_READY};
import package::topology::boundary::{Links, boundary_loops, BOUNDARY_READY};
import package::topology::components::{Labels, Temporary, connected_components, COMPONENTS_READY};

public const INSPECTION_READY = 1u;
public const INSPECTION_REJECTED = 2u;
public const INSPECTION_SUMMARY_FAILED = 3u;
public const INSPECTION_BOUNDARIES_FAILED = 4u;
public const INSPECTION_COMPONENTS_FAILED = 5u;

/// A rejection includes the validator's full diagnostic. For the
/// remaining failures missing is the scratch shortfall or zero for a
/// refused binding. Only READY publishes counts. Both counts.vertices
/// and components exclude isolated vertices.
public struct InspectionReport {
    validation: ValidationReport,
    status: u32,
    missing: u32,
    revision: u32,
    counts: TopologyCounts,
    components: u32,
    boundary_loops: u32,
}

fn stop(validation: ValidationReport, status: u32, missing: u32) -> InspectionReport {
    return InspectionReport(validation, status, missing, 0u, TopologyCounts(), 0u, 0u);
}

/// Only compare the same mesh and allocation. Publish a revision after edits.
public fn inspection_current(d: MeshDesc, r: InspectionReport) -> bool {
    return r.status == INSPECTION_READY && r.revision == d.revision
        && r.counts.vertices + r.counts.isolated == d.vertex_count
        && r.counts.edges == d.edge_count && r.counts.faces == d.face_count;
}

/// Sum of genera across all oriented surface components. Every component
/// has at least three vertices. The packed layout bounds V + 4E + 3F,
/// so both positive terms and their difference fit in u32.
public fn total_genus(r: InspectionReport) -> u32 {
    if r.status != INSPECTION_READY { return INVALID; }
    let positive = 2u * r.components + r.counts.edges;
    let negative = r.counts.vertices + r.counts.faces + r.boundary_loops;
    return (positive - negative) / 2u;
}

/// The four vertex arrays are workspace. Closed surfaces skip boundary
/// traversal, so no links are promised even on success. To retain labels
/// or links, use the individual queries on validated topology.
/// Broadcast status before branching around any further collective.
/// WGSL treats fields derived from storage as potentially nonuniform.
public fn inspect_topology(mesh: MeshWords, m: u32, claims: ClaimWords,
                           state: ptr<workgroup, ValidationState>, rules: ValidationRules,
                           links: Links, temp_links: Links, labels: Labels, temp_labels: Temporary,
                           ctx: WorkgroupContext) -> InspectionReport {
    let check = validate_mesh_with_rules(mesh, m, claims, state, rules, ctx);
    if broadcast_u32(check.status, 0u, ctx) != VALIDATION_OK {
        return stop(check, INSPECTION_REJECTED, 0u);
    }
    let summary = summarize_mesh(mesh, m, ctx);
    if broadcast_u32(summary.status, 0u, ctx) != SUMMARY_READY {
        return stop(check, INSPECTION_SUMMARY_FAILED, summary.missing);
    }
    var loops = 0u;
    if broadcast_u32(summary.counts.boundary_edges, 0u, ctx) != 0u {
        let boundaries = boundary_loops(mesh, m, links, temp_links, ctx);
        if broadcast_u32(boundaries.status, 0u, ctx) != BOUNDARY_READY {
            return stop(check, INSPECTION_BOUNDARIES_FAILED, boundaries.missing);
        }
        loops = boundaries.loops;
    }
    let parts = connected_components(mesh, m, labels, temp_labels, ctx);
    if parts.status != COMPONENTS_READY {
        return stop(check, INSPECTION_COMPONENTS_FAILED, parts.missing);
    }
    return InspectionReport(check, INSPECTION_READY, 0u, summary.revision,
                            summary.counts, parts.components - summary.counts.isolated, loops);
}
