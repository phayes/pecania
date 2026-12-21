//! Whole-mesh results that need only topology, computed by every lane of one
//! workgroup together: each lane counts its own share of the elements, then
//! one Nibe reduction combines the lanes' counts. The functions only read the
//! mesh, so a kernel linked with the `mesh_read_only` condition may use them.
//! For a checked descriptor and scratch outcome use summary::summarize_mesh.
//!
//! Every lane must call each function, in workgroup-uniform control flow, with
//! the same descriptor and the entry point's `WorkgroupContext`. The kernel
//! must run with workgroup memory zero-filled (wgpu's default), and the
//! shared scratch must have room for the reduction. Discard the results when
//! `workgroup::scratch::scratch_max_missing(ctx)` is nonzero.
//!
//! Geometry is not computed here, since the positions are the caller's: see
//! the crate's query kernel for area, bounds and edge lengths in the same
//! pattern.
import package::mesh::layout::{INVALID, MeshWords, MeshDesc, edge_faces, vertex_edge};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::collectives::reduce::reduce_sum_count_u32;

/// Element counts of one mesh.
///
/// - `vertices`: vertices with at least one edge, read from VE: those whose
///   entry is not `INVALID`.
/// - `isolated`: vertices below the vertex count with no edge.
/// - `edges`, `faces`: the edge and face counts.
/// - `boundary_edges`: edges with fewer than two faces.
///
/// The Euler characteristic of the surface is `vertices - edges + faces`;
/// isolated vertices are left out, as they belong to no face or edge. A
/// connected, closed, orientable surface of genus `g` has `2 - 2g`, and a disk
/// has 1; a mesh of several separate pieces has the sum of theirs.
public struct TopologyCounts {
    vertices: u32,
    isolated: u32,
    edges: u32,
    faces: u32,
    boundary_edges: u32,
}

/// Returns the element counts of mesh `d`, the same in every lane. Costs one
/// Nibe reduction, `reduce_sum_count_u32`, which needs `2 * WORKGROUP_SIZE`
/// free scratch words. On a mesh that is not valid, `vertices` counts VE
/// entries that are not `INVALID`, and `boundary_edges` edges with an
/// `INVALID` EF word.
public fn mesh_topology_counts(mesh: MeshWords, d: MeshDesc, ctx: WorkgroupContext) -> TopologyCounts {
    // This lane's boundary edges and vertices with an edge.
    var boundary = 0u;
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        let faces = edge_faces(mesh, d, e);
        boundary += select(0u, 1u, faces.x == INVALID || faces.y == INVALID);
    }
    var used = 0u;
    for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
        used += select(0u, 1u, vertex_edge(mesh, d, v) != INVALID);
    }

    // Both sums in one pass over the workgroup.
    let sums = reduce_sum_count_u32(boundary, used, ctx);
    return TopologyCounts(sums.count, d.vertex_count - sums.count, d.edge_count, d.face_count, sums.sum);
}
