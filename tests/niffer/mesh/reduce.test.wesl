// Build test meshes with `support::mesh::build_mesh` during setup.
// At each workgroup size, check that all lanes together produce the
// correct topology counts for the entire mesh.
import workgroup::context::WorkgroupContext;
import workgroup::scratch::scratch_max_missing;
import pecania::mesh::layout::mesh_desc;
import pecania::mesh::reduce::mesh_topology_counts;
import package::support::mesh::{build_mesh, grid_triangles};

@group(1) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(1) @binding(1) var<storage, read_write> tris: array<u32>;

// A 5 x 5 vertex grid: 25 vertices, 56 edges, 32 faces, 16 boundary edges.
fn grid5(lane: u32) {
    if lane == 0u {
        build_mesh(&mesh, &tris, grid_triangles(&tris, 5u), 25u);
    }
}

// Two triangles sharing an edge, (0, 1, 2) and (1, 0, 3), and a fifth vertex
// no face uses: 4 vertices with an edge, 1 isolated, 5 edges, 2 faces, 4
// boundary edges.
fn two_and_isolated(lane: u32) {
    if lane == 0u {
        let t = array(0u, 1u, 2u, 1u, 0u, 3u);
        for (var i = 0u; i < 6u; i++) { tris[i] = t[i]; }
        build_mesh(&mesh, &tris, 2u, 5u);
    }
}

// A tetrahedron, closed: 4 vertices, 6 edges, 4 faces, no boundary.
fn tetrahedron(lane: u32) {
    if lane == 0u {
        let t = array(0u, 2u, 1u, 0u, 1u, 3u, 1u, 2u, 3u, 0u, 3u, 2u);
        for (var i = 0u; i < 12u; i++) { tris[i] = t[i]; }
        build_mesh(&mesh, &tris, 4u, 4u);
    }
}

// The counts, then the Euler characteristic as `vertices - edges + faces`
// (bit pattern of an `i32`), then the scratch missing, which must be zero.
fn counts(ctx: WorkgroupContext) -> array<u32, 7> {
    let c = mesh_topology_counts(&mesh, mesh_desc(&mesh, 0u), ctx);
    let euler = i32(c.vertices) - i32(c.edges) + i32(c.faces);
    return array(c.vertices, c.isolated, c.edges, c.faces, c.boundary_edges, bitcast<u32>(euler), scratch_max_missing(ctx));
}

@buffer(mesh, 1024u, 0xffffffffu)
@buffer(tris, 128u, 0u)
@setup(grid5)
@expects(array<u32, 7>(25u, 0u, 56u, 32u, 16u, 1u, 0u))
fn test_counts_of_a_grid(ctx: WorkgroupContext) -> array<u32, 7> {
    return counts(ctx);
}

@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 64u, 0u)
@setup(two_and_isolated)
@expects(array<u32, 7>(4u, 1u, 5u, 2u, 4u, 1u, 0u))
fn test_isolated_vertices_are_counted_apart(ctx: WorkgroupContext) -> array<u32, 7> {
    return counts(ctx);
}

@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 64u, 0u)
@setup(tetrahedron)
@expects(array<u32, 7>(4u, 0u, 6u, 4u, 0u, 2u, 0u))
fn test_counts_of_a_closed_surface(ctx: WorkgroupContext) -> array<u32, 7> {
    return counts(ctx);
}
