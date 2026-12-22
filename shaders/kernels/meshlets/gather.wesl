//! Collect chosen meshlets into new lists. Each piece copies the vertex list of one
//! meshlet, or its triangles as vertex numbers of the mesh, three per triangle. Each
//! workgroup handles 64 pieces.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::mesh::layout::INVALID;
import package::meshlets::layout::unpack_triangle;

struct Step {
    pieces: u32,
    padding: u32,
    more_padding: vec2u,
}

struct Piece {
    first_vertex: u32,
    vertex_count: u32,
    first_triangle: u32,
    triangle_count: u32,
    // Where the vertex list and the triangles go, or `INVALID` to skip them.
    to_vertex: u32,
    to_triangle: u32,
}

@group(0) @binding(0) var<uniform> step: Step;
@group(0) @binding(1) var<storage,read> pieces: array<Piece>;
@group(0) @binding(2) var<storage,read> vertices: array<u32>;
@group(0) @binding(3) var<storage,read> triangles: array<u32>;
@group(0) @binding(4) var<storage,read_write> list: array<u32>;
@group(0) @binding(5) var<storage,read_write> indices: array<u32>;

const TILE = 64u;

@compute @workgroup_size(WORKGROUP_SIZE)
fn meshlets_gather(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let first = group.x * TILE;
    for (var p = first + ctx.index; p < min(first + TILE, step.pieces); p += WORKGROUP_SIZE) {
        let piece = pieces[p];
        if piece.to_vertex != INVALID {
            for (var i = 0u; i < piece.vertex_count; i++) {
                list[piece.to_vertex + i] = vertices[piece.first_vertex + i];
            }
        }
        if piece.to_triangle != INVALID {
            for (var f = 0u; f < piece.triangle_count; f++) {
                let v = unpack_triangle(triangles[piece.first_triangle + f]);
                let at = 3u * (piece.to_triangle + f);
                for (var k = 0u; k < 3u; k++) { indices[at + k] = vertices[piece.first_vertex + v[k]]; }
            }
        }
    }
}
