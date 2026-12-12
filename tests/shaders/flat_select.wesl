import mopmesh::workgroup::layout::{INVALID, edge_vertices, mesh_desc_checked_rows};
import mopmesh::workgroup::collapse::{collapse_offer, collapse_claim, collapse_won};
@if(mesh_read_only)
@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@if(!mesh_read_only)
@group(0) @binding(0) var<storage, read_write> mesh: array<u32>;
// The first half holds the claims. The second half holds one flag per edge.
@group(0) @binding(1) var<storage, read_write> output: array<atomic<u32>>;

fn slot(id: u32, edge: u32, a: u32, b: u32) -> u32 {
    // The first mesh isolates two opposite edges of a four-cycle.
    if id == 0u {
        let x = min(a, b);
        return select(INVALID, edge, (x == 4u || x == 6u) && max(a, b) == x + 1u);
    }
    // Two short open strips. Shared target, then adjacent targets.
    if id == 1u || id == 2u {
        let x = min(a, b);
        return select(INVALID, edge, (x == 0u || x == id) && max(a, b) == x + 1u);
    }
    if id % 3u == 0u { return edge; }
    if id % 3u == 1u && edge % 3u == 0u { return INVALID; }
    // Odd multiplication permutes 32-bit keys, with INVALID reserved.
    return edge * 2654435769u;
}

fn direction(id: u32, edge: u32, ends: vec2u) -> bool {
    if id == 1u || id == 2u {
        // 0→1 and either 2→1 or 3→2
        return ends.y == max(1u, min(ends.x, ends.y));
    }
    return (edge + id) % 2u == 1u;
}

@compute @workgroup_size(64)
fn classify(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
    let d = mesh_desc_checked_rows(&mesh, id.x).desc;
    let at = arrayLength(&output) / 2u;
    for (var v = lane; v < d.vertex_count; v += 64u) {
        atomicStore(&output[d.claim_base + v], INVALID);
    }
    storageBarrier();
    for (var e = lane; e < d.edge_count; e += 64u) {
        let ends = edge_vertices(&mesh, d, e);
        let second = direction(id.x, e, ends);
        let q = collapse_offer(&mesh, d, e, second);
        collapse_claim(&mesh, &output, d, q, slot(id.x, e, q.kept, q.removed));
    }
    storageBarrier();
    for (var e = lane; e < d.edge_count; e += 64u) {
        let ends = edge_vertices(&mesh, d, e);
        let second = direction(id.x, e, ends);
        let q = collapse_offer(&mesh, d, e, second);
        let won = collapse_won(&mesh, &output, d, q, slot(id.x, e, q.kept, q.removed));
        atomicStore(&output[at + d.edge_base + e], u32(won));
    }
}
