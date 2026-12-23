//! Build mesh connectivity from indexed triangles.
//! Use one workgroup and an empty destination mesh. The caller owns the
//! buffers. Check disjoint layout ranges on the host.
//! No topology writes until all tests and the allocation scan succeed.
import package::mesh::layout::{
    MeshWords, ClaimWords, EditWords, MeshDesc, INVALID, mesh_desc_checked, pack_face_edge,
};
@if(!mesh_read_only)
import package::mesh::layout::{
    set_edge_vertices, set_edge_faces, set_face_edges, set_vertex_edge, set_mesh_growth,
};
import package::mesh::growth::{GrowthRows, GrowthRoom, reserve_growth};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::collectives::broadcast::broadcast_u32;

public const BUILD_OK = 1u;
public const BUILD_LAYOUT = 2u;
public const BUILD_OCCUPIED = 3u;
public const BUILD_INPUT = 4u;
public const BUILD_CAPACITY = 5u;
public const BUILD_INDEX = 6u;
public const BUILD_REPEATED = 7u;
public const BUILD_DUPLICATE = 8u;
public const BUILD_FAN = 9u;
public const BUILD_SCRATCH = 10u;

public struct BuildReport {
    status: u32,
    /// First bad face or vertex, missing scratch, or edges known (capacity).
    detail: u32,
    revision: u32,
    vertices: u32,
    edges: u32,
    faces: u32,
}

public struct BuildState {
    bad: atomic<u32>,
    repeated: atomic<u32>,
}

alias Input = ptr<storage, array<u32>, read>;
alias State = ptr<workgroup, BuildState>;

// For each outgoing corner, store a link to the next corner from its
// vertex, its reverse (if any) and the rank of the first of the pair.
struct Corners {
    first: u32,
    count: u32,
    links: u32,
    mates: u32,
    ranks: u32,
}

fn successor(c: u32) -> u32 {
    return select(c + 1u, c - 2u, c % 3u == 2u);
}

fn predecessor(c: u32) -> u32 {
    return select(c - 1u, c + 2u, c % 3u == 0u);
}

fn failure(status: u32, detail: u32) -> BuildReport {
    return BuildReport(status, detail, 0u, 0u, 0u, 0u);
}

// Every list contains only corners in the current input. The order is
// immaterial. No lane reads links until all head exchanges and stores end.
fn lists(
    input: Input, t: Corners, d: MeshDesc, claims: ClaimWords, edits: EditWords,
    nv: u32, ctx: WorkgroupContext,
) {
    for (var v = ctx.index; v < nv; v += WORKGROUP_SIZE) {
        atomicStore(&(*claims)[d.claim_base + v], INVALID);
    }
    storageBarrier();
    for (var i = ctx.index; i < t.count; i += WORKGROUP_SIZE) {
        let v = (*input)[t.first + i];
        (*edits)[t.links + i] = atomicExchange(&(*claims)[d.claim_base + v], i);
    }
    storageBarrier();
}

fn find_corner(
    input: Input, t: Corners, edits: EditWords, head: u32, dest: u32, except: u32,
) -> u32 {
    var i = head;
    for (var step = 0u; step < t.count && i != INVALID; step++) {
        if i != except && (*input)[t.first + successor(i)] == dest { return i; }
        i = (*edits)[t.links + i];
    }
    return INVALID;
}

fn pair_corners(
    input: Input, t: Corners, d: MeshDesc, claims: ClaimWords, edits: EditWords,
    state: State, ctx: WorkgroupContext,
) {
    for (var i = ctx.index; i < t.count; i += WORKGROUP_SIZE) {
        let a = (*input)[t.first + i];
        let b = (*input)[t.first + successor(i)];
        let from_a = atomicLoad(&(*claims)[d.claim_base + a]);
        if find_corner(input, t, edits, from_a, b, i) != INVALID {
            atomicMin(&(*state).bad, i / 3u);
            continue;
        }
        let from_b = atomicLoad(&(*claims)[d.claim_base + b]);
        let mate = find_corner(input, t, edits, from_b, a, INVALID);
        (*edits)[t.mates + i] = mate;
        (*edits)[t.ranks + i] = u32(i < mate);
    }
    storageBarrier();
}

fn packed_corner(edits: EditWords, t: Corners, i: u32) -> u32 {
    let mate = (*edits)[t.mates + i];
    return pack_face_edge((*edits)[t.ranks + min(i, mate)], i > mate);
}

// With unique directed edges the fan walk is a partial permutation.
// Its components are paths and cycles. One path has one unmatched
// outgoing corner and one unmatched incoming corner. A cycle has neither.
// Both must cover all corners of the vertex. A pair of opposite-winding
// faces forms a valid two-step cycle.
fn check_fan(edits: EditWords, t: Corners, head: u32) -> vec2u {
    if head == INVALID { return vec2u(1u, INVALID); }
    var count = 0u;
    var start = INVALID;
    var seed = INVALID;
    var i = head;
    while i != INVALID && count < t.count {
        count++;
        seed = min(seed, packed_corner(edits, t, i));
        if (*edits)[t.mates + i] == INVALID {
            if start != INVALID { return vec2u(); }
            start = i;
        }
        i = (*edits)[t.links + i];
    }
    let boundary = start != INVALID;
    if boundary { seed = packed_corner(edits, t, start); }
    else { start = head; }
    i = start;
    var seen = 0u;
    while seen < count {
        seen++;
        i = (*edits)[t.mates + predecessor(i)];
        if i == INVALID || i == start { break; }
    }
    return vec2u(u32(seen == count && i == select(start, INVALID, boundary)), seed);
}

/// counts.x is the number of vertices, counts.y the number of faces.
/// Triangle indices are three consecutive words per face at d.face_base.
/// Use flip-sized scratch, one ordinary workgroup word per lane for Nibe,
/// and one state for the whole workgroup. Synchronize prior input writes.
/// The empty destination must remain exclusive through publication.
@if(!mesh_read_only)
public fn build_mesh(
    mesh: MeshWords, m: u32, input: Input, counts: vec2u,
    claims: ClaimWords, edits: EditWords, state: State, ctx: WorkgroupContext,
) -> BuildReport {
    let checked = mesh_desc_checked(mesh, m, arrayLength(claims), arrayLength(edits));
    let d = checked.desc;
    let nv = counts.x;
    let nf = counts.y;
    var problem = 0u;
    if !checked.ok { problem = BUILD_LAYOUT; }
    else if d.vertex_count != 0u || d.edge_count != 0u || d.face_count != 0u { problem = BUILD_OCCUPIED; }
    else if nv > d.vertex_capacity || nf > d.face_capacity { problem = BUILD_CAPACITY; }
    else if nf != 0u && d.face_base + nf > arrayLength(input) / 3u { problem = BUILD_INPUT; }
    let initial = broadcast_u32(problem, 0u, ctx);
    if initial == BUILD_CAPACITY { return BuildReport(initial, 0u, 0u, nv, 0u, nf); }
    if initial != 0u { return failure(initial, 0u); }

    // The checked layout verifies E <= (edit_words - edit_base - 16) / 6
    // and 3*face_capacity fits. A valid surface has at most two corners
    // per edge. Three scratch words per corner then fit in six per edge.
    let n = 3u * nf;
    if broadcast_u32(u32(n > 2u * d.edge_capacity), 0u, ctx) != 0u {
        return BuildReport(BUILD_CAPACITY, 0u, 0u, nv, n / 2u + n % 2u, nf);
    }
    let t = Corners(select(0u, 3u * d.face_base, nf != 0u), n,
        d.edit_base, d.edit_base + n, d.edit_base + 2u * n);
    if ctx.index == 0u {
        atomicStore(&(*state).bad, INVALID);
        atomicStore(&(*state).repeated, INVALID);
    }
    workgroupBarrier();
    for (var f = ctx.index; f < nf; f += WORKGROUP_SIZE) {
        let at = t.first + 3u * f;
        let a = (*input)[at];
        let b = (*input)[at + 1u];
        let c = (*input)[at + 2u];
        if a >= nv || b >= nv || c >= nv { atomicMin(&(*state).bad, f); }
        if a == b || b == c || a == c { atomicMin(&(*state).repeated, f); }
    }
    let index = workgroupUniformLoad(&(*state).bad);
    if index != INVALID { return failure(BUILD_INDEX, index); }
    let repeated = workgroupUniformLoad(&(*state).repeated);
    if repeated != INVALID { return failure(BUILD_REPEATED, repeated); }

    lists(input, t, d, claims, edits, nv, ctx);
    pair_corners(input, t, d, claims, edits, state, ctx);
    let duplicate = workgroupUniformLoad(&(*state).bad);
    if duplicate != INVALID { return failure(BUILD_DUPLICATE, duplicate); }

    // Rank first occurrences in the original face/corner order. Never
    // use atomic insertion order for permanent IDs or interior seeds.
    let plan = reserve_growth(edits, t.ranks, n, d, GrowthRows(0u, 1u, 0u),
        GrowthRoom(GrowthRows(INVALID, INVALID, INVALID), INVALID), ctx);
    if broadcast_u32(u32(!plan.ok), 0u, ctx) != 0u {
        return failure(BUILD_SCRATCH, plan.missing);
    }
    if broadcast_u32(u32(plan.admitted != plan.eligible), 0u, ctx) != 0u {
        return BuildReport(BUILD_CAPACITY, 1u, 0u, nv, plan.eligible, nf);
    }
    for (var v = ctx.index; v < nv; v += WORKGROUP_SIZE) {
        let at = d.claim_base + v;
        let fan = check_fan(edits, t, atomicLoad(&(*claims)[at]));
        if fan.x == 0u { atomicMin(&(*state).bad, v); }
        atomicStore(&(*claims)[at], fan.y);
    }
    storageBarrier();
    let bad_fan = workgroupUniformLoad(&(*state).bad);
    if bad_fan != INVALID { return failure(BUILD_FAN, bad_fan); }

    for (var v = ctx.index; v < nv; v += WORKGROUP_SIZE) {
        set_vertex_edge(mesh, d, v, atomicLoad(&(*claims)[d.claim_base + v]));
    }
    for (var f = ctx.index; f < nf; f += WORKGROUP_SIZE) {
        var row: vec3u;
        for (var k = 0u; k < 3u; k++) {
            let i = 3u * f + k;
            row[k] = packed_corner(edits, t, i);
            let mate = (*edits)[t.mates + i];
            if i < mate {
                let ends = vec2((*input)[t.first + i], (*input)[t.first + successor(i)]);
                let e = row[k] >> 1u;
                set_edge_vertices(mesh, d, e, ends);
                set_edge_faces(mesh, d, e, vec2(f, select(mate / 3u, INVALID, mate == INVALID)));
            }
        }
        set_face_edges(mesh, d, f, row);
    }
    storageBarrier();
    let revision = d.revision + u32(nv != 0u);
    if ctx.index == 0u { set_mesh_growth(mesh, m, vec3(nv, plan.eligible, nf), revision); }
    storageBarrier();
    return BuildReport(BUILD_OK, 0u, revision, nv, plan.eligible, nf);
}
