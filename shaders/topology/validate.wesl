//! Check mesh connectivity for broken links, invalid vertex fans and duplicate
//! elements.
//! Validate one mesh with all lanes of its workgroup. Accepts arbitrary
//! topology. The host must first establish disjoint ranges across meshes,
//! including the claim words. No edit scratch or attributes are accessed.
//! The mesh may be linked read-only. See [the validation kernel](../../shaders/kernels/topology/validate.wesl).
import package::mesh::layout::{
    INVALID, ClaimWords, MeshDesc, MeshWords, mesh_desc_checked_rows,
    edge_vertices, edge_faces, face_edges, packed_start, packed_end, vertex_edge,
};
import package::mesh::query::{face_neighbours, vertex_valence, vertex_fan_begin, vertex_fan_next, VERTEX_FAN_WALKING};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::collectives::broadcast::broadcast_u32;

/// The status of the entire check. Only VALIDATION_OK allows an edit.
public const VALIDATION_REFUSED: u32 = 0u;
public const VALIDATION_SCRATCH: u32 = 1u;
public const VALIDATION_INVALID: u32 = 2u;
public const VALIDATION_OK: u32 = 3u;

/// Row fault indices in diagnostic order, matching Rust's FaultKind.
public const FAULT_EDGE_VERTEX: u32 = 0u;
public const FAULT_FACE_EDGE: u32 = 1u;
public const FAULT_EDGE_FACE: u32 = 2u;
public const FAULT_FACE_CYCLE: u32 = 3u;
public const FAULT_FACE_BACKLINK: u32 = 4u;
public const FAULT_EDGE_BACKLINK: u32 = 5u;
public const FAULT_VERTEX_EDGE: u32 = 6u;
public const FAULT_VERTEX_FAN: u32 = 7u;
public const FAULT_DUPLICATE_EDGE: u32 = 8u;
public const FAULT_PILLOW: u32 = 9u;
public const FAULT_KINDS: u32 = 10u;

public struct ValidationRules {
    pillow_allowed: bool,
}

/// Kinds below checked have been examined. For each kind, count is
/// the number of bad rows and first is the lowest such ID, or INVALID.
/// Unexamined kinds always have count zero and first INVALID.
public struct ValidationReport {
    status: u32,
    checked: u32,
    count: array<u32, FAULT_KINDS>,
    first: array<u32, FAULT_KINDS>,
}

/// One instance in workgroup memory, reusable across collective calls.
public struct ValidationState {
    failed: atomic<u32>,
    count: array<atomic<u32>, FAULT_KINDS>,
    first: array<atomic<u32>, FAULT_KINDS>,
}

alias State = ptr<workgroup, ValidationState>;

fn fault(state: State, kind: u32, row: u32) {
    atomicStore(&(*state).failed, 1u);
    atomicAdd(&(*state).count[kind], 1u);
    atomicMin(&(*state).first[kind], row);
}

// Called uniformly after the final stage reached. Finish reading the
// counters before another invocation can reset them.
fn report(state: State, status: u32, checked: u32) -> ValidationReport {
    var out: ValidationReport;
    out.status = status;
    out.checked = checked;
    for (var i = 0u; i < FAULT_KINDS; i++) {
        out.count[i] = atomicLoad(&(*state).count[i]);
        out.first[i] = atomicLoad(&(*state).first[i]);
    }
    storageBarrier();
    workgroupBarrier();
    return out;
}

fn stage_failed(state: State) -> bool {
    let failed = workgroupUniformLoad(&(*state).failed);
    // Finish the uniform read before any lane begins the next stage.
    workgroupBarrier();
    return failed != 0u;
}

// Look at each row in isolation before using any of its indices.
fn check_indices(mesh: MeshWords, d: MeshDesc, state: State, lane: u32) {
    for (var e = lane; e < d.edge_count; e += WORKGROUP_SIZE) {
        let ends = edge_vertices(mesh, d, e);
        if any(ends >= vec2u(d.vertex_count)) {
            fault(state, FAULT_EDGE_VERTEX, e);
        }
        let pair = edge_faces(mesh, d, e);
        if (pair.x != INVALID && pair.x >= d.face_count)
            || (pair.y != INVALID && pair.y >= d.face_count) {
            fault(state, FAULT_EDGE_FACE, e);
        }
    }
    for (var f = lane; f < d.face_count; f += WORKGROUP_SIZE) {
        if any(face_edges(mesh, d, f) >= vec3u(2u * d.edge_count)) {
            fault(state, FAULT_FACE_EDGE, f);
        }
    }
}

fn check_incidence(mesh: MeshWords, d: MeshDesc, state: State, lane: u32) {
    for (var f = lane; f < d.face_count; f += WORKGROUP_SIZE) {
        let words = face_edges(mesh, d, f);
        let starts = vec3u(packed_start(mesh, d, words.x), packed_start(mesh, d, words.y),
                           packed_start(mesh, d, words.z));
        let ends = vec3u(packed_end(mesh, d, words.x), packed_end(mesh, d, words.y),
                         packed_end(mesh, d, words.z));
        if any(ends != starts.yzx) || any(starts == ends) {
            fault(state, FAULT_FACE_CYCLE, f);
        }
        // Packed FE words are also indices into EF, including orientation.
        if (*mesh)[d.ef + words.x] != f || (*mesh)[d.ef + words.y] != f
            || (*mesh)[d.ef + words.z] != f {
            fault(state, FAULT_FACE_BACKLINK, f);
        }
    }
    for (var e = lane; e < d.edge_count; e += WORKGROUP_SIZE) {
        let pair = edge_faces(mesh, d, e);
        if all(pair == vec2u(INVALID))
            || (pair.x != INVALID && all(face_edges(mesh, d, pair.x) != vec3u(2u * e)))
            || (pair.y != INVALID && all(face_edges(mesh, d, pair.y) != vec3u(2u * e + 1u))) {
            fault(state, FAULT_EDGE_BACKLINK, e);
        }
    }
}

// After the incidence checks an edge has distinct endpoints, so no
// degree exceeds edge_count. The high bit is free for the boundary flag.
const BOUNDARY: u32 = 0x80000000u;
const DEGREE: u32 = 0x7fffffffu;

fn count_edges(mesh: MeshWords, d: MeshDesc, claims: ClaimWords, lane: u32) {
    for (var v = lane; v < d.vertex_count; v += WORKGROUP_SIZE) {
        atomicStore(&(*claims)[d.claim_base + v], 0u);
    }
    storageBarrier();
    for (var e = lane; e < d.edge_count; e += WORKGROUP_SIZE) {
        let ends = edge_vertices(mesh, d, e) + vec2u(d.claim_base);
        atomicAdd(&(*claims)[ends.x], 1u);
        atomicAdd(&(*claims)[ends.y], 1u);
        if any(edge_faces(mesh, d, e) == vec2u(INVALID)) {
            atomicOr(&(*claims)[ends.x], BOUNDARY);
            atomicOr(&(*claims)[ends.y], BOUNDARY);
        }
    }
    storageBarrier();
}

fn valid_seed(mesh: MeshWords, d: MeshDesc, v: u32, info: u32) -> bool {
    let seed = vertex_edge(mesh, d, v);
    if info == 0u {
        return seed == INVALID;
    }
    if (seed >> 1u) >= d.edge_count || packed_start(mesh, d, seed) != v {
        return false;
    }
    return (info & BOUNDARY) == 0u
        || ((*mesh)[d.ef + seed] != INVALID && (*mesh)[d.ef + (seed ^ 1u)] == INVALID);
}

// Search the smaller fan for a lower-numbered edge to the same vertex.
// Both fans have already been proved complete.
fn duplicate(mesh: MeshWords, d: MeshDesc, claims: ClaimWords, e: u32) -> bool {
    let ends = edge_vertices(mesh, d, e);
    let a = atomicLoad(&(*claims)[d.claim_base + ends.x]) & DEGREE;
    let b = atomicLoad(&(*claims)[d.claim_base + ends.y]) & DEGREE;
    let center = select(ends.x, ends.y, b < a);
    let other = select(ends.y, ends.x, b < a);
    var fan = vertex_fan_begin(mesh, d, center, min(a, b));
    loop {
        fan = vertex_fan_next(mesh, d, fan);
        if fan.state != VERTEX_FAN_WALKING {
            break;
        }
        if fan.edge < e && fan.far == other {
            return true;
        }
    }
    return false;
}

/// Every lane calls with the same m, mesh, claims and state. Reserve one
/// claim word per live vertex at claim_base. The result is the same in
/// every lane. Failed checks stop dependent stages for the whole group.
/// No walk has a policy limit. The actual degree is a sufficient bound.
public fn validate_mesh(mesh: MeshWords, m: u32, claims: ClaimWords, state: State,
                        ctx: WorkgroupContext) -> ValidationReport {
    return validate_mesh_with_rules(mesh,m,claims,state,ValidationRules(true),ctx);
}

/// Supply uniform rules. Mandatory checks always run first. Set
/// pillow_allowed to false to require distinct unordered triangles.
public fn validate_mesh_with_rules(mesh: MeshWords, m: u32, claims: ClaimWords, state: State,
                        rules: ValidationRules, ctx: WorkgroupContext) -> ValidationReport {
    if ctx.index == 0u {
        atomicStore(&(*state).failed, 0u);
        for (var i = 0u; i < FAULT_KINDS; i++) {
            atomicStore(&(*state).count[i], 0u);
            atomicStore(&(*state).first[i], INVALID);
        }
    }
    workgroupBarrier();

    let checked = mesh_desc_checked_rows(mesh, m);
    let d = checked.desc;
    var status = VALIDATION_OK;
    if !checked.ok {
        status = VALIDATION_REFUSED;
    } else if d.claim_base > arrayLength(claims) || d.vertex_count > arrayLength(claims) - d.claim_base {
        status = VALIDATION_SCRATCH;
    }
    let ready = broadcast_u32(status, 0u, ctx);
    if ready != VALIDATION_OK {
        return report(state, ready, 0u);
    }

    check_indices(mesh, d, state, ctx.index);
    if stage_failed(state) {
        return report(state, VALIDATION_INVALID, 3u);
    }
    check_incidence(mesh, d, state, ctx.index);
    if stage_failed(state) {
        return report(state, VALIDATION_INVALID, 6u);
    }

    count_edges(mesh, d, claims, ctx.index);
    for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
        let info = atomicLoad(&(*claims)[d.claim_base + v]);
        if !valid_seed(mesh, d, v, info) {
            fault(state, FAULT_VERTEX_EDGE, v);
        }
    }
    if stage_failed(state) {
        return report(state, VALIDATION_INVALID, 7u);
    }
    for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
        let degree = atomicLoad(&(*claims)[d.claim_base + v]) & DEGREE;
        if vertex_valence(mesh, d, v, degree) != degree {
            fault(state, FAULT_VERTEX_FAN, v);
        }
    }
    if stage_failed(state) {
        return report(state, VALIDATION_INVALID, 8u);
    }
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        if duplicate(mesh, d, claims, e) {
            fault(state, FAULT_DUPLICATE_EDGE, e);
        }
    }
    if rules.pillow_allowed {
        let failed = workgroupUniformLoad(&(*state).failed);
        return report(state, select(VALIDATION_OK, VALIDATION_INVALID, failed != 0u), FAULT_PILLOW);
    }
    if stage_failed(state) {
        return report(state, VALIDATION_INVALID, FAULT_PILLOW);
    }
    for (var f = ctx.index; f < d.face_count; f += WORKGROUP_SIZE) {
        let across = face_neighbours(mesh, d, f);
        if across.x != INVALID && across.x > f && all(across == vec3u(across.x)) {
            fault(state, FAULT_PILLOW, f);
        }
    }
    let failed = workgroupUniformLoad(&(*state).failed);
    return report(state, select(VALIDATION_OK, VALIDATION_INVALID, failed != 0u), FAULT_KINDS);
}
