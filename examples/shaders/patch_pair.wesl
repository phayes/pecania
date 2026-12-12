// Bounded device-tier experiment. One global mesh consists of exactly
// two overlapping, locally valid flat patches. No external readers or
// additional replicas. Require a checked, dense layout and matching
// full-capacity identity storage, as produced by the host fixture.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import nibe_gpu::collectives::reduce::{reduce_sum_u32, reduce_or_u32};
import workgroup::scratch::scratch_max_missing;
import mopmesh::flat::layout::{INVALID, MeshDesc, mesh_desc_checked_rows, edge_vertices, face_edges};
import mopmesh::flat::query::{face_corners, edge_is_boundary};
import mopmesh::flat::validate::{ValidationReport, VALIDATION_OK, FAULT_KINDS};

@group(0) @binding(0) var<storage, read_write> patches: array<u32>;
// Global ID, owner (0 or 1), snapshot revision, payload. Edge tag bit
// zero denotes a true surface boundary, not a local ribbon cut.
@group(0) @binding(1) var<storage, read_write> rows: array<vec4u>;
@group(0) @binding(2) var<storage, read> checks: array<ValidationReport>;
// Expected global counts and revision. IDs of each kind form [0,count).
@group(0) @binding(3) var<storage, read> expected: array<vec4u>;
@group(0) @binding(4) var<storage, read_write> status: array<u32>;

const LOCAL = 1u;
const STALE = 2u;
const IDENTITY = 4u;
const REPLICA = 8u;
const INCOMPLETE = 16u;
const CUT = 32u;
const RESOURCE = 64u;

struct View {
    d: MeshDesc,
    side: u32,
    start: vec3u,
    size: vec3u,
}

fn view(d: MeshDesc, side: u32) -> View {
    // Dense Batch::build ranges only. No padded imports in this spike.
    let v = d.vertex_base + d.edge_base + d.face_base;
    let e = v + d.vertex_capacity;
    return View(d, side, vec3u(v, e, e + d.edge_capacity), vec3u(d.vertex_count, d.edge_count, d.face_count));
}

// Exhaustive lookup deliberately avoids a second unverified index.
fn lookup(p: View, kind: u32, id: u32) -> u32 {
    for (var i = 0u; i < p.size[kind]; i++) {
        if rows[p.start[kind] + i].x == id { return i; }
    }
    return INVALID;
}

fn endpoints(p: View, e: u32) -> vec2u {
    let v = edge_vertices(&patches, p.d, e);
    return vec2u(rows[p.start.x + v.x].x, rows[p.start.x + v.y].x);
}

fn same_face(p: View, f: u32, other: View, g: u32) -> bool {
    let a = face_corners(&patches, p.d, f);
    let b = face_corners(&patches, other.d, g);
    let x = face_edges(&patches, p.d, f);
    let y = face_edges(&patches, other.d, g);
    for (var shift = 0u; shift < 3u; shift++) {
        var same = true;
        for (var i = 0u; i < 3u; i++) {
            let j = (i + shift) % 3u;
            if rows[p.start.x + a[i]].x != rows[other.start.x + b[j]].x
                || rows[p.start.y + (x[i] >> 1u)].x != rows[other.start.y + (y[j] >> 1u)].x {
                same = false;
            }
        }
        if same { return true; }
    }
    return false;
}

fn inspect_row(p: View, other: View, kind: u32, i: u32, spec: vec4u) -> u32 {
    let r = rows[p.start[kind] + i];
    var errors = 0u;
    if r.z != spec.w { errors |= STALE; }
    if r.x >= spec[kind] || r.y > 1u || lookup(p, kind, r.x) != i { errors |= IDENTITY; }
    let j = lookup(other, kind, r.x);
    let copied = j != INVALID;
    if copied {
        if any(rows[other.start[kind] + j] != r) { errors |= REPLICA; }
    } else if r.y != p.side {
        errors |= IDENTITY;
    }

    if kind == 1u {
        let v = edge_vertices(&patches, p.d, i);
        let owners = vec2u(rows[p.start.x + v.x].y, rows[p.start.x + v.y].y);
        if !copied && any(owners != vec2u(p.side)) { errors |= INCOMPLETE; }
        if copied {
            let a = endpoints(p, i);
            let b = endpoints(other, j);
            if any(a != b) && any(a != b.yx) { errors |= REPLICA; }
        }
        let real = (r.w & 1u) != 0u;
        let border = edge_is_boundary(&patches, p.d, i);
        // The edge owner and each endpoint owner require both sides
        // of an interior edge. Only the outer halo may end early.
        if real != border && (real || r.y == p.side || any(owners == vec2u(p.side))) {
            errors |= CUT;
        }
    }
    if kind == 2u {
        if copied {
            if !same_face(p, i, other, j) { errors |= REPLICA; }
        } else {
            // Every face must be present at all of its vertex and edge
            // owners. This is the completeness condition for owner fans.
            let vertices = face_corners(&patches, p.d, i);
            let edges = face_edges(&patches, p.d, i);
            for (var k = 0u; k < 3u; k++) {
                if rows[p.start.x + vertices[k]].y != p.side
                    || rows[p.start.y + (edges[k] >> 1u)].y != p.side { errors |= INCOMPLETE; }
            }
        }
    }
    return errors;
}

fn locally_valid(m: u32) -> bool {
    return checks[m].status == VALIDATION_OK && checks[m].checked == FAULT_KINDS;
}

fn inspect_pair(pair: u32, spec: vec4u, ctx: WorkgroupContext) -> u32 {
    let m = 2u * pair;
    let left = mesh_desc_checked_rows(&patches, m);
    let right = mesh_desc_checked_rows(&patches, m + 1u);
    var errors = 0u;
    var owned = 0u;
    if !left.ok || !right.ok || !locally_valid(m) || !locally_valid(m + 1u) {
        errors |= LOCAL;
    } else {
        let views = array(view(left.desc, 0u), view(right.desc, 1u));
        for (var side = 0u; side < 2u; side++) {
            let p = views[side];
            if p.d.revision != spec.w { errors |= STALE; }
            for (var k = 0u; k < 3u; k++) {
                for (var i = ctx.index; i < p.size[k]; i += WORKGROUP_SIZE) {
                    errors |= inspect_row(p, views[1u - side], k, i, spec);
                    owned += u32(rows[p.start[k] + i].y == side);
                }
            }
        }
    }
    // With unique, in-range IDs and agreeing owners, there can be at
    // most one owner per ID. Equality of totals proves full coverage.
    let total = reduce_sum_u32(owned, ctx);
    let result = reduce_or_u32(errors, ctx);
    if scratch_max_missing(ctx) != 0u { return RESOURCE; }
    return result | select(0u, IDENTITY, total != spec.x + spec.y + spec.z);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn inspect(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let result = inspect_pair(group.x, expected[group.x], ctx);
    if ctx.index == 0u { status[group.x] = result; }
}
