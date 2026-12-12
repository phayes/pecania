// Phase 4.0. One workgroup checks all patches of a surface. The host
// supplies immutable dense ranges, disjoint expected tables and a strict
// local report for each participant from the preceding dispatch.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::{reduce_min_u32, reduce_or_u32};
import mopmesh::workgroup::layout::{
    INVALID, MeshDesc, mesh_desc_checked_rows, edge_vertices, face_edges,
};
import mopmesh::workgroup::query::face_corners;
import mopmesh::workgroup::validate::{ValidationReport, VALIDATION_OK, FAULT_KINDS};

public struct Surface {
    first_patch: u32,
    patch_count: u32,
    first_element: u32,
    revision: u32,
    counts: vec4u,
}
public struct Element {
    owner: u32,
    copies: u32,
    payload: u32,
    reserved: u32,
    vertices: vec4u,
    edges: vec4u,
}
public struct Report {
    bits: u32,
    first: u32,
}

// The shared layout and split helpers take a read_write pointer. Tests
// compare every input word after this read-only pass.
@group(0) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage, read> rows: array<vec4u>;
@group(0) @binding(2) var<storage, read> local_checks: array<ValidationReport>;
@group(0) @binding(3) var<storage, read> surfaces: array<Surface>;
@group(0) @binding(4) var<storage, read> expected: array<Element>;
@group(0) @binding(5) var<storage, read_write> seen: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> reports: array<Report>;

// Keep in sync with reference::Fault. Repeated copies race only on
// which lane first sets the bit. All duplicates have the same fault key.
const RANGE = 0u;
const DUPLICATE = 1u;
const COPIES = 2u;
const OWNER = 3u;
const STALE = 4u;
const BOUNDARY = 5u;
const PAYLOAD = 6u;
const CONNECTIVITY = 7u;
const LOCAL = 8u;
const RESOURCE = 9u;

fn fail(report: ptr<function, Report>, check: u32, kind: u32, id: u32, participant: u32) {
    (*report).bits |= 1u << check;
    let key = (check << 28u) | (kind << 26u) | (min(id, 0x1fffffu) << 5u) | participant;
    (*report).first = min((*report).first, key);
}

public fn bases(d: MeshDesc) -> vec3u {
    let v = d.vertex_base + d.edge_base + d.face_base;
    return vec3u(v, v + d.vertex_capacity, v + d.vertex_capacity + d.edge_capacity);
}

fn matches_face(d: MeshDesc, base: vec3u, i: u32, item: Element) -> bool {
    let v = face_corners(&mesh, d, i);
    let e = face_edges(&mesh, d, i);
    for (var shift = 0u; shift < 3u; shift++) {
        var same = true;
        for (var j = 0u; j < 3u; j++) {
            let k = (j + shift) % 3u;
            if rows[base.x + v[j]].x != item.vertices[k] ||
                rows[base.y + (e[j] >> 1u)].x != item.edges[k] {
                same = false;
            }
        }
        if same { return true; }
    }
    return false;
}

fn check_patch(s: Surface, side: u32, d: MeshDesc, lane: u32, result: ptr<function, Report>) {
    let base = bases(d);
    let count = vec3u(d.vertex_count, d.edge_count, d.face_count);
    var first = s.first_element;
    for (var kind = 0u; kind < 3u; kind++) {
        for (var i = lane; i < count[kind]; i += WORKGROUP_SIZE) {
            let r = rows[base[kind] + i];
            let id = r.x;
            if id >= s.counts[kind] {
                fail(result, RANGE, kind, id, side);
                continue;
            }
            let bit = 1u << side;
            if (atomicOr(&seen[first + id], bit) & bit) != 0u {
                fail(result, DUPLICATE, kind, id, side);
            }
            let item = expected[first + id];
            if r.y != item.owner { fail(result, OWNER, kind, id, side); }
            if r.z != s.revision || d.revision != s.revision {
                fail(result, STALE, kind, id, side);
            }
            let changed = r.w ^ item.payload;
            if kind == 1u && (changed & 1u) != 0u { fail(result, BOUNDARY, kind, id, side); }
            if changed > u32(kind == 1u) { fail(result, PAYLOAD, kind, id, side); }
            if kind == 1u {
                let ends = edge_vertices(&mesh, d, i);
                let a = rows[base.x + ends.x].x;
                let b = rows[base.x + ends.y].x;
                if any(vec2u(min(a,b), max(a,b)) != item.vertices.xy) {
                    fail(result, CONNECTIVITY, kind, id, side);
                }
            }
            if kind == 2u && !matches_face(d, base, i, item) {
                fail(result, CONNECTIVITY, kind, id, side);
            }
        }
        first += s.counts[kind];
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn inspect(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let s = surfaces[group.x];
    var result = Report(0u, INVALID);
    // All lanes preflight every participant before following a single relation.
    if s.revision == INVALID || s.patch_count == 0u || s.patch_count > 32u {
        fail(&result, LOCAL, 0u, 0u, 0u);
    }
    for (var side = 0u; side < s.patch_count && s.patch_count <= 32u; side++) {
        let m = s.first_patch + side;
        if !mesh_desc_checked_rows(&mesh, m).ok || local_checks[m].status != VALIDATION_OK ||
           local_checks[m].checked != FAULT_KINDS {
            fail(&result, LOCAL, 0u, 0u, side);
        }
    }
    let valid = result.bits == 0u;
    let total = s.counts.x + s.counts.y + s.counts.z;
    for (var i = ctx.index; i < total; i += WORKGROUP_SIZE) {
        atomicStore(&seen[s.first_element + i], 0u);
    }
    storageBarrier();
    if valid {
        for (var side = 0u; side < s.patch_count; side++) {
            let d = mesh_desc_checked_rows(&mesh, s.first_patch + side).desc;
            check_patch(s, side, d, ctx.index, &result);
        }
    }
    storageBarrier();
    if valid {
        var first = s.first_element;
        for (var k = 0u; k < 3u; k++) {
            for (var id = ctx.index; id < s.counts[k]; id += WORKGROUP_SIZE) {
                let changed = atomicLoad(&seen[first + id]) ^ expected[first + id].copies;
                if changed != 0u { fail(&result, COPIES, k, id, firstTrailingBit(changed)); }
            }
            first += s.counts[k];
        }
    }
    let bits = reduce_or_u32(result.bits, ctx);
    let key = reduce_min_u32(result.first, ctx);
    let missing = scratch_max_missing(ctx);
    if ctx.index == 0u {
        var summary = Report(bits, key);
        // Neither reduction result is usable if scratch was exhausted.
        if missing != 0u { summary = Report(1u << RESOURCE, RESOURCE << 28u); }
        reports[group.x] = summary;
    }
}

// Read one vertex only after the whole surface passes. A later dispatch
// observes the result without a host decision or a readback between passes.
@group(0) @binding(7) var<storage, read_write> observed: array<vec4u>;

@compute @workgroup_size(1)
fn observe(@builtin(workgroup_id) group: vec3u) {
    let i = group.x;
    observed[i] = vec4u(INVALID);
    if reports[i].bits != 0u || reports[i].first != INVALID { return; }
    let d = mesh_desc_checked_rows(&mesh, surfaces[i].first_patch);
    if d.ok && d.desc.vertex_count != 0u {
        observed[i] = rows[bases(d.desc).x];
    }
}
