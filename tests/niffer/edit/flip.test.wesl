// Exercise the public three-phase API, including every lane's report.
import workgroup::context::{WorkgroupContext, WORKGROUP_SIZE};
import nibe_gpu::collectives::reduce::reduce_sum_u32;
import pecania::workgroup::layout::{mesh_desc, set_mesh_revision, edge_vertices, face_vertices, INVALID};
import pecania::workgroup::validate::{ValidationState, validate_mesh, VALIDATION_OK};
import pecania::workgroup::flip::{
    FlipBatch, FlipState, FlipReport, FLIP_COMMITTED, FLIP_REFUSED_LAYOUT, FLIP_STALE,
    flip_begin, flip_begin_at, flip_offer, flip_request, flip_select, flip_select_with,
    flip_selected, flip_apply_one, flip_end, flip_corners,
};
import package::flat_support::{build_mesh, find_edge, grid_triangles};

@group(1) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(1) @binding(1) var<storage, read_write> tris: array<u32>;
@group(1) @binding(2) var<storage, read_write> claims: array<atomic<u32>>;
@group(1) @binding(3) var<storage, read_write> edits: array<u32>;
@group(1) @binding(4) var<storage, read_write> original: array<u32>;
var<workgroup> state: FlipState;
var<workgroup> check: ValidationState;

fn list(batch: FlipBatch, want: bool, ctx: WorkgroupContext) {
    let d = batch.desc;
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        let q = flip_offer(&mesh, batch, e);
        flip_request(&edits, batch, q, want && q.ok, &state);
    }
}

fn finish(batch: FlipBatch, count: u32, ctx: WorkgroupContext) -> FlipReport {
    for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
        let q = flip_selected(&mesh, &edits, batch, i);
        if q.ok { _ = flip_apply_one(&mesh, &edits, batch, q); }
    }
    return flip_end(&mesh, &edits, batch, &state, ctx);
}

fn apply(batch: FlipBatch, want: bool, ctx: WorkgroupContext) -> FlipReport {
    list(batch, want, ctx);
    let count = flip_select(&mesh, &claims, &edits, batch, &state, ctx);
    return finish(batch, count, ctx);
}

fn refused(r: FlipReport, status: u32) -> bool {
    return r.status == status && r.revision == 0u && r.requested == 0u &&
        r.flips == 0u && r.conflicts == 0u && r.undecided == 0u && r.joined == 0u;
}

fn scratch_untouched(ctx: WorkgroupContext) -> bool {
    var clean = true;
    for (var i = ctx.index; i < arrayLength(&claims); i += WORKGROUP_SIZE) {
        clean = clean && atomicLoad(&claims[i]) == 0xfeedfaceu;
    }
    for (var i = ctx.index; i < arrayLength(&edits); i += WORKGROUP_SIZE) {
        clean = clean && edits[i] == 0xa5a5a5a5u;
    }
    return clean;
}

fn quad(lane: u32) {
    if lane == 0u {
        build_mesh(&mesh, &tris, grid_triangles(&tris, 2u), 4u);
        set_mesh_revision(&mesh, 0u, 0xffffffffu);
    }
}

@buffer(mesh, 58u, 0xffffffffu)
@buffer(tris, 6u, 0u)
@buffer(claims, 5u, 0u)
@buffer(edits, 52u, 0u)
@setup(quad)
@expects(1u)
fn test_reuse_after_wrap_stale_and_refused_mesh(ctx: WorkgroupContext) -> u32 {
    let start = flip_begin_at(&mesh, &claims, &edits, 0u, 0xffffffffu, &state, ctx);
    let first = apply(start, true, ctx);
    for (var i = ctx.index; i < arrayLength(&claims); i += WORKGROUP_SIZE) {
        atomicStore(&claims[i], 0xfeedfaceu);
    }
    for (var i = ctx.index; i < arrayLength(&edits); i += WORKGROUP_SIZE) {
        edits[i] = 0xa5a5a5a5u;
    }
    storageBarrier();
    let old = flip_begin_at(&mesh, &claims, &edits, 0u, 0xffffffffu, &state, ctx);
    let stale = apply(old, true, ctx);
    let missing = flip_begin_at(&mesh, &claims, &edits, 1u, 5u, &state, ctx);
    let bad = apply(missing, false, ctx);
    let untouched = scratch_untouched(ctx) && find_edge(&mesh, 0u, 3u) != INVALID;
    storageBarrier();
    let empty = apply(flip_begin(&mesh, &claims, &edits, 0u, &state, ctx), false, ctx);
    let again = apply(flip_begin_at(&mesh, &claims, &edits, 0u, 0u, &state, ctx), true, ctx);
    let good = first.status == FLIP_COMMITTED && first.requested == 1u && first.flips == 1u &&
        first.revision == 0u && untouched && old.desc.edge_count == 0u && missing.desc.edge_count == 0u &&
        refused(stale, FLIP_STALE) && refused(bad, FLIP_REFUSED_LAYOUT) &&
        empty.status == FLIP_COMMITTED && empty.flips == 0u && empty.requested == 0u &&
        empty.revision == 0u && again.status == FLIP_COMMITTED && again.flips == 1u &&
        again.revision == 1u && mesh_desc(&mesh, 0u).revision == 1u && find_edge(&mesh, 1u, 2u) != INVALID;
    return u32(reduce_sum_u32(u32(good), ctx) == WORKGROUP_SIZE);
}

@buffer(mesh, 58u, 0xffffffffu)
@buffer(tris, 6u, 0u)
@buffer(claims, 5u, 0xfeedfaceu)
@buffer(edits, 51u, 0xa5a5a5a5u)
@setup(quad)
@expects(1u)
fn test_short_scratch_refuses_before_a_write(ctx: WorkgroupContext) -> u32 {
    let batch = flip_begin(&mesh, &claims, &edits, 0u, &state, ctx);
    let r = apply(batch, true, ctx);
    let good = batch.desc.edge_count == 0u && refused(r, FLIP_REFUSED_LAYOUT) &&
        scratch_untouched(ctx) && mesh_desc(&mesh, 0u).revision == 0xffffffffu &&
        find_edge(&mesh, 1u, 2u) != INVALID;
    return u32(reduce_sum_u32(u32(good), ctx) == WORKGROUP_SIZE);
}

@buffer(mesh, 529u, 0xffffffffu)
@buffer(tris, 96u, 0u)
@buffer(claims, 26u, 0xfeedfaceu)
@buffer(edits, 592u, 0xa5a5a5a5u)
@buffer(original, 56u, 0xffffffffu)
@expects(1u)
fn test_multiple_winners_publish_once(ctx: WorkgroupContext) -> u32 {
    if ctx.index == 0u {
        build_mesh(&mesh, &tris, grid_triangles(&tris, 5u), 25u);
    }
    storageBarrier();
    let d = mesh_desc(&mesh, 0u);
    // The triangle input itself is a continuous per-corner attribute.
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        let v = edge_vertices(&mesh, d, e);
        original[e] = 32u * min(v.x, v.y) + max(v.x, v.y);
    }
    storageBarrier();
    let batch = flip_begin(&mesh, &claims, &edits, 0u, &state, ctx);
    list(batch, true, ctx);
    let count = flip_select(&mesh, &claims, &edits, batch, &state, ctx);
    for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
        let q = flip_selected(&mesh, &edits, batch, i);
        if !q.ok { continue; }
        let src = flip_corners(d, q);
        let a = vec3u(tris[src.first.x], tris[src.first.y], tris[src.first.z]);
        let b = vec3u(tris[src.second.x], tris[src.second.y], tris[src.second.z]);
        let delta = flip_apply_one(&mesh, &edits, batch, q);
        for (var k = 0u; k < 3u; k++) {
            tris[3u * delta.faces.x + k] = a[k];
            tris[3u * delta.faces.y + k] = b[k];
        }
    }
    let r = flip_end(&mesh, &edits, batch, &state, ctx);
    var changed = 0u;
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        let v = edge_vertices(&mesh, d, e);
        changed += u32(original[e] != 32u * min(v.x, v.y) + max(v.x, v.y));
    }
    var transferred = true;
    for (var f = ctx.index; f < d.face_count; f += WORKGROUP_SIZE) {
        let i = 3u * f;
        let values = vec3u(tris[i], tris[i + 1u], tris[i + 2u]);
        transferred = transferred && all(values == face_vertices(&mesh, d, f));
    }
    let actual = reduce_sum_u32(changed, ctx);
    let valid = validate_mesh(&mesh, 0u, &claims, &check, ctx);
    let good = r.status == FLIP_COMMITTED && r.requested == 40u &&
        transferred && actual == r.flips && valid.status == VALIDATION_OK &&
        r.flips > 1u && r.conflicts > 0u && r.joined == 0u &&
        r.requested == r.flips + r.conflicts + r.undecided &&
        r.revision == 1u && mesh_desc(&mesh, 0u).revision == 1u;
    return u32(reduce_sum_u32(u32(good), ctx) == WORKGROUP_SIZE);
}

@buffer(mesh, 88u, 0xffffffffu)
@buffer(tris, 12u, 0u)
@buffer(claims, 5u, 0xfeedfaceu)
@buffer(edits, 88u, 0xa5a5a5a5u)
@expects(1u)
fn test_tetrahedron_already_joined_and_unresolved(ctx: WorkgroupContext) -> u32 {
    if ctx.index == 0u {
        let faces = array(0u, 1u, 2u, 1u, 0u, 3u, 2u, 1u, 3u, 0u, 2u, 3u);
        for (var i = 0u; i < 12u; i++) { tris[i] = faces[i]; }
        build_mesh(&mesh, &tris, 4u, 4u);
    }
    storageBarrier();
    // All six footprints use all four vertices. Each of the four rounds
    // rejects one request because its replacement edge already exists.
    var good = true;
    for (var step = 0u; step < 4u; step++) {
        let batch = flip_begin(&mesh, &claims, &edits, 0u, &state, ctx);
        list(batch, true, ctx);
        let rounds = array(4u, 4u, 0u, 6u)[step];
        var count = 0u;
        if step < 2u {
            count = flip_select(&mesh, &claims, &edits, batch, &state, ctx);
        } else {
            count = flip_select_with(&mesh, &claims, &edits, batch, rounds, 11u, &state, ctx);
        }
        let r = finish(batch, count, ctx);
        good = good && r.status == FLIP_COMMITTED && r.requested == 6u && r.joined == rounds &&
            r.undecided == 6u - rounds && r.flips == 0u && r.conflicts == 0u &&
            r.revision == 0u && mesh_desc(&mesh, 0u).revision == 0u;
        storageBarrier();
    }
    return u32(reduce_sum_u32(u32(good), ctx) == WORKGROUP_SIZE);
}
