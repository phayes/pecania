//! Try one round of edge edits on a private copy of a mesh.
//!
//! Use one workgroup per mesh and one scratch word per lane. Initialize
//! the trial with `topology_trial` in one lane. After a storage barrier,
//! call `prepare_trial` in every lane. Then dispatch `select_trial` followed
//! by `apply_trial` once for each edit, in order. Try a split first, then
//! a collapse, then a flip. Each pair makes at most one edit.
//!
//! A `COMPLETE` trial still needs [motion and surface checks](../../docs/uniform_remeshing.md#evaluate-projected-motion-in-wesl)
//! before you can use the copy. Discard the entire copy if the trial or
//! those checks fail. See [how to run a trial](../../docs/uniform_remeshing.md#apply-a-topology-trial-in-wesl).
import workgroup::context::{WorkgroupContext, WORKGROUP_SIZE};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import nibe_gpu::collectives::reduce::reduce_sum_u32;
import package::mesh::layout::{
    MeshWords, MeshDesc, CheckedMeshDesc, ClaimWords, INVALID, mesh_desc_checked_rows,
    vertex_rows_fit, edge_rows_fit, face_rows_fit, edge_vertices, edge_faces, vertex_edge,
};
@if(!mesh_read_only)
import package::mesh::layout::{set_mesh_growth, set_mesh_revision};
import package::mesh::query::{vertex_fan_begin, vertex_fan_next, VERTEX_FAN_WALKING, VERTEX_FAN_DONE};
import package::mesh::positions::{Positions, ValuesOut, Locks};
import package::remeshing::select::{
    Choice, SELECTED, NO_EDIT, RESOURCE,
    choose_edit, split_long, collapse_short, improve_shape, split_midpoint,
};
import package::edit::split::{split_offer, split_delta, SplitOffer};
@if(!mesh_read_only)
import package::edit::split::{split_initialize, split_commit};
import package::edit::collapse::{collapse_offer, COLLAPSE_ALLOWED};
import package::edit::contract::{plan_collapse, CollapsePlan};
@if(!mesh_read_only)
import package::edit::contract::{apply_collapse, publish_collapse};
import package::mesh::quad::{quad_of, edge_joined, JOIN_NO};
@if(!mesh_read_only)
import package::mesh::quad::flip_quad;
import package::edit::retire::{RowRetirement, remaining_row};

public const PENDING = 1u;
public const READY = 2u;
public const PICKED = 3u;
public const COMPLETE = 4u;
public const NEED_CAPACITY = 5u;
public const SHORTAGE = 6u;
public const STALE = 7u;
public const EXHAUSTED = 8u;
public const INVALID_INPUT = 9u;

/// Phase and changed flags. At most one of each edit can be accepted.
public const SPLIT = 1u;
public const COLLAPSE = 2u;
public const FLIP = 4u;

/// One slot per mesh. Local rows, except for the monotonic stable ID
/// counter. On NEED_CAPACITY vertices/edges/faces report the required
/// live counts. On COMPLETE they report the final live counts.
public struct Trial {
    status: u32,
    phase: u32,
    changed: u32,
    inserted: u32,
    h: f32,
    revision: u32,
    next_id: u32,
    vertices: u32,
    edges: u32,
    faces: u32,
    choice: Choice,
}

alias Trials = ptr<storage, array<Trial>, read_write>;
alias Tags = ptr<storage, array<u32>, read_write>;

/// Initialize once for the current private snapshot. Supply the next
/// unused stable ID, above every previously issued ID, or INVALID if
/// exhausted. Keep all bindings and the trial slot exclusive throughout.
public fn topology_trial(h: f32, revision: u32, next_id: u32) -> Trial {
    var t: Trial;
    t.status = PENDING;
    t.phase = SPLIT;
    t.h = h;
    t.revision = revision;
    t.next_id = next_id;
    t.inserted = INVALID;
    return t;
}

// No lane may still be reading a slot when lane zero updates it.
fn save(trials: Trials, m: u32, t: Trial, ctx: WorkgroupContext) {
    storageBarrier();
    if ctx.index == 0u { (*trials)[m] = t; }
    storageBarrier();
}

fn snapshot_fault(checked: CheckedMeshDesc, t: Trial) -> u32 {
    if !checked.ok { return SHORTAGE; }
    if checked.desc.revision != t.revision { return STALE; }
    return 0u;
}

/// Include boundary edges, chart changes, explicit segment endpoints
/// and isolates in the constraints consumed by all later passes.
public fn prepare_trial(mesh: MeshWords, m: u32, ids: Locks, pins: Tags,
                        segments: Tags, charts: Locks, trials: Trials, ctx: WorkgroupContext) {
    if m >= arrayLength(trials) { return; }
    var t = (*trials)[m];
    if broadcast_u32(t.status,0u,ctx) != PENDING { return; }
    let checked = mesh_desc_checked_rows(mesh,m);
    let d = checked.desc;
    var fault = snapshot_fault(checked,t);
    if fault == 0u {
        if !vertex_rows_fit(d,arrayLength(ids)) || !vertex_rows_fit(d,arrayLength(pins))
            || !edge_rows_fit(d,arrayLength(segments)) || !face_rows_fit(d,arrayLength(charts)) {
            fault = SHORTAGE;
        } else if d.face_count == 0u || split_long(t.h).kind == 0u {
            fault = INVALID_INPUT;
        }
    }
    var bad = 0u;
    if fault == 0u {
        for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
            bad |= u32((*ids)[d.vertex_base+v] >= t.next_id);
        }
    }
    let errors = reduce_sum_u32(bad,ctx);
    if errors != 0u { fault = INVALID_INPUT; }
    let missing = scratch_max_missing(ctx);
    if missing != 0u { fault = SHORTAGE; }
    if broadcast_u32(fault,0u,ctx) != 0u {
        t.status = fault;
        save(trials,m,t,ctx);
        return;
    }
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        let f = edge_faces(mesh,d,e);
        if any(f >= vec2u(d.face_count))
            || (*charts)[d.face_base+f.x] != (*charts)[d.face_base+f.y] {
            (*segments)[d.edge_base+e] |= 1u;
        }
    }
    storageBarrier();
    for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
        var is_pinned = vertex_edge(mesh,d,v) == INVALID;
        var fan = vertex_fan_begin(mesh,d,v,d.edge_count);
        loop {
            fan = vertex_fan_next(mesh,d,fan);
            if fan.state != VERTEX_FAN_WALKING {
                if fan.state != VERTEX_FAN_DONE { is_pinned = true; }
                break;
            }
            if (*segments)[d.edge_base+fan.edge] != 0u { is_pinned = true; break; }
        }
        if is_pinned { (*pins)[d.vertex_base+v] |= 1u; }
    }
    t.vertices = d.vertex_count;
    t.edges = d.edge_count;
    t.faces = d.face_count;
    t.status = READY;
    save(trials,m,t,ctx);
}

/// Keep the selection bindings read-only. Rebind their same buffers
/// writable in the next dispatch to apply the choice.
public fn select_trial(mesh: MeshWords, m: u32, points: Positions, ids: Locks, pins: Locks,
                       segments: Locks, trials: Trials, ctx: WorkgroupContext) {
    if m >= arrayLength(trials) { return; }
    var t = (*trials)[m];
    if broadcast_u32(t.status,0u,ctx) != READY { return; }
    let fault = snapshot_fault(mesh_desc_checked_rows(mesh,m),t);
    if broadcast_u32(fault,0u,ctx) != 0u {
        t.status = fault;
        save(trials,m,t,ctx);
        return;
    }
    var rule = split_long(t.h);
    if t.phase == COLLAPSE { rule = collapse_short(t.h,t.inserted); }
    if t.phase == FLIP { rule = improve_shape(t.h); }
    t.choice = choose_edit(mesh,m,points,ids,pins,segments,rule,ctx);
    t.status = PICKED;
    if t.choice.status != SELECTED && t.choice.status != NO_EDIT {
        t.status = select(INVALID_INPUT,SHORTAGE,t.choice.status == RESOURCE);
    }
    save(trials,m,t,ctx);
}

fn move_tags(rows: Tags, base: u32, plan: RowRetirement) {
    for (var i = 0u; i < 3u; i++) {
        if plan.moved[i] != INVALID {
            (*rows)[base+plan.retired[i]] = (*rows)[base+plan.moved[i]];
        }
    }
}

fn add_rows(d: MeshDesc, q: SplitOffer, id: u32, points: ValuesOut, ids: Tags,
            pins: Tags, segments: Tags, charts: Tags) {
    let delta = split_delta(d,q,0u);
    let a = (*points)[d.vertex_base+q.ends.x].xyz;
    let b = (*points)[d.vertex_base+q.ends.y].xyz;
    let row = d.vertex_base+delta.vertex;
    (*points)[row] = vec4f(split_midpoint(a,b),0.0);
    (*ids)[row] = id;
    (*pins)[row] = 0u;
    (*segments)[d.edge_base+delta.other] = 0u;
    for (var side = 0u; side < 2u; side++) {
        (*segments)[d.edge_base+delta.spokes[side]] = 0u;
        (*charts)[d.face_base+delta.children[side]] = (*charts)[d.face_base+q.faces[side]];
    }
}

fn contract_rows(d: MeshDesc, p: CollapsePlan, points: ValuesOut, ids: Tags,
                 pins: Tags, segments: Tags, charts: Tags) {
    if p.vertices.moved.x != INVALID {
        (*points)[d.vertex_base+p.removed] = (*points)[d.vertex_base+p.vertices.moved.x];
    }
    move_tags(ids,d.vertex_base,p.vertices);
    move_tags(pins,d.vertex_base,p.vertices);
    move_tags(segments,d.edge_base,p.edges);
    move_tags(charts,d.face_base,p.faces);
}

/// Only consume a PICKED slot produced by select_trial with no intervening
/// edits or binding changes. Recheck the revision and all resource ranges
/// before writing any topology or attributes for this edit.
@if(!mesh_read_only)
public fn apply_trial(mesh: MeshWords, m: u32, claims: ClaimWords, points: ValuesOut, ids: Tags,
                      pins: Tags, segments: Tags, charts: Tags, trials: Trials, ctx: WorkgroupContext) {
    if m >= arrayLength(trials) { return; }
    var t = (*trials)[m];
    if broadcast_u32(t.status,0u,ctx) != PICKED { return; }
    let checked = mesh_desc_checked_rows(mesh,m);
    let d = checked.desc;
    var fault = snapshot_fault(checked,t);
    let e = t.choice.edge;
    let action = broadcast_u32(select(0u,t.phase,t.choice.status == SELECTED),0u,ctx);
    var p: CollapsePlan;
    if fault == 0u {
        if !vertex_rows_fit(d,arrayLength(points)) || !vertex_rows_fit(d,arrayLength(ids))
            || !vertex_rows_fit(d,arrayLength(pins)) || !edge_rows_fit(d,arrayLength(segments))
            || !face_rows_fit(d,arrayLength(charts)) {
            fault = SHORTAGE;
        } else if action != 0u && (t.revision == INVALID || (action == SPLIT && t.next_id == INVALID)) {
            fault = EXHAUSTED;
        } else if action != 0u && e >= d.edge_count {
            fault = STALE;
        } else if action == SPLIT {
            t.vertices = d.vertex_count + 1u;
            t.edges = d.edge_count + 3u;
            t.faces = d.face_count + 2u;
            if t.vertices > d.vertex_capacity || t.edges > d.edge_capacity || t.faces > d.face_capacity {
                fault = NEED_CAPACITY;
            } else {
                let q = split_offer(mesh,d,e);
                if !q.ok || q.boundary { fault = STALE; }
            }
        } else if action == COLLAPSE {
            let q = collapse_offer(mesh,d,e,edge_vertices(mesh,d,e).y == t.choice.kept);
            if q.status != COLLAPSE_ALLOWED || q.kept != t.choice.kept || q.site.boundary {
                fault = STALE;
            } else {
                p = plan_collapse(d,q,arrayLength(claims));
                if !p.ok { fault = SHORTAGE; }
            }
        } else if action == FLIP {
            let q = quad_of(mesh,d,e);
            if !q.ok || edge_joined(mesh,d,q,d.edge_count) != JOIN_NO { fault = STALE; }
        }
    }
    if broadcast_u32(fault,0u,ctx) != 0u {
        t.status = fault;
        save(trials,m,t,ctx);
        return;
    }

    storageBarrier();
    if action == SPLIT {
        // Only the writer needs the local split site after preflight.
        var q: SplitOffer;
        if ctx.index == 0u {
            q = split_offer(mesh,d,e);
            split_initialize(mesh,d,q,0u);
            add_rows(d,q,t.next_id,points,ids,pins,segments,charts);
        }
        storageBarrier();
        if ctx.index == 0u {
            split_commit(mesh,d,q,0u);
            set_mesh_growth(mesh,m,vec3u(t.vertices,t.edges,t.faces),t.revision+1u);
        }
        t.inserted = d.vertex_count;
        t.next_id++;
    } else if action == COLLAPSE {
        apply_collapse(mesh,claims,d,p,ctx);
        if ctx.index == 0u { contract_rows(d,p,points,ids,pins,segments,charts); }
        publish_collapse(mesh,m,p,t.revision+1u,ctx);
        t.inserted = remaining_row(p.vertices,t.inserted);
        t.vertices = p.vertices.after;
        t.edges = p.edges.after;
        t.faces = p.faces.after;
    } else if action == FLIP {
        if ctx.index == 0u {
            let q = quad_of(mesh,d,e);
            _ = flip_quad(mesh,d,q);
            set_mesh_revision(mesh,m,t.revision+1u);
        }
    }
    if action != 0u {
        t.changed |= action;
        t.revision++;
    }
    t.phase <<= 1u;
    t.status = select(READY,COMPLETE,t.phase > FLIP);
    t.choice = Choice();
    save(trials,m,t,ctx);
}
