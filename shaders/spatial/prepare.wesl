//! Capture mesh features and build or refit a hierarchy of bounding boxes.
//! One linear workgroup per mesh, all lanes, except for the `_step`
//! functions, which build the index of a large mesh with many.
//! Order these dispatches around capture_surface. All bound arrays are disjoint. The matching
//! validated topology must stay fixed through gather_surface.
//! REFIT callers retain the same descriptors, items and branch plan
//! across captures without external writes. Shaders can check ranges
//! and revisions but cannot detect a substituted buffer.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::broadcast::{broadcast_u32, broadcast_vec2u};
import nibe_gpu::collectives::scan::inclusive_scan_sum_total;
import nibe_gpu::collectives::reduce::{reduce_sum_u32, reduce_or_u32, reduce_min_max_vec3f};
import nibe_gpu::device::raw::sort::{RawSortStep, radix_sort_indices};
import nibe_gpu::dispatch::linear_invocation_index;
import nibe_gpu::geom::box::Box_3d_f32;
import nibe_gpu::spatial::bvh::{BvhNode, bvh_view, bvh_node_count};
import nibe_gpu::spatial::bvh_build::{BvhItem, BvhBranch, bvh_item, bvh_build_plan, bvh_refit};
import package::edit::order::{edit_keys, set_edit_key, sort_edits, edit_slot};
import package::mesh::layout::{
    EditWords, INVALID, MeshWords, mesh_desc_checked_rows, attribute_rows_fit, face_edges,
};
import package::mesh::query::face_corners;
import package::geom::source::{Surface, SourceTriangle, HIT, EMPTY, RESOURCE};
import package::surface::capture::{SurfaceReport, SurfaceReports, surface_status};
import package::mesh::positions::positions_ready;
import package::spatial::prepared::{
    PreparedDesc, FaceFeatures, SNAPSHOT, FEATURES, INDEX, REFIT, EXHAUSTED, projection_bounds,
};

private alias DescriptorsOut = ptr<storage, array<PreparedDesc>, read_write>;
private alias Items = ptr<storage, array<BvhItem>, read>;
private alias Branches = ptr<storage, array<BvhBranch>, read>;

/// Reserve disjoint intervals across meshes. Items and nodes use the
/// same offset in different arrays. Features use the original face base.
public struct Reservation {
    offset: u32,
    capacity: u32,
    requested: u32,
}

const CAPTURING = 0x80000000u;
const SORTING = 0x80000001u;
const PLANNING = 0x80000002u;
const FITTING = 0x80000003u;
// Each BvhNode occupies 16 u32 words in the sort buffer.
const NODE_WORDS = 16u;

/// First dispatch, including retries. Descriptors initially zero.
public fn begin_snapshot(m: u32, out: DescriptorsOut, ctx: WorkgroupContext) {
    if ctx.index != 0u || m >= arrayLength(out) { return; }
    var d: PreparedDesc;
    let previous = (*out)[m];
    d.epoch = previous.epoch;
    if d.epoch == INVALID {
        d.status = EXHAUSTED;
    } else {
        d.epoch++;
        d.status = CAPTURING;
        // Keep only a completed index as a refit candidate. No ready
        // bits survive. Queries cannot observe the old capture as live.
        if previous.status == HIT && (previous.ready & INDEX) != 0u {
            d.capture = previous.capture;
            d.tree = previous.tree;
        }
    }
    (*out)[m] = d;
}

/// After capture_surface. Needs one free scratch word per lane for
/// counting and optional compaction. Never compact face IDs.
public fn gather_surface(mesh: MeshWords, m: u32, reports: SurfaceReports, triangles: Surface,
    reservations: ptr<storage, array<Reservation>, read>,
    features: ptr<storage, array<FaceFeatures>, read_write>,
    items: ptr<storage, array<BvhItem>, read_write>, out: DescriptorsOut, ctx: WorkgroupContext) {
    var d: PreparedDesc;
    if m < arrayLength(out) { d = (*out)[m]; }
    var reserve: Reservation;
    if m < arrayLength(reservations) { reserve = (*reservations)[m]; }
    let indexed = (reserve.requested & INDEX) != 0u;
    let ids = (reserve.requested & FEATURES) != 0u;
    let checked = mesh_desc_checked_rows(mesh,m);
    let desc = checked.desc;
    let previous = d;
    d.capture = SurfaceReport();
    d.tree = bvh_view(0u,0u);
    var refit = false;
    var count = 0u;
    if d.status == CAPTURING && m < arrayLength(reports) {
        d.capture = (*reports)[m];
        let r = d.capture;
        d.status = surface_status(r,arrayLength(triangles));
        if m >= arrayLength(reservations) { d.status = RESOURCE; }
        if d.status == HIT || d.status == EMPTY {
            if !checked.ok || !positions_ready(desc,r.source) || desc.face_base != r.base
                || desc.face_count != r.faces || (reserve.requested & ~(SNAPSHOT|FEATURES|INDEX|REFIT)) != 0u
                || (!indexed && (reserve.requested & REFIT) != 0u)
                || (ids && !attribute_rows_fit(r.base,r.faces,arrayLength(features)))
                || (indexed && (r.usable > reserve.capacity
                    || !attribute_rows_fit(reserve.offset,r.usable,arrayLength(items)))) {
                d.status = RESOURCE;
            } else {
                count = r.faces;
                let old = previous.capture;
                refit = (reserve.requested & REFIT) != 0u && d.status == HIT
                    && old.status == HIT && positions_ready(desc,old.source)
                    && old.source.id == r.source.id && old.base == r.base && old.faces == r.faces
                    && previous.tree.offset == reserve.offset && previous.tree.count == r.usable;
            }
        }
    } else if d.status != EXHAUSTED {
        d.status = RESOURCE;
    }
    d.ready = 0u;
    let faces = broadcast_u32(count,0u,ctx);
    let compact = broadcast_u32(u32(indexed && faces != d.capture.usable),0u,ctx) != 0u;
    var emitted = 0u;
    var usable = 0u;
    var changed = 0u;
    for (var first = 0u; first < faces; first += WORKGROUP_SIZE) {
        let f = first + ctx.index;
        var t: SourceTriangle;
        if f < faces {
            let row = d.capture.base + f;
            t = (*triangles)[row];
            if ids {
                (*features)[row] = FaceFeatures(face_corners(mesh,desc,f),0u,face_edges(mesh,desc,f),0u);
            }
        }
        let live = u32(t.kind == HIT);
        usable += live;
        var dst = f;
        if compact {
            let rank = inclusive_scan_sum_total(live,ctx);
            dst = emitted + rank.through - live;
            emitted += rank.total;
        }
        if indexed && live != 0u && dst < d.capture.usable {
            let b = projection_bounds(t);
            // Compact ranks are unique. Each writer checks its own
            // previous slot before replacing it. With all faces live
            // and equal counts the ordering is necessarily unchanged.
            let row = reserve.offset + dst;
            if compact && refit && (*items)[row].id != f { changed = 1u; }
            // Keep the sorted slot in key so a refit can reuse it.
            (*items)[row].low = b.low;
            (*items)[row].id = f;
            (*items)[row].high = b.high;
        }
    }
    let total = reduce_sum_u32(usable,ctx);
    if compact { changed = reduce_sum_u32(changed,ctx); }
    let missing = scratch_max_missing(ctx);
    storageBarrier();
    if ctx.index == 0u && m < arrayLength(out) {
        if d.status == HIT || d.status == EMPTY {
            if missing != 0u || total != d.capture.usable || (compact && emitted != total) {
                d.status = RESOURCE;
            } else {
                d.ready = SNAPSHOT | (reserve.requested & FEATURES);
                if indexed {
                    d.tree = bvh_view(reserve.offset,d.capture.usable);
                    if d.tree.count == 0u {
                        d.ready |= INDEX;
                    } else {
                        if refit && changed == 0u { d.ready |= REFIT; }
                        d.status = SORTING;
                    }
                }
            }
        }
        (*out)[m] = d;
    }
}

fn fits(d: PreparedDesc, items: u32, plan: u32) -> bool {
    return d.tree.count != 0u && d.tree.count == d.capture.usable
        && attribute_rows_fit(d.tree.offset,d.tree.count,items)
        && attribute_rows_fit(d.tree.offset,bvh_node_count(d.tree.count),plan);
}

/// Writes triangle boxes to `sorted` in Morton order, which groups nearby
/// boxes by position. Ties keep face order. A refit reuses the previous order.
///
/// Reserve one row per usable triangle in both `items` and `sorted` at the
/// mesh's reserved offset. Bind the node buffer as `words` for temporary
/// storage. Sorting overwrites it. For `REFIT`, keep `items`, the descriptors
/// and the branch plan unchanged between captures.
///
/// Dispatch separately after [`gather_surface`]. All lanes must call in uniform
/// control flow with four free scratch words per lane. Storage barriers
/// separate sorting steps and follow the descriptor update.
public fn sort_surface(m: u32, items: ptr<storage, array<BvhItem>, read_write>, words: EditWords,
    sorted: ptr<storage, array<BvhItem>, read_write>, out: DescriptorsOut, ctx: WorkgroupContext) {
    var d: PreparedDesc;
    if m < arrayLength(out) { d = (*out)[m]; }
    if d.status == SORTING && (!fits(d,arrayLength(items),arrayLength(words)/NODE_WORDS)
            || !attribute_rows_fit(d.tree.offset,d.tree.count,arrayLength(sorted))) {
        d.ready = 0u;
        d.status = RESOURCE;
    }
    let live = d.status == SORTING;
    let first = d.tree.offset;
    let count = broadcast_u32(select(0u,d.tree.count,live),0u,ctx);
    let ranked = broadcast_u32(u32(live &&(d.ready & REFIT) == 0u),0u,ctx) != 0u;
    let keys = edit_keys(words,NODE_WORDS*first,count,true);

    if ranked {
        // Use the same coordinate range for every box center in this mesh.
        var low = vec3f(3.4028234e38);
        var high = -low;
        for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
            low = min(low,(*items)[first + i].low);
            high = max(high,(*items)[first + i].high);
        }
        let bounds = reduce_min_max_vec3f(low,high,ctx);
        let scene = Box_3d_f32(bounds.min,bounds.max);

        // sort_edits sorts largest first. Invert both values to sort by
        // increasing Morton code, then by original face order.
        for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
            let item = (*items)[first + i];
            let key = bvh_item(Box_3d_f32(item.low,item.high),item.id,scene).key;
            set_edit_key(words,keys,i,vec2u(~key,~i));
        }
        storageBarrier();
        let order = sort_edits(words,keys,ctx);
        for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
            (*items)[first + i].key = edit_slot(words,order,i);
        }
    }

    // Only a new plan needs Morton codes. A refit just needs each saved slot.
    for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
        let item = (*items)[first + i];
        var key = 0u;
        if ranked { key = ~(*words)[NODE_WORDS*first + 2u*i]; }
        (*sorted)[first + item.key] = BvhItem(item.low,item.id,item.high,key);
    }
    let missing = scratch_max_missing(ctx);
    storageBarrier();
    if ctx.index == 0u && m < arrayLength(out) {
        if live && missing != 0u {
            d.ready = 0u;
            d.status = RESOURCE;
        } else if live {
            d.status = select(FITTING,PLANNING,ranked);
        }
        (*out)[m] = d;
    }
    storageBarrier();
}

/// Builds the tree structure from the `sorted` output of [`sort_surface`].
/// A refit keeps the existing plan. Dispatch separately between sorting and
/// [`fit_surface`]. All lanes must call in uniform control flow. No scratch
/// is needed. A storage barrier precedes the descriptor update.
// A branch and its parent may write different fields of the same row in parallel.
public fn plan_surface(m: u32, items: Items,
    plan: ptr<storage, array<BvhBranch>, read_write>, out: DescriptorsOut, ctx: WorkgroupContext) {
    var d: PreparedDesc;
    if m < arrayLength(out) { d = (*out)[m]; }
    if d.status == PLANNING {
        let ready = d.ready;
        d.ready = 0u;
        d.status = RESOURCE;
        if fits(d,arrayLength(items),arrayLength(plan)) {
            for (var i = ctx.index; i < bvh_node_count(d.tree.count); i += WORKGROUP_SIZE) {
                bvh_build_plan(d.tree,i,d.tree.offset,items,plan);
            }
            d.ready = ready;
            d.status = FITTING;
        }
    }
    storageBarrier();
    if ctx.index == 0u && m < arrayLength(out) { (*out)[m] = d; }
}

/// Updates the tree's bounding boxes and marks the index ready for queries.
/// Dispatch once after [`plan_surface`]. Bind the `sorted` output of
/// [`sort_surface`] as `items`, including on a refit.
///
/// All lanes must call in uniform control flow with one free scratch word
/// per lane. The function uses a storage barrier after each occupied level
/// and another after updating the descriptor.
public fn fit_surface(m: u32, items: Items, plan: Branches,
    nodes: ptr<storage, array<BvhNode>, read_write>, out: DescriptorsOut, ctx: WorkgroupContext) {
    var d: PreparedDesc;
    if m < arrayLength(out) { d = (*out)[m]; }
    let unready = d.status >= CAPTURING;
    var n = 0u;
    if d.status == FITTING && fits(d,arrayLength(items),arrayLength(plan))
            && attribute_rows_fit(d.tree.offset,bvh_node_count(d.tree.count),arrayLength(nodes)) {
        n = bvh_node_count(d.tree.count);
    }

    // Mark occupied levels so we can skip empty ones. Fit children first
    // because each parent combines its children's boxes.
    var used = vec2u();
    for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
        let level = (*plan)[d.tree.offset + i].level;
        used |= select(vec2u(1u << (level & 31u),0u),vec2u(0u,1u << (level & 31u)),level >= 32u);
    }
    let levels = broadcast_vec2u(vec2u(reduce_or_u32(used.x,ctx),reduce_or_u32(used.y,ctx)),0u,ctx);
    let missing = scratch_max_missing(ctx);
    for (var level = 0u; level < 64u; level++) {
        if ((levels[level / 32u] >> (level & 31u)) & 1u) == 0u { continue; }
        for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
            bvh_refit(d.tree,i,level,d.tree.offset,items,plan,nodes);
        }
        storageBarrier();
    }

    if ctx.index == 0u && m < arrayLength(out) {
        if n != 0u && missing == 0u {
            d.status = HIT;
            d.ready |= INDEX;
        } else if unready {
            d.ready = 0u;
            d.status = RESOURCE;
        }
        (*out)[m] = d;
    }
    storageBarrier();
}

/// Find one bounding box per workgroup. Assign one lane per reserved triangle.
public const SORT_MEASURE = 0u;
/// Use one workgroup to combine the boxes into a box around the whole mesh.
public const SORT_COMBINE = 1u;
/// Compute a key from each box center. Assign one lane per reserved triangle.
public const SORT_KEYS = 2u;
/// Run the next dispatch in the sort plan to order the triangle indices.
public const SORT_INDICES = 3u;
/// Copy boxes into sorted order. Assign one lane per reserved triangle.
public const SORT_PLACE = 4u;
/// Use one workgroup to record whether to build or reuse the tree structure.
public const SORT_FINISH = 5u;

/// Parameters shared by all workgroups in one [`sort_surface_step`] dispatch.
public struct SortSurfaceStep {
    /// Use the matching arena sort record for each `SORT_INDICES` dispatch.
    /// Use the plan's first record for every other action.
    sort: RawSortStep,
    /// Sort action to run, from `SORT_MEASURE` through `SORT_FINISH`.
    action: u32,
    /// Index of the mesh in `out`.
    mesh: u32,
    padding: vec2u,
}

/// Parameters for one [`plan_surface_step`] or [`fit_surface_step`] dispatch.
public struct TreeStep {
    /// Index of the mesh in the descriptor buffer.
    mesh: u32,
    /// Level to update (0 through 63) or `FIT_FINISH`. Planning ignores this field.
    level: u32,
    padding: vec2u,
}

/// Use one workgroup after the last level to mark the tree ready for queries.
public const FIT_FINISH = 64u;

/// Groups nearby triangle boxes in `sorted` across multiple workgroups.
///
/// After [`gather_surface`], dispatch `SORT_MEASURE`, `SORT_COMBINE`, `SORT_KEYS`,
/// then `SORT_INDICES` for each plan dispatch in order with its grid, then
/// `SORT_PLACE` and `SORT_FINISH`. Use one workgroup for combine and finish.
/// For measure, keys and place, use `ceil(capacity / WORKGROUP_SIZE)` workgroups.
///
/// At the mesh's offset, reserve one row per usable triangle in both `items`
/// and `sorted`. Keep the same items, descriptors and branch plan across
/// captures for refits, as in [`sort_surface`].
///
/// Bind the node buffer as `words`. Within this mesh's rows, use Nibe's
/// ascending arena `SortPlan` for the reserved capacity. Give indices and
/// 32-bit keys one word each per slot. Keep both ranges, the live count at
/// `count_at` and workspace disjoint. Leave six words per measurement
/// workgroup immediately after the count. Use absolute word offsets.
///
/// Every lane must call uniformly with the plan's workgroup size and unmodified
/// builtins. Leave four scratch words per lane and `16 * ceil(WORKGROUP_SIZE / 32)`
/// atomic scratch words per workgroup free. Internal barriers synchronize lanes
/// within a workgroup. Separate dispatches synchronize workgroups.
public fn sort_surface_step(step: SortSurfaceStep, items: ptr<storage, array<BvhItem>, read_write>,
    words: EditWords, sorted: ptr<storage, array<BvhItem>, read_write>, out: DescriptorsOut,
    group: vec3u, groups: vec3u, ctx: WorkgroupContext) {
    let sort = step.sort;
    if step.action == SORT_INDICES {
        radix_sort_indices(sort,words,group,groups,ctx);
        return;
    }

    let m = step.mesh;
    var d: PreparedDesc;
    if m < arrayLength(out) { d = (*out)[m]; }
    let live = d.status == SORTING && d.tree.count <= sort.capacity
        && fits(d,arrayLength(items),arrayLength(words)/NODE_WORDS)
        && attribute_rows_fit(d.tree.offset,d.tree.count,arrayLength(sorted));
    let first = d.tree.offset;
    let count = select(0u,d.tree.count,live);
    let ranked = live && (d.ready & REFIT) == 0u;
    let i = linear_invocation_index(group,groups,ctx.index,WORKGROUP_SIZE);
    // Each group writes six words after the count. The combined box reuses the first row.
    let scene = sort.count_at + 1u;

    if step.action == SORT_MEASURE || step.action == SORT_COMBINE {
        var low = vec3f(3.4028234e38);
        var high = -low;
        var row = scene;
        if step.action == SORT_MEASURE {
            row += 6u*linear_invocation_index(group,groups,0u,1u);
            if ranked && i < count {
                low = (*items)[first + i].low;
                high = (*items)[first + i].high;
            }
        } else {
            let rows = sort.capacity/WORKGROUP_SIZE + u32(sort.capacity%WORKGROUP_SIZE != 0u);
            for (var r = ctx.index; r < rows; r += WORKGROUP_SIZE) {
                let part = read_bounds(words,scene + 6u*r);
                low = min(low,part.low);
                high = max(high,part.high);
            }
        }
        let bounds = reduce_min_max_vec3f(low,high,ctx);
        // Wait for all lanes to read the first box before lane 0 overwrites it.
        storageBarrier();
        if ctx.index == 0u {
            for (var axis = 0u; axis < 3u; axis++) {
                (*words)[row + axis] = bitcast<u32>(bounds.min[axis]);
                (*words)[row + 3u + axis] = bitcast<u32>(bounds.max[axis]);
            }
            if step.action == SORT_COMBINE { (*words)[sort.count_at] = select(0u,count,ranked); }
        }
        return;
    }

    if step.action == SORT_KEYS {
        if ranked && i < count {
            let item = (*items)[first + i];
            let key = bvh_item(Box_3d_f32(item.low,item.high),item.id,read_bounds(words,scene)).key;
            (*words)[sort.keys + i] = key;
        }
        return;
    }

    if step.action == SORT_PLACE {
        if i >= count { return; }
        if ranked {
            // Remember where this triangle goes so a refit can skip sorting.
            let row = (*words)[sort.indices + i];
            let item = (*items)[first + row];
            (*sorted)[first + i] = BvhItem(item.low,item.id,item.high,(*words)[sort.keys + row]);
            (*items)[first + row].key = i;
        } else {
            let item = (*items)[first + i];
            (*sorted)[first + item.key] = BvhItem(item.low,item.id,item.high,0u);
        }
        return;
    }

    if i == 0u && m < arrayLength(out) && d.status == SORTING {
        if live {
            d.status = select(FITTING,PLANNING,ranked);
        } else {
            d.ready = 0u;
            d.status = RESOURCE;
        }
        (*out)[m] = d;
    }
}

fn read_bounds(words: EditWords, at: u32) -> Box_3d_f32 {
    var low: vec3f;
    var high: vec3f;
    for (var axis = 0u; axis < 3u; axis++) {
        low[axis] = bitcast<f32>((*words)[at + axis]);
        high[axis] = bitcast<f32>((*words)[at + 3u + axis]);
    }
    return Box_3d_f32(low,high);
}

/// Builds the branches of the search tree. A refit keeps the existing branches.
/// Dispatch once after [`sort_surface_step`] finishes, with at least one lane
/// per reserved triangle. Bind `sorted` as `items` and reserve one `plan` row
/// per tree node at the mesh's offset. No scratch or barriers are needed.
public fn plan_surface_step(step: TreeStep, items: Items,
    plan: ptr<storage, array<BvhBranch>, read_write>,
    descs: ptr<storage, array<PreparedDesc>, read>,
    group: vec3u, groups: vec3u, ctx: WorkgroupContext) {
    if step.mesh >= arrayLength(descs) { return; }
    let d = (*descs)[step.mesh];
    if d.status == PLANNING && fits(d,arrayLength(items),arrayLength(plan)) {
        let i = linear_invocation_index(group,groups,ctx.index,WORKGROUP_SIZE);
        bvh_build_plan(d.tree,i,d.tree.offset,items,plan);
    }
}

/// Updates one level of bounding boxes so queries can skip distant branches.
/// After [`plan_surface_step`], dispatch levels 0 through 63 in order, with at
/// least one lane per reserved triangle. Then dispatch `FIT_FINISH` once with
/// one workgroup. For capacity `n >= 2`, you may skip levels from
/// `ceil(log2(n))` through 31. A single triangle needs level 0.
///
/// Bind `sorted` from [`sort_surface_step`] as `items` even on a refit. Use the
/// same branch plan and reserve one `nodes` row per tree node at the mesh's
/// offset. Separate dispatches order the levels. No scratch is needed.
public fn fit_surface_step(step: TreeStep, items: Items, plan: Branches,
    nodes: ptr<storage, array<BvhNode>, read_write>, out: DescriptorsOut,
    group: vec3u, groups: vec3u, ctx: WorkgroupContext) {
    if step.mesh >= arrayLength(out) { return; }
    var d = (*out)[step.mesh];
    let i = linear_invocation_index(group,groups,ctx.index,WORKGROUP_SIZE);
    let live = (d.status == PLANNING || d.status == FITTING)
        && fits(d,arrayLength(items),arrayLength(plan))
        && attribute_rows_fit(d.tree.offset,bvh_node_count(d.tree.count),arrayLength(nodes));
    if step.level != FIT_FINISH {
        if live { bvh_refit(d.tree,i,step.level,d.tree.offset,items,plan,nodes); }
        return;
    }

    if i == 0u {
        if live {
            d.status = HIT;
            d.ready |= INDEX;
        } else if d.status >= CAPTURING {
            d.ready = 0u;
            d.status = RESOURCE;
        }
        (*out)[step.mesh] = d;
    }
}
