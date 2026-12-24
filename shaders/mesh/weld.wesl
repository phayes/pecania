//! Merge matching vertices in order of first appearance and map each input to its new index.
//! Input and output vertices each occupy 16 bytes. Indices start at zero in each range.
//! Use [`weld_vertices`] for one workgroup per disjoint range. Set `first` to zero
//! for standalone buffers. Use [`weld_vertices_step`] to split one large range
//! across workgroups.
import workgroup::context::{WORKGROUP_SIZE,WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::reduce_min_u32;
import nibe_gpu::collectives::scan::inclusive_scan_sum_total;
import nibe_gpu::device::compact::{CompactStep, compact_position};
import nibe_gpu::dispatch::linear_invocation_index;
import nibe_gpu::hash::integer::hash_combine;

public const POSITION=0u;
public const POSITION_TAG=1u;
public const KEY=2u;

public const WELDED=1u;
public const WELD_INPUT=2u;
public const WELD_NONFINITE=3u;
public const WELD_LIMIT=4u;
public const WELD_SCRATCH=5u;
const NONE=0xffffffffu;

public struct WeldReport {
    status: u32,
    rows: u32,
    vertices: u32,
    first_bad: u32,
}

alias Rows=ptr<storage,array<vec4u>,read>;
alias Table=ptr<storage,array<atomic<u32>>,read_write>;
alias Map=ptr<storage,array<u32>,read_write>;

fn key(row:vec4u,mode:u32)->vec4u {
    if mode==KEY { return row; }
    let xyz=select(row.xyz,vec3u(),(row.xyz&vec3u(0x7fffffffu))==vec3u());
    return vec4u(xyz,select(0u,row.w,mode==POSITION_TAG));
}

// Each slot holds the least ordinal seen for one immutable key.
// Spurious weak-CAS failures must retry the same slot.
fn insert(rows:Rows,first:u32,n:u32,i:u32,mode:u32,table:Table)->u32 {
    let k=key((*rows)[first+i],mode);
    let h=hash_combine(hash_combine(k.x,k.y),hash_combine(k.z,k.w));
    var slot=h%(2u*n);
    for (var attempt=0u;attempt<256u;attempt++) {
        let at=2u*first+slot;
        let claim=atomicCompareExchangeWeak(&(*table)[at],NONE,i);
        if claim.exchanged { return at; }
        if claim.old_value==NONE { continue; }
        if all(key((*rows)[first+claim.old_value],mode)==k) {
            atomicMin(&(*table)[at],i);
            return at;
        }
        slot=select(slot+1u,0u,slot+1u==2u*n);
    }
    return NONE;
}

/// All lanes call together. Reserve two atomic words per input row and
/// one ordinary workgroup scratch word per lane. Consume only WELDED.
public fn weld_vertices(rows:Rows,first:u32,count:u32,mode:u32,table:Table,
        remap:Map,source:Map,unique:ptr<storage,array<vec4u>,read_write>,
        ctx:WorkgroupContext)->WeldReport {
    var r=WeldReport(WELDED,count,0u,NONE);
    let end=min(min(arrayLength(rows),arrayLength(table)/2u),
                min(arrayLength(unique),min(arrayLength(remap),arrayLength(source))));
    var n=count;
    if mode>KEY || first>end || count>end-first {
        r.status=WELD_INPUT;
        n=0u;
    }
    let width=(n+WORKGROUP_SIZE-1u)/WORKGROUP_SIZE;
    let begin=ctx.index*width;
    let stop=min(n,begin+width);
    for (var i=ctx.index;i<n;i+=WORKGROUP_SIZE) {
        atomicStore(&(*table)[2u*(first+i)],NONE);
        atomicStore(&(*table)[2u*(first+i)+1u],NONE);
    }
    storageBarrier();
    var failure=NONE;
    for (var i=begin;i<stop;i++) {
        if mode!=KEY && any(((*rows)[first+i].xyz&vec3u(0x7f800000u))==vec3u(0x7f800000u)) {
            failure=min(failure,2u*i);
            continue;
        }
        let slot=insert(rows,first,n,i,mode,table);
        if slot==NONE { failure=min(failure,2u*i+1u); }
        (*remap)[first+i]=slot;
    }
    storageBarrier();
    let bad=reduce_min_u32(failure,ctx);
    // Resolve every owner before reusing the table as an owner-to-ID map.
    var owners=0u;
    let missing=scratch_max_missing(ctx);
    if bad==NONE && missing==0u {
        for (var i=begin;i<stop;i++) {
            let owner=atomicLoad(&(*table)[(*remap)[first+i]]);
            (*remap)[first+i]=owner;
            owners+=u32(owner==i);
        }
    }
    storageBarrier();
    let scan=inclusive_scan_sum_total(owners,ctx);
    if scratch_max_missing(ctx)!=0u { r.status=WELD_SCRATCH; }
    else if bad!=NONE {
        r.status=select(WELD_NONFINITE,WELD_LIMIT,(bad&1u)!=0u);
        r.first_bad=bad/2u;
    }
    if r.status==WELDED {
        r.vertices=scan.total;
        var id=scan.through-owners;
        for (var i=begin;i<stop;i++) {
            if (*remap)[first+i]!=i { continue; }
            atomicStore(&(*table)[2u*first+i],id);
            (*unique)[first+id]=(*rows)[first+i];
            (*source)[first+id]=i;
            id++;
        }
    }
    storageBarrier();
    if r.status==WELDED {
        for (var i=begin;i<stop;i++) {
            (*remap)[first+i]=atomicLoad(&(*table)[2u*first+(*remap)[first+i]]);
        }
    }
    storageBarrier();
    return r;
}

/// Clear the lookup table and the error record.
public const WELD_CLEAR = 0u;
/// Group matching rows and keep the earliest row in each group.
public const WELD_INSERT = 1u;
/// Map each row to the first row that matches it.
public const WELD_OWNERS = 2u;
/// Assign consecutive indices to first occurrences in input order.
public const WELD_COMPACT = 3u;
/// Write the final index for each input row and the weld report.
public const WELD_FINISH = 4u;

/// Controls one dispatch of [`weld_vertices_step`]. Keep the same mode throughout.
public struct WeldStep {
    /// Use the current record from Nibe's `CompactPlan::select(count, lanes)`
    /// for `WELD_COMPACT`. Use the last record for all other actions.
    compact: CompactStep,
    /// Which step to run, from `WELD_CLEAR` through `WELD_FINISH`.
    action: u32,
    /// Match finite xyz coordinates (`POSITION`), include the fourth word
    /// (`POSITION_TAG`), or compare all 128 bits exactly (`KEY`).
    /// Both position modes treat positive and negative zero as equal.
    mode: u32,
    padding: vec2u,
}

// The last table word holds NONE on success or twice the first failing row.
// An odd value adds one for a probe limit failure. Even means a nonfinite coordinate.
// Row errors take priority over a scratch shortage when both occur.
const NO_SCRATCH=0xfffffffeu;

fn weld_failure(table: Table, n: u32) -> u32 {
    return atomicLoad(&(*table)[2u * n]);
}

/// Merges the first `count` rows across workgroups in the same order as
/// [`weld_vertices`]. Every lane calls together with the same `step`, including
/// lanes without rows. Match the plan's workgroup size throughout. Compaction
/// synchronizes workgroup scratch internally. Use separate dispatches in order.
///
/// 1. Run `WELD_CLEAR` with one lane per table word (`2 * count + 1`).
/// 2. Run `WELD_INSERT`, then `WELD_OWNERS`, each with one lane per row.
/// 3. Run `WELD_COMPACT` for every dispatch in the selection plan, in order.
/// 4. Run `WELD_FINISH` with one lane per row, or one workgroup for zero rows.
///
/// Keep the same buffers throughout. Reserve `2 * count + 1` atomic words for
/// `table`, the plan's workspace size and one ordinary scratch word per lane.
/// Allow `count` entries each for `remap`, `source` and `unique`, plus one report.
///
/// Use the outputs only if `reports[0].status` is `WELDED`. Each `remap` entry
/// indexes `unique`, and `source` gives the first input row for each vertex.
/// On failure, `first_bad` identifies the earliest nonfinite position
/// (`WELD_NONFINITE`) or failed table search (`WELD_LIMIT`).
/// An unknown mode or too few entries in `rows`, `table`, `remap`, `source` or
/// `unique` gives `WELD_INPUT`. Size `workspace` and `reports` as above.
/// `WELD_SCRATCH` reports a scratch shortage while counting or selecting rows.
/// Keep scratch available during scans too. A scan alone cannot report a shortage.
public fn weld_vertices_step(step: WeldStep, rows: Rows, table: Table, remap: Map, source: Map,
        unique: ptr<storage, array<vec4u>, read_write>,
        workspace: ptr<storage, array<u32>, read_write>,
        reports: ptr<storage, array<WeldReport>, read_write>,
        group: vec3u, groups: vec3u, ctx: WorkgroupContext) {
    let n = step.compact.count;
    let i = linear_invocation_index(group, groups, ctx.index, WORKGROUP_SIZE);

    let room = min(min(arrayLength(rows), (arrayLength(table) - 1u) / 2u),
                   min(arrayLength(unique), min(arrayLength(remap), arrayLength(source))));
    if step.mode > KEY || n > room {
        if step.action == WELD_FINISH && i == 0u {
            (*reports)[0] = WeldReport(WELD_INPUT, n, 0u, NONE);
        }
        return;
    }

    // All lanes must join the scan even when the dispatch processes no rows.
    if step.action == WELD_COMPACT {
        let keep = i < n && weld_failure(table, n) == NONE && (*remap)[i] == i;
        let place = compact_position(step.compact, keep, workspace, group, groups, ctx);
        if place.write_item {
            atomicStore(&(*table)[i], place.destination);
            (*unique)[place.destination] = (*rows)[i];
            (*source)[place.destination] = i;
        }
        // Only count and selection steps carry the row count needed to find the error word.
        if scratch_max_missing(ctx) != 0u && step.compact.phase != 0u {
            atomicMin(&(*table)[2u * n], NO_SCRATCH);
        }
        return;
    }

    if step.action == WELD_CLEAR {
        if i <= 2u * n { atomicStore(&(*table)[i], NONE); }
        return;
    }

    // Taking the minimum keeps the earliest error regardless of execution order.
    if step.action == WELD_INSERT {
        if i >= n { return; }
        if step.mode != KEY && any(((*rows)[i].xyz & vec3u(0x7f800000u)) == vec3u(0x7f800000u)) {
            atomicMin(&(*table)[2u * n], 2u * i);
            return;
        }
        let slot = insert(rows, 0u, n, i, step.mode, table);
        if slot == NONE { atomicMin(&(*table)[2u * n], 2u * i + 1u); }
        (*remap)[i] = slot;
        return;
    }

    let failure = weld_failure(table, n);
    if step.action == WELD_OWNERS {
        if i < n && failure == NONE { (*remap)[i] = atomicLoad(&(*table)[(*remap)[i]]); }
        return;
    }

    // Replace each first-row number with the index assigned during compaction.
    if i < n && failure == NONE { (*remap)[i] = atomicLoad(&(*table)[(*remap)[i]]); }
    if i == 0u {
        var report = WeldReport(WELDED, n, 0u, NONE);
        if failure == NONE {
            report.vertices = (*workspace)[0];
        } else if failure == NO_SCRATCH {
            report.status = WELD_SCRATCH;
        } else {
            report.status = select(WELD_NONFINITE, WELD_LIMIT, (failure & 1u) != 0u);
            report.first_bad = failure / 2u;
        }
        (*reports)[0] = report;
    }
}
