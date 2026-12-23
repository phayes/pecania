//! Merge matching vertices and map each input vertex to its new index.
//! Use one workgroup per disjoint range. Set first=0 for standalone buffers.
//! Input and unique rows have the same 16-byte stride. IDs are range-local.
import workgroup::context::{WORKGROUP_SIZE,WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::reduce_min_u32;
import nibe_gpu::collectives::scan::inclusive_scan_sum_total;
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
