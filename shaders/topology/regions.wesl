//! Connected patches of faces with caller-supplied per-edge barriers.
//! Pass validated topology. The caller tracks edits to barriers.
import workgroup::context::{WORKGROUP_SIZE,WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import nibe_gpu::collectives::reduce::reduce_sum_u32;
import package::mesh::layout::{MeshWords,mesh_desc_checked_rows,attribute_rows_fit,edge_faces};
import package::topology::groups::{Labels,Temporary,clear_choices,offer,join,compress};

public const READY = 1u;
public const REFUSED = 2u;
public const NO_SCRATCH = 3u;

public struct RegionReport {
    status: u32,
    missing: u32,
    revision: u32,
    faces: u32,
    regions: u32,
    rounds: u32,
}

public fn face_regions(mesh: MeshWords, m: u32, barriers: ptr<storage,array<u32>,read>,
                       labels: Labels, temp: Temporary, ctx: WorkgroupContext) -> RegionReport {
    let checked = mesh_desc_checked_rows(mesh,m);
    let d = checked.desc;
    let base = d.face_base;
    let n = d.face_count;
    let fits = checked.ok && attribute_rows_fit(base,n,arrayLength(labels))
        && attribute_rows_fit(base,n,arrayLength(temp))
        && attribute_rows_fit(d.edge_base,d.edge_count,arrayLength(barriers));
    if broadcast_u32(u32(fits),0u,ctx) == 0u {
        return RegionReport(REFUSED,0u,0u,0u,0u,0u);
    }
    var assigned = 0u;
    for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
        (*labels)[base+i] = i;
        assigned++;
    }
    storageBarrier();

    var count = reduce_sum_u32(assigned,ctx);
    var rounds = 0u;
    for (var bound = count; bound > 1u; bound >>= 1u) {
        clear_choices(base,n,temp,ctx);
        for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
            if (*barriers)[d.edge_base+e] != 0u { continue; }
            let pair = edge_faces(mesh,d,e);
            if all(pair < vec2u(n)) { offer(base,pair,labels,temp); }
        }
        let joined = join(base,n,labels,temp,ctx);
        if joined == 0u { break; }
        compress(base,n,labels,temp,joined,ctx);
        count -= joined;
        rounds++;
    }
    let missing = scratch_max_missing(ctx);
    if missing != 0u {
        return RegionReport(NO_SCRATCH,missing,0u,0u,0u,0u);
    }
    return RegionReport(READY,0u,d.revision,n,count,rounds);
}
