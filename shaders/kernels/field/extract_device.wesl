//! Extract one indexed surface from a grid shared across workgroups.
//! One immutable grid, six ordered dispatches. See [field extraction](../../../docs/field_extraction.md).
//! All group counts are ceil(nodes/1024) except the two summary passes.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::{reduce_sum_u32,reduce_min_u32};
import nibe_gpu::collectives::scan::inclusive_scan_sum_total;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import package::field::grid::{Grid,FieldReport,coordinates,address,check_node,
    valid_grid_up_to,INDEXED,INVALID_GRID,CAPACITY,RESOURCE};
import package::field::contours::{NETS,CUBES,DUAL,SINGULAR};
import package::field::extract::{measure,emit_cell};

struct Job {
    grid: Grid,
    phase: u32,
}

@group(0) @binding(0) var<storage,read> job:Job;
@group(0) @binding(1) var<storage,read> values:array<f32>;
@group(0) @binding(2) var<storage,read_write> offsets:array<vec2u>;
@group(0) @binding(3) var<storage,read_write> points:array<vec4f>;
@group(0) @binding(4) var<storage,read_write> indices:array<u32>;
@group(0) @binding(5) var<storage,read_write> sizes:array<vec2u>;
@group(0) @binding(6) var<storage,read_write> tiles:array<FieldReport>;
@group(0) @binding(7) var<storage,read_write> reports:array<FieldReport>;

const TILE=1024u;
const NONE=0xffffffffu;
const CHECK=0u;
const VALIDATE=1u;
const COUNT=2u;
const SCAN=3u;
const REBASE=4u;
const EMIT=5u;

fn inspect(g:Grid)->FieldReport {
    var r:FieldReport;
    r.generation=g.generation;
    r.capacity=g.capacity;
    r.method=g.method;
    r.first=NONE;
    r.status=INVALID_GRID;
    if (g.method!=CUBES && g.method!=NETS && g.method!=DUAL) ||
        !valid_grid_up_to(g,arrayLength(&values),16777216u) { return r; }
    r.samples=g.size.x*g.size.y*g.size.z;
    r.status=RESOURCE;
    if g.capacity==0u || g.capacity>65536u || g.capacity>arrayLength(&points) ||
        g.capacity>arrayLength(&indices)/3u || r.samples>g.slots || g.slots>arrayLength(&offsets) ||
        (r.samples+TILE-1u)/TILE>arrayLength(&tiles) { return r; }
    r.status=INDEXED;
    return r;
}

// One workgroup scans contiguous runs of tile summaries. Only a lane's
// own run is overwritten. The next dispatch sees all exclusive bases.
fn summarize(prior:FieldReport,count:u32,phase:u32,ctx:WorkgroupContext)->FieldReport {
    var r=prior;
    let width=(count+WORKGROUP_SIZE-1u)/WORKGROUP_SIZE;
    let begin=ctx.index*width;
    let end=min(begin+width,count);
    var failed=NONE;
    var unavailable=0u;
    for (var i=begin;i<end;i++) {
        let t=tiles[i];
        r.ties+=t.ties;
        r.cells+=t.cells;
        r.sheets+=t.sheets;
        r.tunnels+=t.tunnels;
        r.vertices+=t.vertices;
        r.faces+=t.faces;
        if t.status==INDEXED { continue; }
        if t.status<INVALID_GRID || t.status>SINGULAR || t.first>=r.samples { unavailable=1u; }
        else { failed=min(failed,(t.first<<4u)|t.status); }
    }
    r.ties=reduce_sum_u32(r.ties,ctx);
    r.cells=reduce_sum_u32(r.cells,ctx);
    r.sheets=reduce_sum_u32(r.sheets,ctx);
    r.tunnels=reduce_sum_u32(r.tunnels,ctx);
    let bad=reduce_min_u32(failed,ctx);
    let shortfall=reduce_sum_u32(unavailable,ctx);
    let v=inclusive_scan_sum_total(r.vertices,ctx);
    let f=inclusive_scan_sum_total(r.faces,ctx);
    var base=vec2u(v.through-r.vertices,f.through-r.faces);
    r.vertices=0u;
    r.faces=0u;
    let missing=scratch_max_missing(ctx);
    if missing!=0u || shortfall!=0u { r.status=RESOURCE; }
    else if bad!=NONE { r.status=bad&15u; r.first=bad>>4u; }
    else if phase==SCAN && r.status==INDEXED {
        r.vertices=v.total;
        r.faces=f.total;
        if max(v.total,f.total)>r.capacity { r.status=CAPACITY; }
        else {
            for (var i=begin;i<end;i++) {
                let n=vec2u(tiles[i].vertices,tiles[i].faces);
                tiles[i].vertices=base.x;
                tiles[i].faces=base.y;
                base+=n;
            }
        }
    }
    return r;
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_extract_device(ctx:WorkgroupContext,@builtin(workgroup_id) group:vec3u) {
    let phase=broadcast_u32(job.phase,0u,ctx);
    let g=job.grid;
    var r=inspect(g);
    let count=select(0u,(r.samples+TILE-1u)/TILE,r.status==INDEXED);
    let tile=group.x;
    if phase==VALIDATE || phase==SCAN {
        if tile!=0u { return; }
        // Failed validation leaves all CHECK records intact. Reducing
        // them again preserves both the refusal and the total tie count.
        r=summarize(r,count,phase,ctx);
        if ctx.index==0u {
            sizes[0]=select(vec2u(),vec2u(r.vertices,r.faces),phase==SCAN && r.status==INDEXED);
            reports[0]=r;
        }
        return;
    }
    let first=tile*TILE;
    let end=select(0u,min(first+TILE,r.samples),tile<count);
    if phase==CHECK {
        var failed=NONE;
        var ties=0u;
        for (var i=first+ctx.index;i<end;i+=WORKGROUP_SIZE) {
            let p=coordinates(g,i);
            let x=values[address(g,p)];
            let status=check_node(g,p,x);
            if status!=0u { failed=min(failed,(i<<4u)|status); }
            ties+=u32(x==g.iso);
        }
        let bad=reduce_min_u32(failed,ctx);
        r.ties=reduce_sum_u32(ties,ctx);
        if bad!=NONE { r.status=bad&15u; r.first=bad>>4u; }
        if scratch_max_missing(ctx)!=0u { r.status=RESOURCE; }
        if ctx.index==0u && tile<count { tiles[tile]=r; }
    } else if phase==COUNT {
        let enabled=tile<count && reports[0].status==INDEXED;
        let width=(TILE+WORKGROUP_SIZE-1u)/WORKGROUP_SIZE;
        let begin=first+ctx.index*width;
        r=measure(g,&values,&offsets,0u,begin,begin+width,select(0u,end,enabled),r,ctx);
        if ctx.index==0u && enabled {
            r.ties=tiles[tile].ties;
            tiles[tile]=r;
        }
    } else if tile<count && reports[0].status==INDEXED && tiles[tile].cells!=0u {
        let base=vec2u(tiles[tile].vertices,tiles[tile].faces);
        for (var i=first+ctx.index;i<end;i+=WORKGROUP_SIZE) {
            if offsets[i].y==NONE { continue; }
            if phase==REBASE { offsets[i]+=base; }
            else if phase==EMIT { emit_cell(g,i,&values,&offsets,&points,&indices,0u,0u); }
        }
    }
}
