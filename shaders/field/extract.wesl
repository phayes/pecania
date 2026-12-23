//! Turn a sampled grid into indexed triangles in one workgroup. A crossing
//! along a positive grid direction belongs to the node at its lower end.
//! Compact by lane, then emit after all the owners' offsets are visible.
import workgroup::context::{WORKGROUP_SIZE,WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::{reduce_min_u32,reduce_sum_u32};
import nibe_gpu::collectives::scan::inclusive_scan_sum_total;
import package::field::contours::{Cell,Contours,contours,corner,low,NETS,CUBES,DUAL};
import package::field::dual::dual_vertex;
import package::field::grid::{Grid,Grids,Values,FieldReport,valid_grid,check_node,coordinates,location,address,
    RESOURCE,INVALID_GRID,CAPACITY,INDEXED};

private alias Offsets = ptr<storage,array<vec2u>,read_write>;
alias Points = ptr<storage,array<vec4f>,read_write>;
alias Indices = ptr<storage,array<u32>,read_write>;
alias Sizes = ptr<storage,array<vec2u>,read_write>;

const MASK = 0x00ffffffu;
const EMPTY = 0xffffffffu;

private fn linear(g: Grid, p: vec3u) -> u32 {
    return p.x+g.size.x*(p.y+g.size.y*p.z);
}

private fn cell(g: Grid, p: vec3u, values: Values) -> Cell {
    var c: Cell;
    for (var i=0u;i<8u;i++) {
        c.values[i]=(*values)[address(g,p+corner(i))]-g.iso;
    }
    return c;
}

fn crossings(c: Contours) -> u32 {
    return (c.edges&1u)|((c.edges>>3u)&2u)|((c.edges>>6u)&4u);
}

fn point(g: Grid,p: vec3u,values: Values,e: u32) -> vec3f {
    let start = p+corner(low(e));
    let axis = e/4u;
    var end = start;
    end[axis]++;
    let a = (*values)[address(g,start)]-g.iso;
    let b = (*values)[address(g,end)]-g.iso;
    let t = clamp(a/(a-b),0.0009765625,0.9990234375);
    var q = location(g,start);
    q[axis] += g.step*t;
    return q;
}

fn center(g: Grid,p: vec3u,values: Values,edges: u32) -> vec3f {
    var total = vec3f();
    var rest = edges;
    let start = location(g,p);
    while rest!=0u {
        let e = firstTrailingBit(rest);
        total += point(g,p,values,e)-start;
        rest &= rest-1u;
    }
    return start+total/f32(countOneBits(edges));
}

fn triangle(indices: Indices,index: u32,t: vec3u) {
    (*indices)[3u*index]=t.x;
    (*indices)[3u*index+1u]=t.y;
    (*indices)[3u*index+2u]=t.z;
}

fn nets(g: Grid, p: vec3u, f: Cell, c: Contours, values: Values, offsets: Offsets,
        points: Points, indices: Indices, base: u32, start: u32) {
    let here = (*offsets)[start+linear(g,p)];
    let a = here.x&MASK;
    if g.method==DUAL {
        let v=dual_vertex(f,c.edges);
        (*points)[base+a]=vec4f(location(g,p)+g.step*v,1.0);
    } else {
        (*points)[base+a]=vec4f(center(g,p,values,c.edges),1.0);
    }
    var face = base+here.y;
    for (var k=0u;k<3u;k++) {
        if (c.edges&(1u<<(4u*k)))==0u { continue; }
        let u = corner(1u<<((k+1u)%3u));
        let v = corner(1u<<((k+2u)%3u));
        let b = (*offsets)[start+linear(g,p-u)].x&MASK;
        let d = (*offsets)[start+linear(g,p-v)].x&MASK;
        let mid = (*offsets)[start+linear(g,p-u-v)].x&MASK;
        // Fixed diagonal from the upper to the lower cell.
        let inside = (*values)[address(g,p)]-g.iso<0.0;
        triangle(indices,face,vec3u(a,select(d,b,inside),mid));
        triangle(indices,face+1u,vec3u(a,mid,select(b,d,inside)));
        face+=2u;
    }
}

fn cubes(g: Grid,p: vec3u,c: Contours,values: Values,offsets: Offsets,
         points: Points,indices: Indices,base: u32,start: u32) {
    let here = (*offsets)[start+linear(g,p)];
    var vertex = here.x&MASK;
    var face = base+here.y;
    var ids: array<u32,12>;
    for (var e=0u;e<12u;e++) {
        if (c.edges&(1u<<e))==0u { continue; }
        let owner = (*offsets)[start+linear(g,p+corner(low(e)))].x;
        ids[e] = (owner&MASK)+countOneBits((owner>>24u)&((1u<<(e/4u))-1u));
        if low(e)==0u {
            (*points)[base+vertex] = vec4f(point(g,p,values,e),1.0);
            vertex++;
        }
    }
    var rest = c.edges;
    for (var ring=0u;ring<4u;ring++) {
        if rest==0u { break; }
        let first = firstTrailingBit(rest);
        let second = c.next[first];
        let third = c.next[second];
        let three = c.next[third]==first;
        if three && !c.tunnel {
            triangle(indices,face,vec3u(ids[first],ids[second],ids[third]));
            face++;
            rest &= ~((1u<<first)|(1u<<second)|(1u<<third));
            continue;
        }
        var mask = 0u;
        var a = first;
        for (var j=0u;j<12u;j++) {
            let b = c.next[a];
            var apex = vertex;
            if c.tunnel {
                // Bridge each edge to the opposite loop's vertex
                // on the remaining axis (triangular antiprism).
                apex = ids[c.next[b]^3u];
            }
            triangle(indices,face,vec3u(ids[a],ids[b],apex));
            face++;
            mask |= 1u<<a;
            a=b;
            if a==first { break; }
        }
        if !c.tunnel {
            (*points)[base+vertex] = vec4f(center(g,p,values,mask),1.0);
            vertex++;
        }
        rest &= ~mask;
    }
}

/// Assign compact tile-local offsets in logical sample order. Each lane
/// owns [begin,stop) and all lanes agree on the tile's exclusive end n.
public fn measure(g:Grid,values:Values,offsets:Offsets,start:u32,
        begin:u32,stop:u32,n:u32,prior:FieldReport,ctx:WorkgroupContext)->FieldReport {
    var r=prior;
    var nv=0u;
    var nf=0u;
    var active_cells=0u;
    var sheets=0u;
    var tunnels=0u;
    var failure=EMPTY;
    for (var i=begin;i<min(stop,n);i++) {
        // Inactive rows have no owner. The device-wide passes can skip
        // them even with dirty offsets from an earlier extraction.
        (*offsets)[start+i]=vec2u(EMPTY);
        let p=coordinates(g,i);
        if any(p+vec3u(1u)>=g.size) { continue; }
        let c=contours(cell(g,p,values),g.method);
        if c.status!=0u { failure=min(failure,(i<<4u)|c.status); }
        if c.edges==0u && c.status==0u { continue; }
        active_cells++;
        sheets+=u32(c.loops>1u);
        tunnels+=u32(c.tunnel);
        if c.status!=0u { continue; }
        let owned=crossings(c);
        (*offsets)[start+i]=vec2u(nv|(owned<<24u),nf);
        if g.method==CUBES {
            nv+=countOneBits(owned)+c.centers;
            nf+=c.triangles;
        } else {
            nv++;
            nf+=countOneBits(owned)*2u;
        }
    }
    r.cells=reduce_sum_u32(active_cells,ctx);
    r.sheets=reduce_sum_u32(sheets,ctx);
    r.tunnels=reduce_sum_u32(tunnels,ctx);
    let failed=reduce_min_u32(failure,ctx);
    let vertices=inclusive_scan_sum_total(nv,ctx);
    let faces=inclusive_scan_sum_total(nf,ctx);
    let missing=scratch_max_missing(ctx);
    if failed!=EMPTY {
        r.status=failed&15u;
        r.first=failed>>4u;
    }
    if missing!=0u { r.status=RESOURCE; r.first=EMPTY; }
    if r.status==INDEXED {
        r.faces=faces.total;
        r.vertices=vertices.total;
        let prefix=vec2u(vertices.through-nv,faces.through-nf);
        for (var i=begin;i<min(stop,n);i++) {
            if (*offsets)[start+i].y!=EMPTY { (*offsets)[start+i]+=prefix; }
        }
    }
    return r;
}

/// All owner offsets must be global within this grid and visible to the caller.
public fn emit_cell(g:Grid,i:u32,values:Values,offsets:Offsets,points:Points,
        indices:Indices,base:u32,start:u32) {
    let p=coordinates(g,i);
    if any(p+vec3u(1u)>=g.size) { return; }
    let f=cell(g,p,values);
    let c=contours(f,g.method);
    if c.edges==0u { return; }
    if g.method==CUBES { cubes(g,p,c,values,offsets,points,indices,base,start); }
    else { nets(g,p,f,c,values,offsets,points,indices,base,start); }
}

/// Inputs must remain immutable through the dispatch. Slots and capacity
/// are common strides in a batch. The builder takes local indices.
public fn extract(m: u32,jobs: Grids,values: Values,offsets: Offsets,
        points: Points,indices: Indices,sizes: Sizes,ctx: WorkgroupContext) -> FieldReport {
    var g: Grid;
    var r: FieldReport;
    r.first=EMPTY;
    r.status=RESOURCE;
    var n=0u;
    if m<arrayLength(jobs) {
        g=(*jobs)[m];
        r.generation=g.generation;
        r.method=g.method;
        r.capacity=g.capacity;
        if m<arrayLength(sizes) && g.capacity==(*jobs)[0].capacity && g.slots==(*jobs)[0].slots &&
           g.capacity>0u && g.capacity<=65536u && g.slots>0u &&
           m<arrayLength(offsets)/g.slots && m<arrayLength(points)/g.capacity &&
           m<arrayLength(indices)/(3u*g.capacity) {
            r.status=INVALID_GRID;
            if (g.method==CUBES || g.method==NETS || g.method==DUAL) && valid_grid(g,arrayLength(values)) {
                r.samples=g.size.x*g.size.y*g.size.z;
                r.status=RESOURCE;
                if r.samples<=g.slots {
                    n=r.samples;
                    r.status=INDEXED;
                }
            }
        }
    }
    let start=m*g.slots;
    let base=m*g.capacity;
    var failure=EMPTY;
    var ties=0u;
    for (var i=ctx.index;i<n;i+=WORKGROUP_SIZE) {
        let p=coordinates(g,i);
        let x=(*values)[address(g,p)];
        let status=check_node(g,p,x);
        if status!=0u { failure=min(failure,(i<<4u)|status); }
        ties+=u32(x==g.iso);
    }
    r.ties=reduce_sum_u32(ties,ctx);
    let bad=reduce_min_u32(failure,ctx);
    if bad!=EMPTY {
        r.status=bad&15u;
        r.first=bad>>4u;
        n=0u;
    }
    // Keep neighboring cells together in the emitted face order.
    // The certification BVH groups consecutive faces in this order.
    let chunk=(n+WORKGROUP_SIZE-1u)/WORKGROUP_SIZE;
    let begin=chunk*ctx.index;
    let stop=begin+chunk;
    r=measure(g,values,offsets,start,begin,stop,n,r,ctx);
    var count=vec2u();
    if r.status==INDEXED {
        if max(r.faces,r.vertices)>r.capacity { r.status=CAPACITY; }
        else { count=vec2u(r.vertices,r.faces); }
    }
    if ctx.index==0u && m<arrayLength(sizes) { (*sizes)[m]=count; }
    if r.status!=INDEXED { n=0u; }
    storageBarrier();
    for (var i=begin;i<min(stop,n);i++) {
        if (*offsets)[start+i].y!=EMPTY { emit_cell(g,i,values,offsets,points,indices,base,start); }
    }
    return r;
}
