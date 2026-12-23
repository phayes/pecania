//! Fill small gaps in a binary grid by closing with a ball of integer radius.

// Each transform is truncated just above the squared radius, so six
// bounded line scans replace enumeration of the full ball at every grid node.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::reduce_min_u32;
import package::field::grid::{Grid, Grids, Values, valid_grid, check_node, coordinates, address};

public const READY=1u;
public const INVALID_GRID=2u;
public const BAD_RADIUS=3u;
public const BAD_SAMPLE=4u;
public const CLIPPED=5u;
public const RESOURCE=6u;

public struct ClosingReport {
    status: u32,
    generation: u32,
    samples: u32,
    first: u32,
}

private alias Workspace=ptr<storage,array<f32>,read_write>;
public fn invalidate(m: u32, jobs: Grids, output: Workspace) {
    if arrayLength(jobs)==0u || arrayLength(output)==0u { return; }
    let stride=(*jobs)[0].slots;
    if stride>0u && m<=(arrayLength(output)-1u)/stride {
        (*output)[m*stride]=2147483648.0;
    }
}

fn line_scan(a: Workspace,b: Workspace,start: u32,n: u32,
        stride: u32,length: u32,radius: u32,lane: u32) {
    storageBarrier();
    for (var i=lane;i<n;i+=WORKGROUP_SIZE) {
        let pos=(i/stride)%length;
        let index=start+i;
        var best=(*a)[index];
        for (var j=1u;j<=radius;j++) {
            let add=f32(j*j);
            if add>=best { break; }
            if pos>=j { best=min(best,(*a)[index-j*stride]+add); }
            if pos+j<length { best=min(best,(*a)[index+j*stride]+add); }
        }
        (*b)[index]=best;
    }
}

fn transform(a: Workspace,b: Workspace,start: u32,n: u32,size: vec3u,radius: u32,lane: u32) {
    line_scan(a,b,start,n,1u,size.x,radius,lane);
    line_scan(b,a,start,n,size.x,size.y,radius,lane);
    line_scan(a,b,start,n,size.x*size.y,size.z,radius,lane);
    storageBarrier();
}

/// The jobs are input Grids. capacity is the squared radius threshold
/// in cell units. slots is the common output and workspace stride.
public fn close_grid(m: u32,jobs: Grids,input: Values,output: Workspace,temp: Workspace,
        ctx: WorkgroupContext) -> ClosingReport {
    var r=ClosingReport(RESOURCE,0u,0u,0xffffffffu);
    var g: Grid;
    var start=0u;
    var extent=0u;
    if m<arrayLength(jobs) {
        g=(*jobs)[m];
        r.generation=g.generation;
        let stride=(*jobs)[0].slots;
        if stride>0u && m<min(arrayLength(output),arrayLength(temp))/stride {
            start=m*stride;
            r.status=INVALID_GRID;
            if stride==g.slots && valid_grid(g,arrayLength(input)) && g.size.x*g.size.y*g.size.z<=stride {
                r.status=BAD_RADIUS;
                if g.capacity<=256u {
                    r.status=READY;
                    r.samples=g.size.x*g.size.y*g.size.z;
                    for (var j=1u;j*j<=g.capacity;j++) { extent=j; }
                }
            }
        }
    }
    let limit=f32(g.capacity);
    let inf=limit+1.0;
    var first=0xffffffffu;
    for (var i=ctx.index;i<r.samples;i+=WORKGROUP_SIZE) {
        let p=coordinates(g,i);
        let x=(*input)[address(g,p)];
        let checked=check_node(g,p,x);
        let inside=x<g.iso;
        // Keep one dry layer outside even the full dilation.
        if checked!=0u {
            first=min(first,(i<<3u)|select(checked+2u,INVALID_GRID,checked==1u));
        } else if inside && any(min(p,g.size-vec3u(1u)-p)<=vec3u(extent)) {
            first=min(first,(i<<3u)|CLIPPED);
        }
        (*output)[start+i]=select(x,select(inf,0.0,inside),extent>0u);
    }
    let bad=reduce_min_u32(first,ctx);
    let missing=scratch_max_missing(ctx);
    if missing!=0u { r.status=RESOURCE; }
    else if bad!=0xffffffffu {
        r.first=bad>>3u;
        r.status=bad&7u;
    }
    // Uniform barriers even for failed and identity jobs.
    let n=select(0u,r.samples,r.status==READY && extent>0u);
    transform(output,temp,start,n,g.size,extent,ctx.index);
    for (var i=ctx.index;i<n;i+=WORKGROUP_SIZE) {
        let dilated=(*temp)[start+i]<=limit;
        (*temp)[start+i]=select(0.0,inf,dilated);
    }
    transform(temp,output,start,n,g.size,extent,ctx.index);
    for (var i=ctx.index;i<n;i+=WORKGROUP_SIZE) {
        let closed=(*output)[start+i]>limit;
        (*output)[start+i]=select(0.5,-0.5,closed)*g.step;
    }
    if ctx.index==0u && r.status!=READY { invalidate(m,jobs,output); }
    return r;
}
