//! Combine two fields at the nodes of a common grid. Only the combined values
//! are stored. A refusal invalidates the job before extraction.
import workgroup::context::{WORKGROUP_SIZE,WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::{reduce_min_u32,reduce_sum_u32};
import nibe_gpu::sdf::primitives::sdf_sphere;
import nibe_gpu::sdf::operators::{sdf_smooth_union,sdf_smooth_intersection,sdf_smooth_subtraction};
import package::field::grid::{Grid,Values,supported,valid_grid,check_node,location,coordinates,address,CLIPPED};
import package::boolean::construction::{UNION,INTERSECTION,DIFFERENCE,REVERSE_DIFFERENCE,XOR};
import package::spatial::prepared::{Prepared,Nodes};
import package::geom::source::Surface;
import package::spatial::solid::Solids;
import package::spatial::signed_distance::{signed_distance,DistanceJob,BOUNDARY};

public const SPHERE=1u;
public const SAMPLED=2u;
public const MESH=3u;

public const READY=1u;
public const DOMAIN=2u;
public const BAD_SOURCE=3u;
public const BAD_WIDTH=4u;
public const CONTACT=5u;
public const NO_VALUE=6u;
public const TRUNCATED=7u;
public const RESOURCE=8u;

public struct Operand {
    kind: u32,
    mesh: u32,
    epoch: u32,
    unused: u32,
    sphere: vec4f,
    grid: Grid,
}

public struct BlendJob {
    domain: Grid,
    a: Operand,
    b: Operand,
    operation: u32,
    width: f32,
    tests: u32,
    visits: u32,
}

public struct BlendReport {
    status: u32,
    generation: u32,
    samples: u32,
    queries: u32,
    first: u32,
    reason: u32,
    inside: u32,
    zeros: u32,
}

private fn valid_width(w: f32) -> bool {
    return supported(w) && (w==0.0 || w>=(1.0/1073741824.0));
}

fn either(a: f32,b: f32,w: f32) -> f32 {
    if w==0.0 { return min(a,b); }
    return sdf_smooth_union(a,b,w);
}
fn difference(a: f32,b: f32,w: f32) -> f32 {
    if w==0.0 { return max(a,-b); }
    return sdf_smooth_subtraction(a,b,w);
}

// Supply a valid operation, supported finite residuals at the same
// point, and a length passing valid_width. Test the output range too.
private fn combine(a: f32,b: f32,op: u32,w: f32) -> f32 {
    if op==UNION { return either(a,b,w); }
    if op==INTERSECTION {
        if w==0.0 { return max(a,b); }
        return sdf_smooth_intersection(a,b,w);
    }
    if op==DIFFERENCE { return difference(a,b,w); }
    if op==REVERSE_DIFFERENCE { return difference(b,a,w); }
    return either(difference(a,b,w),difference(b,a,w),w);
}

fn matching(source: Operand,domain: Grid,n: u32) -> bool {
    if source.kind==SPHERE {
        let s=source.sphere;
        return supported(s.x) && supported(s.y) && supported(s.z) && supported(s.w) && s.w>=(1.0/1073741824.0);
    }
    if source.kind==MESH { return source.epoch!=0u; }
    let g=source.grid;
    return source.kind==SAMPLED && valid_grid(g,n) && all(g.size==domain.size) &&
        g.step==domain.step && all(g.origin==domain.origin) && g.padding==domain.padding;
}

// Conservative refusal around an analytic contact. This filter
// does not change the sampled values, widths or the hard predicates.
fn singular(job: BlendJob) -> bool {
    if job.a.kind!=SPHERE || job.b.kind!=SPHERE { return false; }
    let a=job.a.sphere;
    let b=job.b.sphere;
    let span=distance(a.xyz,b.xyz);
    let sum=a.w+b.w;
    let gap=abs(a.w-b.w);
    let guard=(1.0/524288.0)*max(max(span,sum),job.width);
    // Around a transverse crossing the smooth XOR reduces to a*b/w.
    // Smoothing the two differences leaves the same zero-set crossing.
    if job.operation==XOR {
        return !all(a==b) && span>=gap-guard && span<=sum+guard;
    }
    if job.width==0.0 {
        if all(a==b) { return false; }
        if abs(span-sum)<=guard { return true; }
        if job.operation==UNION || job.operation==INTERSECTION { return false; }
        return abs(span-gap)<=guard;
    }
    if job.operation==UNION { return abs(span-sum-job.width*0.5)<=guard; }
    if job.operation==INTERSECTION { return abs(span-sum+job.width*0.5)<=guard; }
    // In smooth subtraction a stationary zero can occur when the two
    // distances are -w/4 and w/4 and the radial gradients agree.
    let keep=select(a.w,b.w,job.operation==REVERSE_DIFFERENCE);
    let cut=select(b.w,a.w,job.operation==REVERSE_DIFFERENCE);
    return keep>=job.width*0.25-guard && abs(span-abs(keep-cut-job.width*0.5))<=guard;
}

struct Sample {
    value: f32,
    error: u32,
}
fn evaluate(o: Operand,p: vec3u,x: vec3f,input: Values,descs: Prepared,
            triangles: Surface,nodes: Nodes,solids: Solids,tests: u32,visits: u32) -> Sample {
    if o.kind==SPHERE { return Sample(sdf_sphere(x-o.sphere.xyz,o.sphere.w),0u); }
    if o.kind==SAMPLED {
        let value=(*input)[address(o.grid,p)];
        if check_node(o.grid,p,value)!=0u { return Sample(0.0,10u); }
        return Sample(value-o.grid.iso,0u);
    }
    let hit=signed_distance(descs,triangles,nodes,solids,DistanceJob(x,o.mesh,o.epoch,0.0),tests,visits);
    if hit.status==0u || hit.status>BOUNDARY { return Sample(0.0,max(hit.status,1u)); }
    return Sample(hit.distance,0u);
}

/// Even a partial last slot must not retain a previous grid on failure.
/// The first descriptor fixes the stride across all slots.
public fn invalidate(m: u32,jobs: ptr<storage,array<BlendJob>,read>,
                     result: ptr<storage,array<f32>,read_write>) {
    if arrayLength(jobs)==0u || arrayLength(result)==0u { return; }
    let slots=(*jobs)[0].domain.slots;
    if slots>0u && m<=(arrayLength(result)-1u)/slots {
        (*result)[m*slots]=2147483648.0;
    }
}

public fn compose(m: u32,jobs: ptr<storage,array<BlendJob>,read>,input: Values,
        descs: Prepared,triangles: Surface,nodes: Nodes,solids: Solids,
        result: ptr<storage,array<f32>,read_write>,ctx: WorkgroupContext) -> BlendReport {
    var r=BlendReport(RESOURCE,0u,0u,0u,0xffffffffu,0u,0u,0u);
    var job: BlendJob;
    var start=0u;
    if m<arrayLength(jobs) {
        job=(*jobs)[m];
        let g=job.domain;
        r.generation=g.generation;
        let slots=(*jobs)[0].domain.slots;
        if slots>0u && m<arrayLength(result)/slots {
            start=m*slots;
            r.status=DOMAIN;
            if g.slots==slots && g.offset==start && g.iso==0.0 && valid_grid(g,arrayLength(result)) &&
               g.row==g.size.x && g.layer==g.size.x*g.size.y && g.size.x*g.size.y*g.size.z<=slots {
                r.status=BAD_SOURCE;
                if job.operation>=UNION && job.operation<=XOR &&
                    matching(job.a,g,arrayLength(input)) && matching(job.b,g,arrayLength(input)) {
                    r.status=BAD_WIDTH;
                    if valid_width(job.width) {
                        r.status=CONTACT;
                        if !singular(job) {
                            r.status=READY;
                            r.samples=g.size.x*g.size.y*g.size.z;
                        }
                    }
                }
            }
        }
    }
    var first=0xffffffffu;
    var queries=0u;
    var interior=0u;
    var ties=0u;
    for (var i=ctx.index;i<r.samples;i+=WORKGROUP_SIZE) {
        let p=coordinates(job.domain,i);
        let x=location(job.domain,p);
        var error=0u;
        var value=0.0;
        if check_node(job.domain,p,1.0)!=0u { error=11u; }
        else {
            let a=evaluate(job.a,p,x,input,descs,triangles,nodes,solids,job.tests,job.visits);
            let b=evaluate(job.b,p,x,input,descs,triangles,nodes,solids,job.tests,job.visits);
            queries+=u32(job.a.kind==MESH)+u32(job.b.kind==MESH);
            if a.error!=0u { error=a.error; }
            else if b.error!=0u { error=16u+b.error; }
            else if !supported(a.value) || !supported(b.value) { error=12u; }
            else {
                value=combine(a.value,b.value,job.operation,job.width);
                let checked=check_node(job.domain,p,value);
                if checked!=0u { error=select(12u,13u,checked==CLIPPED); }
            }
        }
        if error!=0u { first=min(first,(i<<5u)|error); }
        interior+=u32(value<0.0);
        ties+=u32(value==0.0);
        (*result)[start+i]=value;
    }
    storageBarrier();
    r.queries=reduce_sum_u32(queries,ctx);
    r.inside=reduce_sum_u32(interior,ctx);
    r.zeros=reduce_sum_u32(ties,ctx);
    let bad=reduce_min_u32(first,ctx);
    let missing=scratch_max_missing(ctx);
    if missing!=0u { r.status=RESOURCE; r.inside=0u; r.zeros=0u; r.queries=0u; }
    else if bad!=0xffffffffu {
        r.first=bad>>5u;
        r.reason=bad&31u;
        r.status=select(NO_VALUE,TRUNCATED,r.reason==13u);
    }
    // Extraction checks every sample before building cells.
    if ctx.index==0u && r.status!=READY { invalidate(m,jobs,result); }
    return r;
}
