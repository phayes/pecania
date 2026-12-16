// Publish each result only after the GPU builder and full solid checks.
// For XOR, one invocation decides both slots before either can be used.
import super::selection::Selection;
import super::layout::{MeshWords,mesh_desc_checked_rows,set_mesh_shrink};
import super::build::{BuildReport,BUILD_OK,BUILD_FAN,BUILD_DUPLICATE,BUILD_REPEATED};
import super::solid::{Solids,SOLID,NO_CAPTURE,NO_FACES,NO_TOPOLOGY,OPEN,OVER_BUDGET,DEFECTS,WRONG_WINDING,UNKNOWN_WINDING};
import super::construction::{BooleanReport,Reports,XOR,INDEXED,VALID,RESOURCE,
    NON_MANIFOLD,NOT_SOLID,PEER_FAILED,WORK_LIMIT,STITCH_MISMATCH};

alias Builds = ptr<storage,array<BuildReport>,read>;
alias Output = ptr<storage,array<BooleanReport>,read_write>;

fn check(m: u32, mesh: MeshWords, prior: Reports, builds: Builds, solids: Solids) -> BooleanReport {
    var r: BooleanReport;
    r.status = RESOURCE;
    if m >= arrayLength(prior) { return r; }
    r = (*prior)[m];
    if r.status != INDEXED {
        if (r.status < 4u || r.status > WORK_LIMIT) && r.status != STITCH_MISMATCH { r.status = RESOURCE; }
        return r;
    }
    r.status = RESOURCE;
    let checked = mesh_desc_checked_rows(mesh,m);
    if m >= min(arrayLength(builds),arrayLength(solids)) || !checked.ok { return r; }
    let d = checked.desc;
    let b = (*builds)[m];
    let s = (*solids)[m];
    r.build = b.status;
    r.solid = s.status;
    if b.status != BUILD_OK {
        if b.status == BUILD_FAN || b.status == BUILD_DUPLICATE || b.status == BUILD_REPEATED {
            r.status = NON_MANIFOLD;
        }
        return r;
    }
    if d.face_count != r.faces || d.vertex_count != r.vertices ||
        d.revision != b.revision || b.vertices != r.vertices || b.faces != r.faces { return r; }
    if s.status == NO_TOPOLOGY || s.status == OPEN { r.status = NON_MANIFOLD; }
    else if s.status == OVER_BUDGET { r.status = WORK_LIMIT; }
    else if s.status == DEFECTS || s.status == WRONG_WINDING || s.status == UNKNOWN_WINDING {
        r.status = NOT_SOLID;
    } else if s.status == select(SOLID,NO_FACES,r.faces == 0u) && s.epoch != 0u && s.faces == r.faces {
        r.epoch = s.epoch;
        r.status = VALID;
    }
    return r;
}

fn finish(m: u32, mesh: MeshWords, r: BooleanReport, output: Output) {
    var result = r;
    // The historical bench_links experiment measures diagnostics only.
    // Preserve the topology and solid diagnostics, then retire every slot.
    @if(bench_links)
    if result.status == VALID { result.status = INDEXED; }
    if result.status != VALID {
        result.epoch = 0u;
        let checked = mesh_desc_checked_rows(mesh,m);
        if checked.ok { set_mesh_shrink(mesh,m,vec3u(),checked.desc.revision+1u); }
    }
    if m < arrayLength(output) { (*output)[m] = result; }
}

fn guarded(m: u32, options: Selection, fits: bool, mesh: MeshWords, prior: Reports,
           builds: Builds, solids: Solids) -> BooleanReport {
    var r = check(m,mesh,prior,builds,solids);
    if r.operation != options.operation || r.capacity != options.capacity {
        r = BooleanReport();
        r.operation = options.operation;
        r.capacity = options.capacity;
        r.status = RESOURCE;
    }
    // Publication of indexed positions requires both XOR slots.
    // Preserve the more specific refusal for the otherwise complete
    // half when its peer never reached INDEXED.
    if r.operation == XOR && r.status == RESOURCE && r.build == BUILD_OK &&
        r.solid == NO_CAPTURE && (m ^ 1u) < arrayLength(prior) &&
        (*prior)[m ^ 1u].status != INDEXED {
        r.status = PEER_FAILED;
    }
    if !fits { r.status = RESOURCE; }
    return r;
}

public fn certify(job: u32, options: Selection, mesh: MeshWords, prior: Reports, builds: Builds,
                   solids: Solids, output: Output) {
    let op = options.operation;
    let first = select(job,2u*job,op == XOR);
    let size = select(1u,2u,op == XOR);
    let fits = first <= arrayLength(output) && size <= arrayLength(output)-first;
    var a = guarded(first,options,fits,mesh,prior,builds,solids);
    if op == XOR {
        var b = guarded(first+1u,options,fits,mesh,prior,builds,solids);
        if b.form != a.form && a.status == VALID && b.status == VALID { b.status = RESOURCE; }
        if a.status != VALID || b.status != VALID {
            if a.status == VALID { a.status = PEER_FAILED; a.epoch = 0u; }
            if b.status == VALID { b.status = PEER_FAILED; b.epoch = 0u; }
        }
        finish(first+1u,mesh,b,output);
    }
    finish(first,mesh,a,output);
}
