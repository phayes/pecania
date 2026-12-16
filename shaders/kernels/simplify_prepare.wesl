// Before copying topology, preserve the previous output revision and
// stage current face rows. The host checks allocation sizes and aliasing.
// Link with mesh_read_only. One linear workgroup per mesh.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import super::super::workgroup::layout::{mesh_desc_checked_rows, INVALID, face_rows_fit};
import super::super::workgroup::positions::{positions_ready, VertexReport};
import super::super::workgroup::simplify::{Face, Job, STALE, simplification, concurrent};

struct Request {
    goal: u32,
    limit: u32,
    weight: f32,
    base: u32,
    words: u32,
    has_faces: u32,
}

@group(0) @binding(0) var<storage,read> source: array<u32>;
@group(0) @binding(1) var<storage,read> previous: array<u32>;
@group(0) @binding(2) var<storage,read> stamps: array<VertexReport>;
@group(0) @binding(3) var<storage,read> input_faces: array<Face>;
@group(0) @binding(4) var<storage,read_write> faces: array<Face>;
@group(0) @binding(5) var<storage,read> requests: array<Request>;
@group(0) @binding(6) var<storage,read_write> jobs: array<Job>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepare(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let r = requests[m];
    let checked = mesh_desc_checked_rows(&source, m);
    let d = checked.desc;
    let ready = checked.ok && positions_ready(d, stamps[m])
        && face_rows_fit(d, arrayLength(&faces))
        && (r.has_faces == 0u || face_rows_fit(d, arrayLength(&input_faces)));
    if ready {
        for (var f = ctx.index; f < d.face_count; f += WORKGROUP_SIZE) {
            let row = d.face_base + f;
            var value: Face;
            value.original = f;
            if r.has_faces != 0u { value = input_faces[row]; }
            faces[row] = value;
        }
    }
    if ctx.index == 0u {
        // The previous job remembers the last revision even if a caller
        // cleared the output topology. Also honor intervening edits.
        let old = max(mesh_desc_checked_rows(&previous, m).desc.revision, jobs[m].revision);
        let revision = min(old, INVALID - 1u) + 1u;
        var job = concurrent(simplification(r.goal, r.limit, r.weight, revision), r.base, r.words, INVALID);
        job.faces = d.face_count;
        if !ready || revision == INVALID { job.status = STALE; }
        jobs[m] = job;
    }
}
