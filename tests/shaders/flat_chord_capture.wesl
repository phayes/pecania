// Capture the actual chord sequence during the ordinary locked split.
@if(bench_chord_capture)
import pecania::workgroup::chord_probe::{capture_slot,captures};
@if(bench_repair_capture)
import pecania::workgroup::repair_probe::{capture_slot,captures};
import pecania::workgroup::projection::SourceTriangle;
import pecania::workgroup::prepared::FaceFeatures;
import pecania::workgroup::intersection::TriangleCut;
import pecania::workgroup::pair::PairReport;
import pecania::workgroup::split_face::{split_face,SPLIT_OK,FaceSplit};

@group(0) @binding(1) var<storage,read> requested: array<vec4u>;
@group(0) @binding(2) var<storage,read> sources: array<SourceTriangle>;
@group(0) @binding(3) var<storage,read> features: array<FaceFeatures>;
@group(0) @binding(4) var<storage,read> reports: array<PairReport>;
@group(0) @binding(5) var<storage,read> pairs: array<vec2u>;
@group(0) @binding(6) var<storage,read> cuts: array<TriangleCut>;

@group(0) @binding(7) var<storage,read> reference: array<FaceSplit>;

@compute @workgroup_size(256)
fn capture(@builtin(local_invocation_index) i: u32) {
    if i >= min(arrayLength(&requested),arrayLength(&captures)) { return; }
    let r = requested[i];
    capture_slot = i;
    captures[i].pieces = 0u;
    captures[i].n = 0u;
    captures[i].count = 0u;
    let f = split_face(r.x,r.y,sources[r.z],features[r.z],reports[0],&pairs,&cuts);
    @if(bench_repair_capture) {
        // An unchanged row had no repair trace. Check it against the
        // same production piece IDs before accepting that absence.
        let pieces=captures[i].pieces;
        captures[i].pieces=0u;
        if pieces==0u { captures[i].n=f.vertices; }
        else if pieces!=f.count { return; }
    }
    if f.status != SPLIT_OK || f.vertices != captures[i].n || r.w >= arrayLength(&reference) { return; }
    if f.count != reference[r.w].count || f.vertices != reference[r.w].vertices { return; }
    for (var j=0u;j<f.count;j++) {
        if any(f.pieces[j] != reference[r.w].pieces[j]) { return; }
    }
    captures[i].pieces = f.count;
}
