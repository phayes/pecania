// Transfer per-corner texture coordinates and face material IDs.
// One workgroup per output slot. Use the original immutable pair,
// the matching source attributes, and a freshly validated Boolean.
import pecania::workgroup::prepared::PreparedDesc;
import pecania::workgroup::pair::pair_current;
import pecania::workgroup::construction::{BooleanReport, VALID};
import pecania::workgroup::boolean::corner;
import pecania::workgroup::fragment::piece_face;
import pecania::workgroup::split_face::FaceSplit;
import pecania::workgroup::layout::attribute_rows_fit;

struct Style {
    uv: array<vec2f,3>,
    material: u32,
    reserved: u32,
}

@group(0) @binding(0) var<storage,read> sources: array<PreparedDesc>;
@group(0) @binding(1) var<storage,read> reports: array<BooleanReport>;
@group(0) @binding(2) var<storage,read> origins: array<u32>;
@group(0) @binding(3) var<storage,read> pieces: array<FaceSplit>;
@group(0) @binding(4) var<storage,read> original: array<Style>;
@group(0) @binding(5) var<storage,read_write> styles: array<Style>;

@compute @workgroup_size(64)
fn transfer(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    if group.x >= arrayLength(&reports) { return; }
    let r = reports[group.x];
    let first = group.x*r.capacity;
    if r.status != VALID || !pair_current(r.job,&sources) ||
        !attribute_rows_fit(first,r.faces,min(arrayLength(&styles),arrayLength(&origins))) ||
        !attribute_rows_fit(r.source_base,r.faces_a+r.faces_b,arrayLength(&pieces)) { return; }
    let a = sources[r.job.a].capture;
    let b = sources[r.job.b].capture;
    if !attribute_rows_fit(a.base,r.faces_a,arrayLength(&original)) ||
        !attribute_rows_fit(b.base,r.faces_b,arrayLength(&original)) { return; }

    for (var i = lane; i < r.faces; i += 64u) {
        let id = origins[first+i];
        let face = piece_face(id);
        let row = select(a.base+face,b.base+(face-r.faces_a),face >= r.faces_a);
        let s = original[row];
        var out: Style;
        out.material = s.material;
        for (var k = 0u; k < 3u; k++) {
            // The third and second corners swap on a reversed piece.
            let w = corner(&pieces,r.source_base,id,k).weights;
            out.uv[k] = w.x*s.uv[0] + w.y*s.uv[1] + w.z*s.uv[2];
        }
        styles[first+i] = out;
    }
}
