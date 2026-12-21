// Identity proof for skipping *only* unchanged self-contacts.
// One bit per original face in the first 4,096 rows of a pair. The GPU
// initializes workgroup storage to zero. Extra rows use the exact test.
import package::geom::source::{SourceTriangle,HIT};
import package::spatial::prepared::{Prepared,FaceFeatures,FEATURES,prepared_status};
import package::boolean::pair::certified;
import package::spatial::solid::SolidReport;
import package::boolean::corefine::RefinementReport;
import package::boolean::split_face::{Splits,corner_key};
import package::mesh::layout::{INVALID,attribute_rows_fit};

@group(0) @binding(4) var<storage,read> solids: array<SolidReport>;
@group(0) @binding(5) var<storage,read> sources: array<SourceTriangle>;
@group(0) @binding(6) var<storage,read> features: array<FaceFeatures>;
var<workgroup> mask: array<atomic<u32>,128>;

// The three tables must come from the very same immutable allocation.
// Invoke only after pair_current and face counts have been checked.
public fn record(r: RefinementReport, descs: Prepared, faces: Splits, id: u32) {
    if id >= 4096u { return; }
    let row = r.base+id;
    if (*faces)[row].vertices != 3u || (*faces)[row].count != 1u ||
        any((*faces)[row].pieces[0] != vec4u(0u,1u,2u,0u)) { return; }
    let side = u32(id >= r.faces_a);
    let slot = select(r.job.a,r.job.b,side != 0u);
    if slot >= arrayLength(&solids) || slot >= arrayLength(descs) { return; }
    let d = (*descs)[slot];
    let epoch = select(r.job.epoch_a,r.job.epoch_b,side != 0u);
    let local = id-select(0u,r.faces_a,side != 0u);
    if prepared_status(d,epoch,FEATURES,arrayLength(&sources),0u) != HIT ||
        !certified(d,solids[slot]) || local >= d.capture.faces ||
        !attribute_rows_fit(d.capture.base,d.capture.faces,arrayLength(&features)) { return; }
    let source = d.capture.base+local;
    let t = sources[source];
    if t.kind != HIT { return; }
    let v = features[source].vertices;
    let p = array(t.a,t.b,t.c);
    for (var k=0u; k<3u; k++) {
        let c = (*faces)[row].corners[k];
        let key = corner_key(c);
        if key[side] != v[k] || key[1u-side] != INVALID ||
            any(bitcast<vec3u>(p[k]) != bitcast<vec3u>(c.position)) { return; }
    }
    atomicOr(&mask[id/32u],1u << (id%32u));
}

public fn proven(id:u32) -> bool {
    if id >= 4096u { return false; }
    return (atomicLoad(&mask[id/32u]) & (1u << (id%32u))) != 0u;
}
