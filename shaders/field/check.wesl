//! Check the extracted triangles against the mesh build and solid checks
//! before publication.
import package::mesh::layout::{MeshWords,mesh_desc_checked_rows,set_mesh_shrink};
import package::mesh::build::{BuildReport,BUILD_OK};
import package::spatial::prepared::Prepared;
import package::spatial::solid::{Solids,solid_matches,NO_FACES};
import package::field::grid::{FieldReport,INDEXED,RESOURCE,BUILD_FAILED,NOT_SOLID,VALID};

public fn check_field(m: u32,mesh: MeshWords,prior: ptr<storage,array<FieldReport>,read>,
                      builds: ptr<storage,array<BuildReport>,read>,solids: Solids,captures: Prepared,
                      output: ptr<storage,array<FieldReport>,read_write>) {
    let checked=mesh_desc_checked_rows(mesh,m);
    var r: FieldReport;
    r.status=RESOURCE;
    r.first=0xffffffffu;
    if m<arrayLength(prior) {
        r=(*prior)[m];
        if !checked.ok || m>=arrayLength(output) { r.status=RESOURCE; r.faces=0u; r.vertices=0u; }
        else if r.status==INDEXED && m<arrayLength(captures) && m<min(arrayLength(builds),arrayLength(solids)) {
            let d=checked.desc;
            let b=(*builds)[m];
            let s=(*solids)[m];
            let capture=(*captures)[m];
            r.build=b.status;
            r.solid=s.status;
            r.status=BUILD_FAILED;
            if b.status==BUILD_OK && r.faces==b.faces && r.vertices==b.vertices &&
               r.faces==d.face_count && r.vertices==d.vertex_count && d.revision==b.revision {
                r.status=NOT_SOLID;
                if capture.capture.source.revision==b.revision && capture.capture.source.vertices==b.vertices &&
                   capture.epoch==s.epoch && s.epoch!=0u && s.faces==r.faces && capture.capture.faces==r.faces &&
                   (solid_matches(s,capture) || (r.faces==0u && s.status==NO_FACES)) {
                    r.status=VALID;
                    r.epoch=s.epoch;
                    r.components=s.components;
                }
            }
        } else if r.status==0u || r.status>=INDEXED { r.status=RESOURCE; }
    }
    if r.status!=VALID {
        r.epoch=0u;
        if checked.ok { set_mesh_shrink(mesh,m,vec3u(),checked.desc.revision+1u); }
    }
    if m<arrayLength(output) { (*output)[m]=r; }
}
