// Two 9V/12E/4F slots. The second starts after the first one's spare
// capacity. Exercise the real parallel builder with dirty scratch.
import workgroup::context::{WorkgroupContext, WORKGROUP_SIZE};
import pecania::workgroup::layout::{
    MESH_MAGIC, MESH_LAYOUT_VERSION, INVALID, mesh_desc, vertex_edge,
    face_edges, face_vertices, edge_vertices, edge_faces,
};
import pecania::workgroup::build::{
    build_mesh, BuildReport, BuildState, BUILD_OK, BUILD_OCCUPIED, BUILD_INDEX,
    BUILD_CAPACITY, BUILD_FAN, BUILD_DUPLICATE, BUILD_REPEATED, BUILD_INPUT,
};
import pecania::workgroup::validate::{
    ValidationState, ValidationRules, validate_mesh, validate_mesh_with_rules,
    VALIDATION_OK, VALIDATION_INVALID, FAULT_PILLOW,
};
import pecania::workgroup::boundary::BoundaryLink;
import pecania::workgroup::inspection::{inspect_topology, inspection_current, total_genus};
import pecania::workgroup::regions::face_regions;
import pecania::workgroup::collapse::collapse_offer;

@group(1) @binding(0) var<storage,read_write> mesh: array<u32>;
@group(1) @binding(1) var<storage,read_write> claims: array<atomic<u32>>;
@group(1) @binding(2) var<storage,read_write> edits: array<u32>;
@group(1) @binding(3) var<storage,read> tris: array<u32>;
@group(1) @binding(4) var<storage,read_write> built: array<BuildReport>;
@group(1) @binding(5) var<storage,read_write> links: array<BoundaryLink>;
@group(1) @binding(6) var<storage,read_write> temp_links: array<BoundaryLink>;
@group(1) @binding(7) var<storage,read_write> labels: array<u32>;
@group(1) @binding(8) var<storage,read_write> temp: array<atomic<u32>>;
@group(1) @binding(9) var<storage,read> barriers: array<u32>;
var<workgroup> building: BuildState;
var<workgroup> validation: ValidationState;

fn initialize(ctx: WorkgroupContext) {
    if ctx.index != 0u { return; }
    let header = array(MESH_MAGIC, MESH_LAYOUT_VERSION, 178u, 2u, 8u, 16u, 0u, 0u);
    for (var i = 0u; i < 8u; i++) { mesh[i] = header[i]; }
    for (var m = 0u; m < 2u; m++) {
        let at = 40u + 69u*m;
        let desc = array(at,at+24u,at+36u,0u,0u,0u,9u,12u,4u,9u*m,12u*m,4u*m,0u,10u*m,88u*m,at+60u);
        for (var i = 0u; i < 16u; i++) { mesh[8u+16u*m+i] = desc[i]; }
    }
}

fn construct(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let counts = select(vec2u(5,2), vec2u(4,4), m==1u);
    let r = build_mesh(&mesh,m,&tris,counts,&claims,&edits,&building,ctx);
    if ctx.index==0u { built[m] = r; }
}

@buffer(mesh,178u,0xffffffffu)
@buffer(claims,20u,0xababababu)
@buffer(edits,176u,0xcdcdcdcdu)
@buffer(tris,array(0u,1u,2u,0u,2u,3u,9u,9u,9u,9u,9u,9u,
                   0u,1u,2u,2u,1u,3u,0u,2u,3u,1u,0u,3u))
@buffer(built,12u,0u)
@setup(initialize)
@setup(construct,2,1,1)
@dispatch(2,1,1)
@expects(0u)
fn test_orientation_seeds_and_occupied_retry(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) -> u32 {
    let m = group.x;
    let repeat = build_mesh(&mesh,m,&tris,vec2u(),&claims,&edits,&building,ctx);
    let check = validate_mesh(&mesh,m,&claims,&validation,ctx);
    let d = mesh_desc(&mesh,m);
    let r = built[m];
    if r.status!=BUILD_OK || r.revision!=1u || repeat.status!=BUILD_OCCUPIED { return 1u; }
    if check.status!=VALIDATION_OK || d.revision!=1u { return 2u; }
    if any(vec3u(r.vertices,r.edges,r.faces)!=select(vec3u(5,5,2),vec3u(4,6,4),m==1u)) { return 3u; }
    for (var f=0u; f<d.face_count; f++) {
        let k=3u*(d.face_base+f);
        if any(face_vertices(&mesh,d,f)!=vec3u(tris[k],tris[k+1u],tris[k+2u])) { return 4u; }
    }
    if m==0u {
        if any(face_edges(&mesh,d,1u)!=vec3u(5,6,8)) || any(edge_vertices(&mesh,d,2u)!=vec2u(2,0))
            || any(edge_faces(&mesh,d,2u)!=vec2u(0,1)) { return 5u; }
        if vertex_edge(&mesh,d,4u)!=INVALID || mesh[d.ev+10u]!=INVALID || mesh[d.ve+5u]!=INVALID { return 6u; }
        if collapse_offer(&mesh,d,2u,false).status!=2u || collapse_offer(&mesh,d,0u,true).status!=1u { return 7u; }
    } else if collapse_offer(&mesh,d,0u,false).status!=5u { return 8u; }
    return 0u;
}

@buffer(mesh,178u,0xffffffffu)
@buffer(claims,20u,0u)
@buffer(edits,176u,0u)
@buffer(tris,array(0u,1u,2u,0u,2u,3u,9u,9u,9u,9u,9u,9u,
                   0u,1u,2u,2u,1u,3u,0u,2u,3u,1u,0u,3u))
@buffer(built,12u,0u)
@buffer(links,36u,0u)
@buffer(temp_links,36u,0u)
@buffer(labels,18u,0u)
@buffer(temp,18u,0u)
@setup(initialize)
@setup(construct,2,1,1)
@dispatch(2,1,1)
@expects(true)
fn test_disk_with_isolate_and_closed_tetrahedron(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) -> bool {
    let m = group.x;
    let r = inspect_topology(&mesh,m,&claims,&validation,ValidationRules(false),
        &links,&temp_links,&labels,&temp,ctx);
    let c = r.counts;
    return inspection_current(mesh_desc(&mesh,m),r) && r.revision==1u
        && r.components==1u && total_genus(r)==0u && c.vertices==4u
        && r.boundary_loops==1u-m && c.isolated==1u-m && c.boundary_edges==4u*(1u-m);
}

@buffer(mesh,178u,0xffffffffu)
@buffer(claims,20u,0u)
@buffer(edits,176u,0u)
@buffer(tris,array(0u,1u,2u,0u,2u,3u))
@buffer(built,6u,0u)
@buffer(labels,4u,0xffffffffu)
@buffer(temp,4u,0xffffffffu)
@buffer(barriers,array(0u,0u,1u,0u,0u))
@setup(initialize)
@setup(construct)
@expects(vec4u(1u,2u,0u,1u))
fn test_barrier_on_diagonal(ctx: WorkgroupContext) -> vec4u {
    let r = face_regions(&mesh,0u,&barriers,&labels,&temp,ctx);
    return vec4u(r.status,r.regions,labels[0],labels[1]);
}

fn attempt(nv:u32,nf:u32,ctx:WorkgroupContext) -> u32 {
    return build_mesh(&mesh,0u,&tris,vec2u(nv,nf),&claims,&edits,&building,ctx).status;
}

@buffer(mesh,178u,0xffffffffu)
@buffer(claims,20u,0u)
@buffer(edits,176u,0u)
@buffer(tris,array(0u,1u,2u,0u,3u,4u))
@setup(initialize)
@expects(true)
fn test_rejections_leave_room_for_retry(ctx:WorkgroupContext) -> bool {
    let capacity = attempt(10u,2u,ctx);
    let short = attempt(5u,3u,ctx);
    let index = attempt(4u,2u,ctx);
    let fan = attempt(5u,2u,ctx);
    let clean = mesh[11]==0u && mesh[12]==0u && mesh[13]==0u && mesh[20]==0u && mesh[40]==INVALID;
    storageBarrier();
    let retry = attempt(3u,1u,ctx);
    return capacity==BUILD_CAPACITY && short==BUILD_INPUT && index==BUILD_INDEX
        && fan==BUILD_FAN && clean && retry==BUILD_OK;
}

@buffer(mesh,178u,0xffffffffu)
@buffer(claims,20u,0u)
@buffer(edits,176u,0u)
@buffer(tris,array(0u,1u,2u,0u,1u,3u,1u,2u,1u))
@setup(initialize)
@expects(true)
fn test_duplicate_directed_edge_and_repeated_corner(ctx:WorkgroupContext) -> bool {
    let duplicate = attempt(4u,2u,ctx);
    let repeated = attempt(4u,3u,ctx);
    return duplicate==BUILD_DUPLICATE && repeated==BUILD_REPEATED && mesh[40]==INVALID;
}

@buffer(mesh,178u,0xffffffffu)
@buffer(claims,20u,0u)
@buffer(edits,176u,0u)
@buffer(tris,array(0u,1u,2u,1u,0u,2u))
@setup(initialize)
@expects(true)
fn test_pillow_policy_and_fault_precedence(ctx:WorkgroupContext) -> bool {
    let ok = attempt(3u,2u,ctx);
    let valid = validate_mesh(&mesh,0u,&claims,&validation,ctx);
    let strict = validate_mesh_with_rules(&mesh,0u,&claims,&validation,ValidationRules(false),ctx);
    storageBarrier();
    if ctx.index==0u { mesh[40] = 3u; }
    storageBarrier();
    let corrupt = validate_mesh_with_rules(&mesh,0u,&claims,&validation,ValidationRules(false),ctx);
    return ok==BUILD_OK && valid.status==VALIDATION_OK && strict.status==VALIDATION_INVALID
        && strict.first[FAULT_PILLOW]==0u && corrupt.first[0]==0u && corrupt.checked==3u
        && corrupt.first[FAULT_PILLOW]==INVALID;
}
