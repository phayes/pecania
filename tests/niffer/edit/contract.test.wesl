// Checks how collapsing the center of four triangles changes the mesh tables.
import workgroup::context::WorkgroupContext;
import pecania::mesh::layout::{mesh_desc, INVALID, face_vertices};
import pecania::topology::validate::{
    ValidationRules, ValidationState, validate_mesh_with_rules, VALIDATION_OK,
};
import pecania::edit::collapse::{collapse_offer, collapse_claim, collapse_won};
import pecania::edit::contract::{
    begin_collapses, mark_collapse, finish_collapses, apply_collapses, publish_collapses, batch_vertex,
    plan_collapse, apply_collapse, publish_collapse,
};
import package::support::mesh::{build_mesh, find_edge};

@group(1) @binding(0) var<storage,read_write> mesh: array<u32>;
@group(1) @binding(1) var<storage,read_write> tris: array<u32>;
@group(1) @binding(2) var<storage,read_write> claims: array<atomic<u32>>;
@group(1) @binding(3) var<storage,read_write> scratch: array<u32>;

var<workgroup> check: ValidationState;

fn fan(lane: u32) {
    if lane == 0u { build_mesh(&mesh,&tris,4u,5u); }
}

// Collapsing the center onto vertex 1 leaves two triangles sharing that corner
// of the square (1, 2, 3, 4). Vertex 4 fills the center's vacant row 0.
fn collapsed(ctx: WorkgroupContext) -> u32 {
    let valid = validate_mesh_with_rules(&mesh,0u,&claims,&check,ValidationRules(false),ctx);
    let d = mesh_desc(&mesh,0u);
    if valid.status != VALIDATION_OK { return 2u; }
    if d.vertex_count != 4u || d.edge_count != 5u || d.face_count != 2u || d.revision != 1u { return 3u; }
    var seen = 0u;
    for (var f = 0u; f < 2u; f++) {
        let corners = face_vertices(&mesh,d,f);
        if !any(corners == vec3u(1u)) { return 4u; }
        seen |= (1u << corners.x) | (1u << corners.y) | (1u << corners.z);
    }
    if seen != 15u || find_edge(&mesh,1u,3u) == INVALID || find_edge(&mesh,2u,0u) != INVALID { return 5u; }
    return 1u;
}

@buffer(mesh,89u,0xffffffffu)
@buffer(tris,array(0u,1u,2u,0u,2u,3u,0u,3u,4u,0u,4u,1u))
@buffer(claims,6u,0xffffffffu)
@buffer(scratch,47u,0xffffffffu)
@setup(fan)
@expects(1u)
fn test_batch_removes_the_center_of_a_fan(ctx: WorkgroupContext) -> u32 {
    let d = mesh_desc(&mesh,0u);
    let marks = begin_collapses(&scratch,0u,d,6u,ctx);
    let q = collapse_offer(&mesh,d,0u,true);
    storageBarrier();
    if ctx.index == 0u {
        collapse_claim(&mesh,&claims,d,q,0u);
        if collapse_won(&mesh,&claims,d,q,0u) { mark_collapse(&scratch,marks,q); }
    }
    storageBarrier();
    let plan = finish_collapses(&scratch,marks,ctx);
    let moved = vec2u(batch_vertex(&scratch,plan,0u),batch_vertex(&scratch,plan,4u));
    apply_collapses(&mesh,&claims,d,&scratch,plan,ctx);
    publish_collapses(&mesh,0u,plan,1u,ctx);
    let result = collapsed(ctx);
    return select(6u,result,all(moved == vec2u(1u,0u)));
}

@buffer(mesh,89u,0xffffffffu)
@buffer(tris,array(0u,1u,2u,0u,2u,3u,0u,3u,4u,0u,4u,1u))
@buffer(claims,6u,0xffffffffu)
@setup(fan)
@expects(1u)
fn test_single_edit_removes_the_center_of_a_fan(ctx: WorkgroupContext) -> u32 {
    let d = mesh_desc(&mesh,0u);
    let plan = plan_collapse(d,collapse_offer(&mesh,d,0u,true),6u);
    storageBarrier();
    apply_collapse(&mesh,&claims,d,plan,ctx);
    publish_collapse(&mesh,0u,plan,1u,ctx);
    return collapsed(ctx);
}

// The maps need three words per vertex and edge plus two per face. This buffer
// falls one word short.
@buffer(mesh,89u,0xffffffffu)
@buffer(tris,array(0u,1u,2u,0u,2u,3u,0u,3u,4u,0u,4u,1u))
@buffer(scratch,46u,7u)
@setup(fan)
@expects(1u)
fn test_short_storage_is_refused(ctx: WorkgroupContext) -> u32 {
    let marks = begin_collapses(&scratch,0u,mesh_desc(&mesh,0u),6u,ctx);
    return u32(!marks.ok && scratch[ctx.index % 46u] == 7u);
}
