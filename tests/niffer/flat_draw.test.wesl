import pecania::workgroup::layout::{empty_mesh_desc, INVALID};
import pecania::workgroup::draw::{DrawIndexed, mesh_draw};

fn zero(d: DrawIndexed) -> bool {
    return d.index_count == 0u && d.instance_count == 0u && d.first_index == 0u
        && d.base_vertex == 0 && d.first_instance == 0u;
}

@expects(1u)
fn test_draw_checks_vertex_rows_and_index_words() -> u32 {
    var d = empty_mesh_desc();
    d.face_base = 5u;
    d.face_count = 2u;
    d.face_capacity = 2u;
    d.vertex_base = 10u;
    d.vertex_count = 4u;
    d.vertex_capacity = 4u;
    let exact = mesh_draw(d, 14u, 21u);
    let vertices = mesh_draw(d, 13u, 21u);
    let indices = mesh_draw(d, 14u, 20u);
    return u32(exact.ok && exact.args.index_count == 6u && exact.args.instance_count == 1u
        && exact.args.first_index == 15u && exact.args.base_vertex == 0 && exact.args.first_instance == 0u
        && !vertices.ok && zero(vertices.args) && !indices.ok && zero(indices.args));
}

@expects(1u)
fn test_draw_checks_overflow_before_tripling_and_allows_empty() -> u32 {
    var d = empty_mesh_desc();
    d.face_base = INVALID / 3u - 1u;
    d.face_count = 1u;
    d.face_capacity = 1u;
    d.vertex_count = 3u;
    d.vertex_capacity = 3u;
    let exact = mesh_draw(d, 3u, INVALID);
    d.face_base++;
    let overflow = mesh_draw(d, 3u, INVALID);
    d.face_count = 0u;
    let empty = mesh_draw(d, 0u, 0u);
    return u32(exact.ok && exact.args.first_index == INVALID - 3u && exact.args.index_count == 3u
        && !overflow.ok && zero(overflow.args) && empty.ok && zero(empty.args));
}
