//! Write triangle indices and return arguments for an indirect indexed draw.
//! Use validated triangles. Bind the entire index and vertex buffers at
//! offset zero. Each mesh owns three words per face starting at 3 * face_base.
import package::mesh::layout::{MeshWords, MeshDesc, face_edges, packed_start};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};

public struct DrawIndexed {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
}

public struct MeshDraw {
    ok: bool,
    args: DrawIndexed,
}

/// Given a checked descriptor, check the actual vertex row and index word
/// limits. An empty draw has five zero words, as does a refused one.
public fn mesh_draw(d: MeshDesc, vertex_rows: u32, index_words: u32) -> MeshDraw {
    if d.face_count == 0u { return MeshDraw(true, DrawIndexed()); }
    if d.vertex_base + d.vertex_count > vertex_rows || d.face_base + d.face_count > index_words / 3u {
        return MeshDraw();
    }
    return MeshDraw(true, DrawIndexed(3u * d.face_count, 1u, 3u * d.face_base, 0, 0u));
}

/// Collective. Use verified connectivity. Each index includes vertex_base
/// to keep base_vertex zero even when a large batch uses unsigned offsets.
/// Leave indices untouched on refusal. Publish args even for a skipped draw
/// to prevent replaying an old command.
public fn write_draw_indices(
    mesh: MeshWords, d: MeshDesc, vertex_rows: u32,
    indices: ptr<storage, array<u32>, read_write>, ctx: WorkgroupContext,
) -> MeshDraw {
    let draw = mesh_draw(d, vertex_rows, arrayLength(indices));
    if draw.ok {
        for (var f = ctx.index; f < d.face_count; f += WORKGROUP_SIZE) {
            let row = face_edges(mesh, d, f);
            for (var k = 0u; k < 3u; k++) {
                (*indices)[draw.args.first_index + 3u * f + k] = d.vertex_base + packed_start(mesh, d, row[k]);
            }
        }
    }
    storageBarrier();
    return draw;
}
