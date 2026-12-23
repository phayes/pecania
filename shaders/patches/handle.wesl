//! Identify vertices, edges and faces by patch and local slot.
//! Migration and slot reuse invalidate these addresses.
public struct VertexHandle {
    patch_id: u32,
    local_id: u32,
}

public struct EdgeHandle {
    patch_id: u32,
    local_id: u32,
}

public struct FaceHandle {
    patch_id: u32,
    local_id: u32,
}

public fn same_vertex(a: VertexHandle, b: VertexHandle) -> bool {
    return a.patch_id == b.patch_id && a.local_id == b.local_id;
}
