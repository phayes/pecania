# Meshes stored as patches

A patch holds a group of triangles from a larger
[polygon mesh](https://en.wikipedia.org/wiki/Polygon_mesh). It has local
vertex, edge and face numbers. Neighbouring patches can hold copies of
the same element, but only one patch owns it.

For example, a shader might colour each vertex by the number of edges
that meet there. A patch contains the faces around its own
vertices, including copies from across the patch boundary. Each workgroup
can then count neighbours locally for the vertices it owns.

These shaders expect an application to supply the patches in a shared
buffer called the arena. For a batch of independent meshes built from
indexed triangles, start with [mesh](mesh.md).

## Modules

- arena
- queries
- layout
- flip_pass
- flip
- map
- cavity_rounds
- cavity_migrate
- handle
- edge_staging
- staging
- local_query

## Find the owner of each face

To colour patches for debugging, write the owning patch number at
each face’s mesh-wide index. The `arena` module reads the patch data
and masks from group 1. Dispatch one workgroup per patch along X.

```wesl
import pecania::patches::layout::{FACE, PATCH_LANES};
import pecania::patches::arena::{
    patch_record, slot_end, slot_active, slot_owned, global_face,
};

@group(0) @binding(0) var<storage, read_write> owners: array<u32>;

@compute @workgroup_size(PATCH_LANES)
fn face_owners(@builtin(workgroup_id) group: vec3u,
               @builtin(local_invocation_index) lane: u32) {
    let r = patch_record(group.x);
    let end = slot_end(r, FACE);
    for (var f = lane; f < end; f += PATCH_LANES) {
        if slot_active(r, FACE, f) && slot_owned(r, FACE, f) {
            owners[global_face(r, f)] = group.x;
        }
    }
}
```
