# Compute kernels

A kernel is a [compute shader](https://en.wikipedia.org/wiki/Compute_shader)
entry point that an application can dispatch. Pecania’s kernels declare
the bindings and call the library functions. The Rust bindings in
`workgroup-gpu` set up the passes and record the dispatches.

For example, if you need element counts for a batch of meshes,
`GpuBatch::summarize` prepares the summary kernel. If your shader already
visits each mesh and needs the counts for its own calculation, call
[`summarize_mesh`](mesh/summary.md#summarize_mesh) inside that shader.

## Modules

- mesh — Build meshes from triangles, count elements and measure faces.
- topology — Check connectivity and label components, boundaries and regions.
- surface — Compute normals and curvature, smooth vertices or project them onto a surface.
- edit — Flip edges in a planar triangulation while preserving marked edges.
- spatial — Build a spatial index and query points, rays and boxes.
- simplification — Reduce the triangle count of independent index ranges.
- meshlets — Build, group and compress small clusters of triangles for drawing.
- remeshing — Adjust edge lengths and vertex spacing on small meshes.
- boolean — Combine pairs of solids and check the resulting triangles.
- field — Combine grid samples and extract surfaces as indexed triangles.
- parallel — Sort indices by key across multiple workgroups.
