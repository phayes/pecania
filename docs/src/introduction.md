<div class="pecania-logo">
{{#include ../../misc/logo/pecania.svg}}
</div>

# Pecania

Pecania builds, queries and edits triangle meshes on the GPU. Import a
function such as a [mesh query](reference/mesh/query.md) into your WESL
shader or dispatch a [compute kernel](reference/kernels.md). Your application owns
the buffers.

## Count one mesh per workgroup

Link with `mesh_read_only` enabled. Dispatch one linear workgroup per
validated [mesh](reference/mesh/layout.md). Reserve two ordinary
scratch words per lane and one output record per mesh.

{{#include ../../README.md:count}}

Every lane calls [`summarize_mesh`](reference/mesh/summary.md#summarize_mesh).
Lane zero writes the report. Use the counts only when `status` is
`SUMMARY_READY`.

See the [Rust setup](https://github.com/phayes/pecania/blob/master/docs/host.md)
to link this shader, or use the [packaged summary kernel](reference/kernels/mesh/summary.md)
with its own binding order.
