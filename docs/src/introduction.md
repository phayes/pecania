<div class="pecania-logo">
{{#include ../../misc/logo/pecania.svg}}
</div>

# Pecania

Pecania builds, queries and edits triangle meshes on the GPU. Import a
[workgroup function](reference/workgroup.md) into your WESL shader or
dispatch a [compute kernel](reference/kernels.md). Your application owns
the buffers.

## Count one mesh per workgroup

Link with `mesh_read_only` enabled. Dispatch one linear workgroup per
validated [mesh](reference/workgroup/layout.md). Reserve two ordinary
scratch words per lane and one output record per mesh.

{{#include ../../README.md:count}}

Every lane calls [`summarize_mesh`](reference/workgroup/summary.md#summarize_mesh).
Lane zero writes the report. Use the counts only when `status` is
`SUMMARY_READY`.

See the [Rust setup](https://github.com/phayes/pecania/blob/master/docs/host.md)
to link this shader, or use the [packaged summary kernel](reference/kernels/summary.md)
with its own binding order.
