# Uniform remeshing kernels

These kernels [even out edge lengths](../remeshing.md) on batches
of small meshes. `GpuBatch::remesh` prepares the sequence, with one
workgroup per mesh. A round can add at most one vertex and remove
at most one.

The table follows the first use of each kernel. The initial mesh is
saved before any edits. The [full dispatch sequence](https://github.com/phayes/pecania/blob/master/docs/uniform_remeshing.md#drive-the-rounds-in-wesl)
shows where the same kernels run again.

## Modules

- start
- seed
- tags
- prepare
- save
- choose
- edit
- begin
- relax
- assess
- decide
- finish
