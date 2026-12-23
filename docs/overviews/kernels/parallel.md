# Sorting kernel

This kernel sorts indices by unsigned integer key across workgroups.
For example, a renderer can order triangle IDs by material without
moving the triangles. `Runtime::sort_indices` prepares the full stable
sort. The [parallel library](../parallel.md) also provides a prefix sum
within one workgroup.

## Modules

- device_sort
