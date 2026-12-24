# Workgroup indices and prefix sums

A dispatch divides shader invocations into workgroups. Pecania can give
each invocation a single index across a two-dimensional dispatch.
Within one workgroup, an exclusive [prefix sum](https://en.wikipedia.org/wiki/Prefix_sum)
adds up the values contributed by earlier lanes.

Suppose each triangle produces a different number of line segments.
A prefix sum of the segment counts gives each lane the starting offset
for its segments. These two helpers use 64 lanes, and the offsets start
over in each workgroup.

`bounds` finds the box around a mesh too large for one workgroup. Each
workgroup stores the box around its own part, then one workgroup joins them.

## Modules

- grid
- scan
- bounds

## Assign offsets within each block of 64 triangles

Dispatch a 2D grid of 64-lane workgroups. Each output pair contains
the triangle’s offset within its block and the total for that block.
Unused lanes contribute zero so every lane reaches the scan.

```wesl
import pecania::parallel::grid::flat_index;
import pecania::parallel::scan::exclusive_scan_64;

@group(0) @binding(0) var<storage, read> counts: array<u32>;
@group(0) @binding(1) var<storage, read_write> ranges: array<vec2u>;

@compute @workgroup_size(64)
fn offsets(@builtin(global_invocation_id) id: vec3u,
           @builtin(num_workgroups) groups: vec3u,
           @builtin(local_invocation_index) lane: u32) {
    let i = flat_index(id, groups);
    var count = 0u;
    if i < arrayLength(&counts) { count = counts[i]; }
    let span = exclusive_scan_64(count, lane);
    if i < arrayLength(&counts) { ranges[i] = span; }
}
```
