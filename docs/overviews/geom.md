# Triangle geometry

Triangle geometry describes the shape and position of a triangle from
its three corners. Its area measures how much surface it covers. Its
[surface normal](https://en.wikipedia.org/wiki/Surface_normal) gives the direction it faces.

A shader can measure one triangle at a time, even before the triangles
have shared edges. For example, a terrain editor can measure the slope
of each face, or test whether a new sample falls inside a triangle in
the map view.

For a few triangles, `projection` can search a list directly. For repeated
queries against a larger mesh, [spatial](spatial.md) can build an index.

## Modules

- triangle
- edge
- projection
- intersection
- contact
- grid
- lattice
- height
- exact
- triangle_frame
- source
- rational

## Measure the altitude above an edge

The area of a triangle is half its base times its height. This shader
uses the first edge as the base and writes the perpendicular distance
from the third corner to the line through that edge. Each group of three
positions describes one triangle in model space.

```wesl
import pecania::geom::edge::edge_length;
import pecania::geom::triangle::triangle_area;

@group(0) @binding(0) var<storage, read> points: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> heights: array<f32>;

@compute @workgroup_size(64)
fn altitude(@builtin(global_invocation_id) id: vec3u) {
    let f = id.x;
    if f >= arrayLength(&points) / 3u { return; }
    let a = points[3u * f].xyz;
    let b = points[3u * f + 1u].xyz;
    let c = points[3u * f + 2u].xyz;
    let base = edge_length(a, b);
    heights[f] = 0.0;
    if base > 0.0 { heights[f] = 2.0 * triangle_area(a, b, c) / base; }
}
```
