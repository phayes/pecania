# Clean and connect an index list

An index list has three vertex numbers per triangle. It is how most models arrive, and it
often has faults: repeated triangles, triangles squashed to a line, edges with three
triangles, or loose parts. The passes here find and remove those faults for a list of any
size. They accept any list, so you don't need to build a mesh first.

| Rust | Answers |
| --- | --- |
| `Runtime::clean_triangles` | Which faces are left without the collapsed and repeated ones? |
| `Runtime::edge_ring` | Which faces share each edge? Is the surface closed? |
| `EdgeRingPass::components` | Which loose piece is each face in? |
| `EdgeRingPass::orient_triangles` | Which faces must flip so that neighbors face the same way? |
| `Runtime::vertex_corners` | Which faces meet at each vertex? |
| `Runtime::vertex_fans` | What are each vertex's normal, smoothed position and curvature? |
| `Runtime::surface_sampler` | Where can I place random points on the surface, and what is its area? |

They all compare vertices by number. If one position can have several vertices, as along a
texture seam, [weld](welding.md) them first and give the weld's `remap` to the cleanup.
Otherwise the two sides of the seam count as separate surfaces.

## Run the passes

Each pass can use the buffers of the one before in the same submission. You don't need to
read back how many faces are left, because the cleanup fills the rest of the list with
rows that the other passes skip.

```rust
use pecania::workgroup::{RepeatedFaces, WeldBy, gpu::IndexList};

let weld = runtime.weld(&positions, vertices, WeldBy::Position)?;
let list = IndexList { triangles: &triangles, faces, vertices };
let clean = runtime.clean_triangles(list, Some(weld.remap()), RepeatedFaces::SameWinding)?;
let ring = runtime.edge_ring(IndexList { triangles: clean.triangles(), ..list })?;
let pieces = ring.components()?;

weld.encode(&mut encoder);
clean.encode(&mut encoder);
ring.encode(&mut encoder);
pieces.encode(&mut encoder);
```

Every pass has a `prepare_readback` method for its report. Before you use the results, check
that the weld's `status` is `Welded` and every other one is `Ready`. If one pass fails, a
later one can still report `Ready`, so check them all.

## Make neighbors face the same way

The order of a triangle's vertices decides which side is its front. Some models mix the two
orders. They show holes when back faces are hidden, and their normals come out wrong. The
`flipped` count of the edge report tells you how many edges have neighbors that disagree.

`EdgeRingPass::orient_triangles` writes a new list in which neighbors agree. It flips as few
triangles as possible in each connected piece, and your list stays unchanged.

```rust
let ring = runtime.edge_ring(IndexList { triangles: clean.triangles(), ..list })?;
let oriented = ring.orient_triangles()?;
let after = runtime.edge_ring(IndexList { triangles: oriented.triangles(), ..list })?;

ring.encode(&mut encoder);
oriented.encode(&mut encoder);
after.encode(&mut encoder);
```

The second edge ring is optional. Build it if you need the edges of the new list, because the
first one describes the old triangles.

No other pass calls this one, because it can harm some models:

- **Skip it for two-sided models.** In some leaves and cloth, triangles that share an edge face
  different ways on purpose, and flipping them hides one side.
- **It doesn't find the outside.** A piece that is mostly inside out ends up fully inside out.
  Two separate pieces can also face different ways.
- **Weld seams and remove repeated triangles first.** Triangles on two sides of an unwelded seam
  don't connect. If an extra mirrored copy of a triangle isn't meant to be there, clean with
  `AnyWinding`, because `SameWinding` keeps it.
- **Some triangles can still disagree.** `OrientReport::is_consistent` tells you whether all
  neighbors now agree. `twisted` counts the pieces that can't, such as a Möbius strip, which stay
  unchanged. `crowded` counts the edges with three or more faces. Faces don't connect across
  those, so `pieces` can be higher than the count from `components`.
- **Swap your corner values too.** A flipped triangle exchanges its second and third vertices. If
  you store texture coordinates or other values per corner, exchange them wherever `flips` is one.

## Compute normals, smoothing and curvature

`Runtime::vertex_fans` lists the neighbors of every vertex. Encode it once, and again only if
the triangles change. The passes made from it are cheap, so you can run them each time the
mesh moves.

```rust
use pecania::workgroup::gpu::FanSmoothing;

let fans = runtime.vertex_fans(IndexList { triangles: clean.triangles(), ..list })?;
let smooth = fans.smooth(weld.unique(), FanSmoothing::taubin(10))?;
let normals = fans.normals(smooth.values())?;
let curvature = fans.curvature(smooth.values())?;

fans.encode(&mut encoder);
smooth.encode(&mut encoder);
normals.encode(&mut encoder);
curvature.encode(&mut encoder);
```

**Normals** point away from the surface at each vertex. Larger faces count more.

**Smoothing** moves each vertex toward the average of its neighbors. `laplacian` is the plain
form and shrinks the mesh a little each round. `taubin` follows each round with
one that moves the vertices back out, so the mesh keeps most of its size. Vertices on a border never move, and `lock` holds any others that
you choose.

**Curvature** gives the same rows as `GpuBatch::curvature`. A vertex is `Undefined` if one of
its faces is too thin to measure or one of its edges has three or more faces.

After a weld, each result has one row per welded vertex. To look up the row for original
vertex `v`, use `remap[v]`. The fans already contain an edge ring and corner lists, so use
`fans.edges()` and `fans.corners()` if you need those as well.

## Pick random points and compare two meshes

`Runtime::surface_sampler` measures the triangles, and `draw` then picks points on them.
Larger triangles get more points in proportion to their area, so the points cover the surface
evenly. Use them to scatter grass or rocks over terrain, or to compare two meshes.

To measure how far a mesh is from another one, prepare the other with
[`prepare_surface`](prepared_geometry.md) and pass it the points. Both meshes must use the same
coordinates.

```rust
let sampler = runtime.surface_sampler(list, &positions)?;
let points = sampler.draw(100_000, seed)?;
let distance = other.distance_from(&points, 0)?;

other.encode(&mut encoder);
sampler.encode(&mut encoder);
points.encode(&mut encoder);
distance.encode(&mut encoder);
```

The last argument of `distance_from` picks a mesh from the prepared batch. The report gives
the average, RMS and largest distance, along with the number of the farthest point.
`distance.hits()` has the closest place for each point, for example to color the mesh by
distance.

- **Measure both ways to find every difference.** If the other mesh has a part that this one
  lacks, no point lands there and the distance stays small. Measuring back from the other mesh
  finds it.
- **The largest distance is a lower estimate.** The farthest place can fall between two points.
  More points bring the estimate closer.
- **Check both reports.** If the sampler's report isn't `Ready`, the distance report says
  `Failed` with the status `Resource`.

Each point also has the number of its triangle and a weight for each corner. Blend the corner
values with these weights to get a normal or a texture coordinate at the point.

## What the results mean

**Cleaned list.** The remaining faces keep their order and corners. `source` gives the
original row of each, so you can carry over materials or other values. A thin triangle with
three different vertices stays, even if its area is zero. `SameWinding` keeps both sides of
a two-sided surface, and `AnyWinding` keeps only the first.

**Edge ring.** Corner `c` belongs to face `c / 3` and stands for the edge that starts there.
`ring[c]` is the next corner on the same edge. Following it visits every face on the edge
and returns to the start, and a border edge gives itself. The report counts four kinds of
edges:

| Count | Faces on the edge |
| --- | --- |
| `borders` | One |
| `pairs` | Two with matching winding, so one lists the edge's vertices in the opposite order to the other |
| `flipped` | Two with opposite winding, so both list them in the same order |
| `crowded` | Three or more. Their order in the ring can change between runs. |

`EdgeReport::is_closed` tells you whether every edge is a pair, as on a solid object. In a
shader, `topology::edge_ring::edge_across` gives the neighbor across an edge.

**Pieces.** Faces that share an edge are in the same piece. Touching at a single vertex
doesn't connect them. Pieces are numbered from zero in the order of their first faces.

**Corners around a vertex.** The corners of vertex `v` are entries `first[v]` up to, but not
including, `first[v + 1]` of `corners`.

## Limits

- The edge ring needs the most memory. Its largest buffer takes 24 bytes per face, which
  allows 5.5 million faces with WebGPU's default limit of 128 MiB per buffer binding.
- The searches stop after a fixed number of attempts, so that no list can hang the GPU. A
  pass that gets there reports `SearchLimit` instead of a wrong result. No list in our
  tests does, including strips of 262,144 faces and 90,000 faces on one edge.
- One vertex can have up to 1,048,576 faces when you compute normals, smoothing or curvature.
  Otherwise the report says `TooManyFaces`.
- Curvature adds up all the faces around a vertex. If two parts of a surface touch only at that
  vertex, the result mixes both.
- Random points need coordinates within ±2³⁰. Otherwise the report says `PositionOutOfRange`.
- Random points stay accurate up to about 16 million triangles. With 67 million, up to 0.4% of
  the surface can count toward the wrong triangle.
- One distance pass takes up to 2.8 million points with WebGPU's default limits.
- The passes always use the whole GPU, one list at a time. For many small meshes, build
  them as one [batch](host.md) instead.
- Nothing here fills holes or splits crowded edges.
