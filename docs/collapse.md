# Edge contraction on a flat surface

Refinement now works end to end. The first step towards roadmap 2.8 is
a read-only [collapse offer](../shaders/flat/collapse.wesl). It checks
one edge of an oriented, **simplicial** triangle surface with optional
boundary and isolated vertices. Run [strict validation](../README.md#require-a-simplicial-surface)
on untrusted input first. The ordinary validator permits an
opposite-winding duplicate face.

## Eligibility

`collapse_offer(mesh, d, e, keep_second)` chooses which stored endpoint
survives. The offer includes the two original incident faces, their
oriented sides and the opposite vertices from the split query. It
reserves no storage and changes nothing. Use only a result with status
`COLLAPSE_ALLOWED` and recompute it if the endpoint stars change.

For edge ab, consider the links of its two vertices. A link consists of
the neighbours and the edges between consecutive neighbours around the
fan. When b is identified with a, the triangles on ab disappear. Their
other two edges merge in pairs. No additional identifications are safe.

1. Reject a lone triangle. Erasing it leaves a bare edge. Reject an
   interior edge joining two boundary vertices. The boundary would pinch.
2. The only common neighbours may be the third vertices of the faces on
   ab. Walk both fans, including each open fan's last neighbour. An extra
   common neighbour means two edges would merge outside those faces.
3. The links must share no edge. For boundary ab only one common vertex
   remains, so there is no such edge. For interior ab with faces abc
   and bad, only cd can belong to both links. It does so exactly when
   both neighbours across bc and ca of abc contain d. Contracting that
   tetrahedron would create a two-face pillow.

The test is symmetric in a and b. It can take work proportional to the
product of their degrees. Surface orientation, intersection avoidance,
feature constraints and attribute transfer remain application decisions.
Topology alone cannot show that a given placement is geometrically safe.

## Independent check

```sh
cargo test --release --locked --no-default-features --test flat_collapse -- --ignored --nocapture
```

The [CPU oracle](../tests/flat_collapse.rs) actually substitutes each
endpoint for the other, drops incident faces and rebuilds all remaining
triangles. It rejects duplicate unordered triples or a failed manifold
check and requires one fewer used vertex with unchanged Euler
characteristic, surface component count and boundary loop count. It
does not use the local link predicate.

The [shader test](../tests/shaders/flat_collapse.wesl) runs with
read-only and writable mesh bindings. It covers both orientations,
changes face order, rotates corners and includes disks, closed spheres,
cylinders, tori, a puncture, disconnected surfaces, unused capacity
and isolated vertices. The oracle checks both directions of each edge.
This is a finite regression corpus. It does not prove geometric validity.

On the M1 Max, both directions agreed on 1,510 edges. The test
allowed 1,384 and rejected 30 boundary chords, six edges of isolated
triangles, 78 extra common neighbours and 12 tetrahedron edges. Swapping
every stored edge's endpoints and reversing both EF slots and the
corresponding FE and VE bits preserved every decision.
