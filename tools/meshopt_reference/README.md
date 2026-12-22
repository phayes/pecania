# meshoptimizer reference

This small C++ program records what [meshoptimizer](https://github.com/zeux/meshoptimizer)
produces on a set of test meshes. Pecania's simplifier and meshlet builder are
compared with those results. The program is for development only. Cargo never
builds it, and Pecania does not depend on meshoptimizer.

Clone meshoptimizer beside this checkout. The recorded results come from
revision `67a14bf4845963b35b67f857234ab3baf62260d9`. Then build from the root of
this repository:

```sh
mkdir -p target
c++ -std=c++17 -O2 -ffp-contract=off -I ../meshoptimizer/src -I ../meshoptimizer/demo tools/meshopt_reference/main.cpp ../meshoptimizer/src/*.cpp -o target/meshopt_reference
```

Keep `-ffp-contract=off`. Without it, compilers may merge a multiplication and an
addition into one step, and the slightly different rounding changes which edges
meshoptimizer picks. The recorded results were built with Apple clang 21 on an
ARM Mac. Math functions such as `sin` can still differ in the last bit elsewhere.

| Command | Result |
| --- | --- |
| `fixtures tests/fixtures` | Rewrite the fixtures that come from meshoptimizer |
| `statistics <mesh>...` | Print each level of the detail hierarchy, with normals weighted at 0.5 |
| `geometry <mesh>...` | The same without attributes |
| `time <mesh>...` | Time one level of meshlets on one thread. Build with `-O3` for this. The `meshlet_performance` example times Pecania's builder. |
| `time-levels <mesh>...` | Time all levels of detail with normals on one thread. Build with `-O3` for this. |
| `export <mesh> <file>` | Write a mesh for another program to read |

A mesh is a name from [meshes.h](meshes.h), such as `sphere` or `torus1m`, or the
path of a triangle mesh in OFF format.

The hierarchy uses at most 128 triangles and 128 vertices per meshlet. A meshlet
that spreads out too far may end early once it has 42 triangles, and small
leftover pieces can have fewer. Permissive mode runs only when a group misses its
target. It ignores UV seams, and no built-in mesh needs it. The sloppy fallback is
off.

`statistics` and `geometry` print these columns for each level:

| Column | Meaning |
| --- | --- |
| border | Total length of the edges between meshlets and at open borders. Repeated triangles and triangles without area do not count. |
| group border | The same length for whole groups instead of meshlets |
| final triangles | Triangles in groups that could not be simplified further |
| largest error | Largest error of replacing a group on this level with its coarser version |

The lines after the table give the triangles drawn at fixed error limits. Errors
are in the units of the mesh, so these limits say little about a very large or
very small mesh.

An exported file holds little-endian 32-bit words. It starts with the vertex
count and the index count. Each vertex has eight floats: position, normal and UV.
The indices follow.
