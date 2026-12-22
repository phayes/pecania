# meshoptimizer reference

This small C++ program records what [meshoptimizer](https://github.com/zeux/meshoptimizer)
produces on a set of test meshes. Pecania's simplifier and meshlet builder are
compared with those results. The program is for development only. Cargo never
builds it, and Pecania does not depend on meshoptimizer.

Clone meshoptimizer beside this checkout. The recorded results come from
revision `67a14bf4845963b35b67f857234ab3baf62260d9`. Then build from the root of
this repository:

```sh
c++ -std=c++17 -O2 -I ../meshoptimizer/src -I ../meshoptimizer/demo tools/meshopt_reference/main.cpp ../meshoptimizer/src/*.cpp -o target/meshopt_reference
```

| Command | Result |
| --- | --- |
| `fixtures tests/fixtures` | Rewrite the fixtures that come from meshoptimizer |
| `statistics <mesh>...` | Print each level of the detail hierarchy, with normals weighted at 0.5 |
| `geometry <mesh>...` | The same without attributes |
| `export <mesh> <file>` | Write a mesh for another program to read |

A mesh is a name from [meshes.h](meshes.h), such as `sphere` or `torus1m`, or the
path of a triangle mesh in OFF format.

The hierarchy uses at most 128 triangles and 128 vertices per meshlet, with a
minimum of 42 triangles. Permissive mode runs only when a group misses its
target, and the sloppy fallback is off.

An exported file holds little-endian 32-bit words. It starts with the vertex
count and the index count. Each vertex has eight floats: position, normal and UV.
The indices follow.
