# Crater reference

This program compares Pecania with [Crater](https://github.com/UverseLabs/crater), a
mesh library for the CPU and GPU. It times both on the same meshes and checks that their
results agree. It also counts the work in Pecania's searches, which shows whether a
change helps even when the machine is busy.

It is for development only. It is a separate Cargo project, and Pecania does not depend
on Crater. Run it from this folder:

```sh
cargo run --release -- search 100000 10
```

| Command | Result |
| --- | --- |
| `count <mesh>` | Tree nodes read and triangles tested per search. Repeats with the triangles sorted by position and shuffled, and fails if an answer changes. |
| `simulate <mesh>` | The same counts from a CPU model of several trees, including kinds Pecania does not build. Use it to judge a tree before writing a shader. |
| `search <mesh> <rounds>` | Times for 262,144 nearest points and 262,144 rays |
| `prepare <mesh> <rounds>` | Time to capture the mesh and build its search tree, alone and followed by 1,000 rays |
| `weld <mesh> <rounds>` | Time to merge the vertices of separate triangles |
| `clean <mesh> <rounds>` | Time to weld separate triangles and remove the collapsed and repeated ones |
| `links <mesh> <rounds>` | Time to find the faces that share each edge and to label loose pieces, with the triangles in order and shuffled |
| `orient <mesh> <rounds>` | Time to make neighbors face the same way after a third of the triangles are reversed, with the triangles in order and shuffled |
| `fields <mesh> <rounds>` | Time to compute vertex normals, smoothing and curvature |
| `distance <mesh> <rounds>` | Time to pick random points on a mesh and measure how far they are from a stretched copy |
| `inside <mesh> <rounds>` | Time to find which of 262,144 points lie inside a closed mesh. Fails if more than two answers differ from Crater's. |
| `simplify <mesh> <jobs> <rounds>` | Time to reduce copies of a mesh to a quarter of its triangles, and the distance to the original |
| `boolean <corpus> <rounds>` | Time to subtract a teapot from a bunny |
| `batch <corpus> <jobs> <rounds>` | Time for many such subtractions. When the libraries take turns, it also times Pecania alone first. Above 256 jobs, use a multiple of 256. Needs about 2.5 GB of GPU memory. |
| `batches <corpus> <jobs> <rounds>` | Time for the same subtractions in groups of 16 to 512, with new and recycled result buffers. Needs up to 14 GB of GPU memory. |
| `occupancy <corpus> <rounds>` | Time for 1 to 256 copies of the same subtraction at once, which shows how many the GPU can run at a time |

A mesh is a number, which generates a bumpy torus with about that many triangles, or the
path of a closed triangle mesh in OFF format. Put `uneven` before the number, as in
`uneven100000`, for a torus that is bumpy on one side only. A corpus is the folder of
[prepared models](../boolean_corpus) that holds `bunny.off` and `teapot.off`.

## Compare fairly

- Close other programs that use the GPU or many CPU cores.
- To compare two versions of Pecania, build each one, then alternate between the two
  programs. Results drift as the machine warms up.
- The program warms up before timing. Compare medians.
- By default the libraries take turns, and the order changes every round. The GPU slows down
  while it waits for CPU code, so GPU times next to Crater's CPU code can be too slow.
- Set `BACK_TO_BACK=1` to repeat each library without a break. This shows the speed of a GPU
  that stays busy. Each library runs half its rounds, then the other half in reverse order,
  so that slow drift affects them equally.

```sh
BACK_TO_BACK=1 cargo run --release -- search 1000000 10
```

A search that runs too long can make macOS restart the GPU, which also disturbs other
programs. The program therefore skips shuffled meshes above 5,000 triangles and stops
after 60 seconds. Set `TIME_LIMIT` to another number of seconds if a run needs longer.
