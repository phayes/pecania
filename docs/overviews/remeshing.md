# Remeshing

Rebuild the triangles of a mesh so that its edges are close to one target
length. Vertices that move are placed back on the original surface.

Use it to even out a mesh with long, thin or badly sized triangles. To reduce
the number of triangles instead, use [simplification](simplification.md).

## Where to start

| You want to | Use |
| --- | --- |
| Remesh from Rust | [`GpuBatch::remesh`](https://github.com/phayes/pecania/blob/master/docs/uniform_remeshing.md#run-from-rust), with the Cargo feature `workgroup-gpu` |
| Use your own shaders and bindings | [`run`](remeshing/run.md), following the [order of dispatches](https://github.com/phayes/pecania/blob/master/docs/uniform_remeshing.md#drive-the-rounds-in-wesl) |
| Choose one edit and apply it yourself | [`choose_edit`](remeshing/select.md#choose_edit) |

## How it works

Each round makes at most one split, one collapse and one flip per mesh. It then
evens out the vertices and checks the result, trying smaller movements if
needed. Check the [final status](https://github.com/phayes/pecania/blob/master/docs/uniform_remeshing.md#run-from-rust)
of each mesh before using it. Most stops leave you the last accepted mesh, but
bad input or a storage problem means you must discard the output.

- **Set enough rounds.** A mesh with many edges to fix needs many rounds.
- **Edges aim for a range**, from two thirds to four thirds of the target length.
- **Borders stay fixed.** So do the vertices and edges you protect. These edges
  can stay outside the range.

The input must be a [validated](topology/validate.md) mesh with consistently
oriented triangles.
