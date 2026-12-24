# Weld vertices and keep the maps

Use a weld to turn repeated corners into indexed geometry or to build a
shared vertex table from a stream of keys. Rows keep first-occurrence
order, independent of which lane reaches a slot first. For two triangles
`A B C` and `A C D` the result is

| Buffer | Live rows | Meaning |
| --- | --- | --- |
| `unique` | A B C D | Unmodified first occurrence of each key |
| `remap` | 0 1 2 0 2 3 | Input row → dense output ID |
| `source` | 0 1 2 5 | Dense output ID → first input row |

For triangle soup use `remap` directly as the storage input to the
triangle builder. For an existing index stream, replace each old index
`i` with `remap[i]`. The weld visits every supplied vertex including
unreferenced ones. To gather a matching attribute, read
`colors[source[new_id]]`. Leave discontinuous data on the corners
or include a seam identifier in the key.

## Choose equality

Each row is 16 bytes. The shader reads the bits as four u32 words.
Repack tightly packed 12-byte triples with a fourth word.
No format conversion or CPU staging is required for packed vec4f data.

| Rust | WESL | Same vertex when |
| --- | --- | --- |
| `WeldBy::Position` | `POSITION` | xyz have identical finite f32 bits after merging ±0 |
| `WeldBy::PositionAndTag` | `POSITION_TAG` | As above and the fourth word matches bit for bit |
| `WeldBy::Key` | `KEY` | All 128 bits match, including signed zero and NaN payloads |

The first two modes reject infinities and NaNs in xyz. The first row
wins even for ignored bits, including the sign of zero and unused w.
The tag can distinguish shells, material domains or UV islands. A tag
must uniquely encode the distinctions you want to retain. A hash alone
can collapse unrelated vertices. For voxel grouping, precompute a key
of three integer cell coordinates and a tag. Points on opposite sides
of a cell boundary stay separate even when very close. This operation
does not search a radius or average attributes.

## Rust with `workgroup-gpu`

Given a runtime and a storage buffer of six vec4f corners, record

```rust
use pecania::workgroup::{WeldBy, WeldReport, WeldStatus};

let weld = runtime.weld(&corners, 6, WeldBy::Position)?;
weld.encode(&mut encoder);
let words = support::finish(&device, &queue, encoder, &[weld.reports()])?;
let report = WeldReport::from_bytes(bytemuck::cast_slice(&words))
    .ok_or("invalid weld report")?;
if report.status == WeldStatus::Welded {
    let positions = weld.unique(); // report.vertices rows
    let indices = weld.remap();    // report.rows words
    let first = weld.source();     // report.vertices words
}
```

See the [readback helper](../examples/support/buffers.rs) and
[triangle soup test](../tests/gpu.rs). For GPU-only use, bind the
report to a later dispatch and gate reads on success. Outputs are storage
buffers with copy usage. Copy live ranges to draw buffers if needed.
Use `weld.prepare_readback()` to copy just the report without the example helper.
Re-encoding the pass overwrites its maps. For an empty input supply one
dummy row and count zero.

## WESL in your own kernel

Import [`weld_vertices`](../shaders/mesh/weld.wesl) and call it
uniformly with one linear workgroup per stream. The
[ready-to-link kernel](../shaders/kernels/mesh/weld.wesl) uses one
stream starting at zero and a vec2u of count and mode. To batch, assign
each workgroup a disjoint range `[first, first + count)` in each array.

```wesl
let r = weld_vertices(&rows, first, count, POSITION_TAG, &table,
                      &remap, &source, &unique, ctx);
if r.status == WELDED && ctx.index == 0u {
    counts[mesh] = vec2u(r.vertices, r.rows / 3u);
}
```

Here one workgroup processes the entire stream. Split independent meshes
across groups to increase parallelism. Splitting a single stream changes
which rows can merge.

For one large stream, use [`weld_vertices_step`](../shaders/mesh/weld.wesl)
from many workgroups. It takes several dispatches and gives the same result.
On an M1 Max it welds 300,000 vertices about 15 times as fast. Rust switches to it
at 1,024 rows. The [device kernel](../shaders/kernels/mesh/weld_device.wesl)
shows the bindings. Its table needs one more word, `2 * count + 1` in total, and the first
dispatch clears it. The report below has the same meaning. The rest of this section
describes the version for one workgroup.

The count example assumes complete triples. Reserve one workgroup scratch
word per lane. Supply a read-only array of vec4u input rows and separate
read-write arrays of vec4u unique rows, u32 remap and u32 source, each
large enough for the full input range. The table needs two atomic u32
words per row starting at `2 * first`. No clearing is required. All IDs
including `first_bad` are relative to the stream. Add `first` when
addressing a shared buffer.

A report has four u32 words in order, `status`, `rows`, `vertices` and
`first_bad` (all ones if absent). `rows` echoes the requested count even on failure. Only `WELDED` (1) permits reads.
`WELD_INPUT` (2) indicates an invalid range or mode. `WELD_NONFINITE`
(3) identifies a bad position. `WELD_LIMIT` (4) indicates a row exhausted
256 probes, including retries for a weak atomic claim. The insertion order can affect whether
a borderline job exhausts the budget. If necessary provide your own
sort-and-group fallback. No automatic retry is performed. `WELD_SCRATCH` (5) indicates insufficient
workgroup scratch. Failures publish zero vertices and can leave partial
data in the buffers.

Welding may collapse triangles, create duplicate faces or join disconnected
fans. Preserve corner order and check the [builder report](../shaders/mesh/build.wesl)
before accepting topology. For solid operations run the solid checks too.

As in [meshoptimizer's binary remap API](https://github.com/zeux/meshoptimizer/blob/master/src/meshoptimizer.h),
initialize every compared byte, including padding. When the fourth word is
just alignment space, use position mode or zero that word in each key.
