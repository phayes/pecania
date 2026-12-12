# Choosing between competing edits

The [flip selector](../shaders/workgroup/select.wesl) has two entry points.
Both keep the same scratch sizes, round and fan limits, and set of statuses.
The original `flip_select` hashes the edge ID with a seed. It needs no
priority table. `flip_select_ranked` takes eight bytes per edge in a
caller-owned read-only table. It works for any pair of unsigned 32-bit
values, including zero and the largest u32. See [API use](../README.md#choose-which-conflicting-flip-wins).

If `flip_select_ranked` returns false, finish the batch and stop the
settle loop. Supply the missing key rows before another pass. A short
table and a zero-round budget can produce identical retry counts.

## Correctness

In each round, discard any request that touches an already taken vertex.
At each vertex the greatest (priority, stable key, edge ID) wins, in
lexicographic order. Only the winner at all four corners attempts the
joined-edge check. An inadmissible winner leaves all its corners free.

The shader uses a single u32 claim per vertex. After each of the first
two digits it records a four-bit mask in the edge's temporary status.
A set bit means this candidate matches the greatest prefix at this
corner. Only candidates matching that prefix bid the next digit there.
Even if it has already lost a different corner, an edge must still bid
where it is tied. Dropping it early would change the result of a
bounded round. The last digit is unique. It guarantees disjoint winners
even for duplicate application keys. The globally greatest surviving
request must be decided, so each nonempty round makes progress.

The [GPU tests](../src/workgroup/harness/tests/priority.rs) compare against direct
CPU tuple maxima and check the edited meshes with both validators.
A second copy of a grid reverses vertex IDs and face order and rotates
the corners. With stable pairs derived from the original endpoints,
the same edges win and the same edges remain pending for a retry after
one or three rounds. The same holds when the round limit allows all
requests to be decided. The tests reverse the request loop and vary
the workgroup size across 1, 3, 64, 128 and 256 lanes.

## Cost on Apple M1 Max, Metal

One all-edge flip batch, 64 meshes of about 8,192 faces each, 128 lanes.
The ranked kernel splits each original hash into a high byte and low
24 bits, keeping the outcomes identical. The benchmark checks matching
result blocks. It alternates the two dispatches, reloads each input
before timing, skips two warmup pairs and reports the median GPU time
ratio over 11 pairs. Timings include the whole dispatch and exclude
making and uploading the key table. Individual samples were noisy.

| Input | Round limit | Ranked time / default time |
|---|---:|---:|
| Sheared grid | 1 | 1.52 |
| Sheared grid | 48 | 2.12 |
| Shuffled sphere | 1 | 1.45 |
| Shuffled sphere | 48 | 2.00 |

Keep stable keys optional. These results are specific to the input,
GPU and toolchain. They do not predict the cost on a sparse set of
requests or the effect of a different priority on convergence.

```sh
MOPMESH_BENCH=1 cargo test --locked --release --all-features --lib flat_ranked_benchmark -- --ignored --nocapture
```

## Capacity and conflicts

[Insertions](../examples/shaders/insert.wesl) and [splits](../examples/shaders/split.wesl)
need a total order across the mesh to decide which requests get space.
[EditKeys](../shaders/workgroup/order.wesl) holds the locations of pairs of
u32 values. A collective merge sort produces an `EditOrder` with unique
slots. The merge compares items from two runs by binary searching the
other run. Each item's destination counts the items that precede it in
the merged run. For identical keys the larger local ID wins. Thus a
table of zero keys reverses the identity order for splits and insertions,
which normally admit the smallest ID first.
The two arrays exchange roles after every merge. Use the returned order
for both lookup directions. Their offsets depend on the number of merges.

The original flags and decisions cost two words per row. Ordering adds
four scratch words per row for keys and two index arrays. The examples
reuse the flip edit buffer, which has six words per edge plus the result
block. They store the request keys in their application rows. Callers
can generate keys during the pass instead. For a valid manifold surface
there are at most two faces per edge and three edges per face, so the
same scratch also fits ordering by face.

The sort uses O(n log² n) comparisons and O(log n) storage barriers.
For large jobs check dispatch time on the target adapter. A range
check proves addressability and leaves watchdog limits to the caller.
The identity order skips the sort. A caller that already has a dense
order can write flags by slot directly. The scan uses Nibe's
`allocate_ranges_ordered` in both cases.

[Tests of the permutation](../tests/niffer/flat_order.test.wesl) cover
short and wrapping ranges, an odd number of items, exact fits, empty
and singleton inputs, repeated maximal keys, and odd and even numbers
of merge levels. [Insertion tests](../examples/support/insert_tests.rs)
check partial capacity after permuting input and requests. [Split tests](../examples/support/split_tests.rs)
compare the order to CPU claims on vertex sets, including duplicate keys,
and confirm that reversed vertex and triangle IDs give the same new
points in the same order for distinct stable keys. This guarantee applies
to the geometric choices and award ranks. Local topology and provenance
references continue to use each mesh's own IDs.
