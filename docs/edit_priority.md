# Choosing between competing edits

The [flip selector](../shaders/flat/select.wesl) has two entry points.
Both keep the same scratch sizes, round and fan limits, and set of statuses.
The original `flip_select` hashes the edge ID with a seed. It needs no
priority table. `flip_select_ranked` takes eight bytes per edge in a
caller-owned read-only table. It works for any pair of unsigned 32-bit
values, including zero and the largest u32. See [API use](../README.md#choose-which-conflicting-flip-wins).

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

The [GPU tests](../src/gpu/flat/tests/priority.rs) compare against direct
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
