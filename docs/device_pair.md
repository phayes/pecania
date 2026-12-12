# Checking two overlapping patches on the GPU

This Phase 4.0 experiment uses two [flat meshes](../README.md) per
surface. Run it on a GPU with the same runtime as the other examples.

```sh
cargo run --release --locked --no-default-features --features flat-gpu --example patch_pair
cargo test --release --locked --no-default-features --features flat-gpu --example patch_pair -- --include-ignored
```

## What the checks establish

The [input](../examples/patch_pair.rs) is a strip of four by three
cells. Each patch owns faces in two columns and holds one more column of
faces across the seam. This overlap is the *ribbon*. The right patch
renumbers vertices and faces in reverse and rotates triangle corners.
The global mesh has 20 vertices, 43 edges and 24 faces. The two copies
of a shared triangle may use different local row numbers.

The host supplies trusted, disjoint dense batch ranges, a matching
full-capacity array of records and small global counts per surface.
Each live row has four words. These store global ID, owner side, revision
and a payload. The payload holds vertex coordinates in half-cell units,
a physical boundary bit and feature label for an edge, or a face material.
IDs are local to a surface and a dimension. Spare rows have no meaning.

1. Run the strict simplicial validator on each patch in an earlier
   dispatch. Every local triangle must include its edges and vertices.
   Even an outer ribbon vertex must have a connected fan or be isolated.
   Never change the input between validation and inspection.
2. [Inspect the pair](../examples/shaders/patch_pair.wesl) with one group
   per surface. Check current revisions, each ID range and uniqueness
   within each side. Shared IDs must agree in all four fields. Match
   unordered edge endpoints and oriented face cycles of both vertices
   and edges. Rotations match and reflections fail.
3. Count owners with a Nibe reduction. A row with no copy on the other
   side must be owned locally. With exactly two sides, a valid owner
   and matching copies imply one owner per present ID. If the total
   equals the sum of the three trusted counts, no ID can be missing.
   This reasoning assumes small counts whose sum fits in u32.
4. Require every edge at both endpoint owners and every triangle at
   all of its vertex and edge owners. Thus an owner sees the full
   neighborhood. Local validation there rules out a disconnected fan,
   two edges for one vertex pair, duplicate faces, or inconsistent
   winding across a shared edge, even under different IDs.
5. At the edge owner and the owners of its endpoints, a local boundary
   must be a true surface boundary. Elsewhere an interior edge may have
   just one face at a ribbon cut. A physical boundary always has one.

| Bit | Failure |
| ---: | --- |
| 1 | Local validation or descriptor check failed |
| 2 | Revision differs from expected snapshot |
| 4 | ID, owner, uniqueness or coverage failure |
| 8 | Copies disagree |
| 16 | Incomplete owner neighborhood |
| 32 | Physical boundary and local cut disagree |
| 64 | Insufficient collective scratch |

The Metal tests at 1, 3, 64, 128 and 256 lanes include swapped edge
identities, reversed cycles, stale copies, wrong labels, a missing ribbon,
an orphan face and live-looking spare rows. Two additional tests in the
same batch distinguish an agreed transfer to an eligible owner from
assigning two IDs to one edge and adjusting the counts to match.

These checks establish consistency of the **given** snapshot. Coordinated
changes on both sides and a wrong value present only once can pass.
An independent reconstruction is needed to test preservation across
edits. The checker allows disconnected components and isolated vertices.
It does not certify an embedding, infer intended ownership, or accept
ribbons with disconnected local fans. The linear searches make a full
check quadratic. The layout contract and the two-side assumption are
essential. Do not apply this checker to arbitrary imported descriptors
or to a mesh with a third replica.

## Coordination choice

[Mahmoud, Porumbescu and Owens](https://escholarship.org/content/qt1sm051d2/qt1sm051d2_noSplash_29b4474356c298d75bce47ae1ac1f7c7.pdf#page=9)
group changes into nonconflicting cavities. A CUDA block owns a patch,
attempts to acquire neighbors when required, and can reschedule work
on contention. Grouping requests to a given neighbor amortizes the
cost. Keep that locality and explicit conflict set.

For portable WGSL, use bids for exclusive patch ownership in a dispatch
before changing topology. [WGSL barriers synchronize one workgroup and
atomics have relaxed memory semantics](https://www.w3.org/TR/WGSL/#memory-model).
An atomic claim by itself cannot publish the preceding ordinary writes
of another group. [WebGPU gives each dispatch its own usage scope](https://www.w3.org/TR/webgpu/#synchronization).
Use ordered passes for claims, edits and publication. Avoid waiting for
another group's progress inside a workgroup.

This choice has a cost. The [legacy measurements](../ROADMAP.md#legacy-patch-code-record)
on 524 K faces show 43–52 ms of cross-patch work on input-order meshes
even after tuning cleanup. Repeatedly visiting every candidate is
expensive. Benchmark sparse resubmission of losers and batching multiple
changes inside one claimed patch before selecting a general scheduler.
The two-patch case alone cannot decide throughput, slicing, or the
switchover point for large meshes.
