# Reference implementations

## Direct mesh Booleans

Consult all four implementations before changing the Boolean pipeline.
These checkouts are independent of the production crate. Only Manifold
is approved for direct ports. Use the others for ideas and comparison.

| Reference | Checkout | Study |
|---|---|---|
| CGAL | `/opt/cgal` | [Local refinement and adjacency](https://github.com/phayes/mopmesh/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_corefinement_study.md) |
| Manifold | `/opt/manifold` | [Classify before triangulating](https://github.com/phayes/mopmesh/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_manifold_study.md) |
| Trueform | `/opt/trueform` | [Reusable arrangement](https://github.com/phayes/mopmesh/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_trueform_study.md) |
| [BoolMesh 0.2.3](https://github.com/komietty/boolmesh/tree/951372ea556fd5418e7087dc6f728cb3f4bb4768) | `/opt/boolmesh` | [Single-precision Rust implementation and timings](https://github.com/phayes/mopmesh/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_boolmesh_study.md) |

BoolMesh is MPL-2.0. The historical comparison used a separate executable.

## RXMesh

- Source: https://github.com/owensgroup/RXMesh
- Local checkout: `prior_art/RXMesh`
- Recorded revision: `3990228e91df0d5d2b5fcbf91827b3e92256f85d`
- License: BSD-2-Clause; original notice retained in the checkout and `THIRD_PARTY_NOTICES`.
- Role: patch/ribbon architecture and dynamic cavity prior art. CUDA reference execution has not been configured.

## Alum

[Alum 0.7.1](https://github.com/ranjeethmahankali/alum) served as a
connectivity reference before the CPU implementation was removed.
The original BSD-3-Clause notice remains in `THIRD_PARTY_NOTICES`.

## OpenMesh

- Official source: https://gitlab.vci.rwth-aachen.de:9000/OpenMesh/OpenMesh.git
- Local checkout: `prior_art/OpenMesh`
- Recorded revision: `ded6081c3eea2fea42970fb104ccc3bb824c0add` (reports version 11.0.0).
- CMake submodule: `3eada60fc5ecbc40e297783d43c07c69a57b2ae1`.
- License: BSD-3-Clause; original notice retained in the checkout and `THIRD_PARTY_NOTICES`.
- Role: secondary C++ reference and prior art. OpenMeshCore is independent of the shader library.

Reproduce the checkout in a fresh repository:

```sh
git clone https://gitlab.vci.rwth-aachen.de:9000/OpenMesh/OpenMesh.git prior_art/OpenMesh
git -C prior_art/OpenMesh checkout ded6081c3eea2fea42970fb104ccc3bb824c0add
git -C prior_art/OpenMesh submodule update --init --recursive
```

Build the optional reference without GUI applications:

```sh
cmake -S prior_art/OpenMesh -B target/openmesh -DBUILD_APPS=OFF -DOPENMESH_BUILD_UNIT_TESTS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build target/openmesh --target OpenMeshCore --parallel 4
```

The downloaded source trees remain independent Git checkouts; this project has
not converted them into top-level submodules. See the recorded revisions above
when reproducing the environment. Neither source tree is required for `cargo test`.
The source checkouts are ignored by the top-level repository; this reference
document is explicitly included.
