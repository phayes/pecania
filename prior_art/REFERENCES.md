# Reference implementations

## Direct mesh Booleans

Consult all four implementations before changing the Boolean pipeline.
These checkouts are independent of the production crate. Of the four,
only Manifold is approved for direct ports. Use the others for ideas and
comparison.

| Reference | Checkout | Study |
|---|---|---|
| CGAL | `/opt/cgal` | [Local refinement and adjacency](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_corefinement_study.md) |
| Manifold | `/opt/manifold` | [Classify before triangulating](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_manifold_study.md) |
| Trueform | `/opt/trueform` | [Reusable arrangement](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_trueform_study.md) |
| [BoolMesh 0.2.3](https://github.com/komietty/boolmesh/tree/951372ea556fd5418e7087dc6f728cb3f4bb4768) | `/opt/boolmesh` | [Single-precision Rust implementation and timings](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_boolmesh_study.md) |

BoolMesh is MPL-2.0. The historical comparison used a separate executable.

## Large render meshes and meshlets

[Phase 4](../ROADMAP.md#phase-4-large-render-meshes-and-meshlets) reads the
sources below. Each plan lists what it takes from them:
[graph partitioning](../docs/roadmap_graph_partitioning.md#prior-art),
[large meshes](../docs/roadmap_large_meshes.md#prior-art),
[general input](../docs/roadmap_general_input.md#prior-art),
[attributes](../docs/roadmap_attributes.md#prior-art),
[the simplifier](../docs/roadmap_simplifier.md#prior-art) and
[meshlets](../docs/roadmap_meshlets.md#prior-art).

Bevy, meshoptimizer and Manifold are approved for direct ports.
[Simplification](../docs/surface_simplification.md) and [meshlets](../docs/meshlets.md)
are ports of meshoptimizer's `simplifier.cpp`, `clusterizer.cpp`, `meshletutils.cpp`,
`partition.cpp`, `meshletcodec.cpp` and `clusterlod.h`. Each ported file names its source.

Pecania is offered under MIT or Apache-2.0, the licences Bevy and Nibe use.
Ported code keeps the notices its licence requires.

| Reference | Revision read | Licence | Status |
|---|---|---|---|
| [Bevy](https://github.com/bevyengine/bevy/tree/5c485c424a0834de2a701c85af364ec72367bb22/crates/bevy_pbr/src/meshlet) | `5c485c4` in `/opt/bevy` | MIT or Apache-2.0 | Approved for direct ports |
| [meshoptimizer](https://github.com/zeux/meshoptimizer/tree/67a14bf4845963b35b67f857234ab3baf62260d9) | `67a14bf`, version 1.3, used by the [reference tool](../tools/meshopt_reference/README.md) | [MIT](https://github.com/zeux/meshoptimizer/blob/67a14bf4845963b35b67f857234ab3baf62260d9/LICENSE.md) | Approved for direct ports |
| [Manifold](https://github.com/elalish/manifold/tree/6141fa33dc0f8581ca07c8e30a85c2002b4d5f69) | `6141fa3` in `/opt/manifold` | Apache-2.0 | Approved for direct ports |
| [Trueform](https://github.com/polydera/trueform/tree/9c39e59e9ded5a0c5941026930601a882f99aefe) | `9c39e59` in `/opt/trueform` | PolyForm Noncommercial 1.0.0, or a paid commercial agreement | Ideas only. Do not copy code. |
| [BoolMesh](https://github.com/komietty/boolmesh/tree/951372ea556fd5418e7087dc6f728cb3f4bb4768) | `951372e` in `/opt/boolmesh` | MPL-2.0 | Ideas only |
| [RXMesh](https://github.com/owensgroup/RXMesh/tree/3990228e91df0d5d2b5fcbf91827b3e92256f85d) | `3990228` in `prior_art/RXMesh` | BSD-2-Clause | Ideas only |
| [nv_cluster_builder](https://github.com/nvpro-samples/nv_cluster_builder/tree/2c5634b1b51e1fb2e43cfc630c590d6807372ce0) and [nv_cluster_lod_builder](https://github.com/nvpro-samples/nv_cluster_lod_builder/tree/e27f05a8cb3d4537f0fd4dd40f6f28d0fcd8fb7b) | `2c5634b` and `e27f05a`, no local checkout | Apache-2.0, archived | Ideas only |
| [vk_lod_clusters](https://github.com/nvpro-samples/vk_lod_clusters/tree/5da505b45074243de8656f8f05ae63b64cec2211) | `5da505b`, no local checkout | Apache-2.0 | Ideas only, for [keeping the area of leaves](../docs/meshlets.md#keep-leaves-and-needles-full) |
| [Jet-Partitioner](https://github.com/sandialabs/Jet-Partitioner/tree/9ca1fd0cee1bbb50f59557a787131633e768c2fb) | `9ca1fd0`, no local checkout | BSD-3-Clause | Ideas only |
| [Draco](https://github.com/google/draco/tree/d6c1acf366a9c8745e6f1e96d94c2ddcad279e21) | `d6c1acf`, no local checkout | Apache-2.0 | Ideas only |
| [libigl](https://github.com/libigl/libigl/tree/fef4d6da6a192c91eed6b269c3e9c420c495907a) | `fef4d6d`, no local checkout | MPL-2.0 | Ideas only |

The revisions without a local checkout are the upstream heads on
15 December 2026. Papers and articles are linked from the plans.

## Crater

- Source: https://github.com/UverseLabs/crater
- Revision read: `0d1ff8bb104cde9a50d7bc0fb4cfb14b7dd96da3`, no local checkout
- License: MIT
- Role: ideas for the [performance plan](../docs/roadmap_performance.md#prior-art). No code has been copied. A port would need its notice in `THIRD_PARTY_NOTICES`.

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
