# Mesh Boolean kernels

These kernels construct [Boolean results](../boolean.md) for pairs of
solids. `Intersections::encode_one` can use `one_shot` for a single
operation. To share cuts between operations, use `Intersections::encode_pair`
and `PreparedPair::construct`.

The staged path runs from `candidates` through `index`. The seam passes
belong to `Intersections::match_seams`. Cleanup and repacking are optional.
`IndexedMesh::validate` checks indexed triangles. For the final solid
checks, use `prepare_geometry` followed by `IndexedPreparation::validate_solid`
on a Boolean result.

## Modules

- one_shot
- candidates
- seam_match
- seam_zip
- cuts
- corefine
- verify
- seam_resolve
- classify
- select
- index
- cleanup
- repack
- mesh_checks
- xor_captures
- xor_checks
- certify
