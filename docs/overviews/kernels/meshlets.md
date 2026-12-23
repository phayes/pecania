# Meshlet kernels

These kernels build [meshlets](../meshlets.md) from indexed triangles.
`Runtime::build_meshlets` arranges nearby triangles into chunks, then
builds the chunks in parallel. `Runtime::build_meshlet_lod` also gathers
and groups meshlets for [simplification](simplification.md). It gathers
the triangles again after locking shared positions.

For storage or streaming, `Runtime::encode_meshlets` measures and
compresses the lists. `Runtime::decode_meshlets` restores them.

## Modules

- arrange
- begin
- advance
- total
- copy
- finish
- gather
- link
- group
- lock
- measure
- encode
- decode
