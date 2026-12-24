# Simplification kernels

These kernels [reduce triangle counts](../simplification.md) in place.
`Runtime::simplify` prepares one job per index range. Each round gives
every active job one workgroup. The final pass writes the remaining
triangles at the start of each range.

`Runtime::simplify_in_patches` cuts one large mesh into patches with
`patch_sort`, `patch_borders` and `patch_jobs`. It runs the other three
kernels on every patch, then repeats with different cuts.

## Modules

- start
- advance
- finish
- patch_sort
- patch_borders
- patch_jobs
