# Simplification kernels

These kernels [reduce triangle counts](../simplification.md) in place.
`Runtime::simplify` prepares one job per index range. Each round gives
every active job one workgroup. The final pass writes the remaining
triangles at the start of each range.

## Modules

- start
- advance
- finish
