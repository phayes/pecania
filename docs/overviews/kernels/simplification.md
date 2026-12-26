# Simplification kernels

These kernels [reduce triangle counts](../simplification.md) in place.
`Runtime::simplify` runs them in the order that the module
`simplification::batch` describes. Every dispatch covers all index ranges,
so one large mesh runs as widely as many small ones.

`batch_prepare` and `batch_shape` run at the start. Each round lists the
triangles around every position with `batch_fan`, prices merges with
`batch_pick`, selects those that can go ahead together with `batch_choose`
and carries them out with `batch_apply`. `batch_scan` adds up counts between
these steps. `batch_fit` moves the remaining vertices if you ask for it. At the end,
`batch_publish` writes the remaining triangles at the start of each range.

## Modules

- batch_prepare
- batch_scan
- batch_fan
- batch_shape
- batch_pick
- batch_choose
- batch_apply
- batch_fit
- batch_publish
