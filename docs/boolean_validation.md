# Choosing a validation workgroup size

The optional Rust runtime sizes self-contact and orientation checks to
the job. On an Apple M1 Max this saved 41% on a dense pocket cut and
24% on a 64-sided bore. Forcing 256 lanes everywhere made a batch of
64 tiny cuts 34–35% slower. The new policy kept that batch within 2%
of its previous time. All checks still run with one workgroup per mesh per
stage, including final certification.

## How the runtime chooses

- Each [capture](../src/workgroup/gpu/prepared.rs) tracks the largest
  indexed face capacity of any one mesh in the batch, capped by the
  preparation limit. One pipeline serves the whole batch. Count every
  mesh slot, including empty or failed jobs and both outputs of each XOR.
- Cap the face capacity at 256 for up to six meshes or 128 for **seven or
  more meshes**. Then round up to 64, 128 or 256 lanes. For example,
  a 512-face reservation selects 256 lanes for one mesh and 128 lanes
  for eight. A batch of 12-face reservations uses 64. For a Boolean
  or field output, the capacity is already known before launch. No GPU
  readback or estimate of the live count is needed.
- [Output checks](mesh_validation.md) on indexed meshes follow the same rule
  with their own slot count and face capacity. Seven or more slots with
  room for at most 768 faces each always use 64 lanes.
- Respect the device limits on group size in X, invocations and
  workgroup memory. Fall back to a smaller width as needed. Setup fails
  if even 64 cannot run. Cache each stage and width separately on the
  runtime.
- [Fragment verification](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_verification.md) already used the
  widest supported group up to 256 lanes per pair. It keeps that policy.
  Classification still uses 64. No shader, predicate or tolerance changed.

Budgets still apply **per lane**. Changing the width redistributes whole
faces and can change which meshes finish under a tight limit. Exhaustion
still refuses the mesh and discards partial counts. Output checks differ:
their report keeps any defects already found. A successful check
covers every live face. See [contact limits](triangle_contact.md#check-a-whole-capture)
and [orientation limits](solid_queries.md).
