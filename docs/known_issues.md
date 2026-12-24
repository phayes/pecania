# Known driver issues

We observed the first three issues on an NVIDIA RTX 3050 Laptop GPU with driver 621.47:
both Boolean issues on Vulkan and the uniform issue on Direct3D 12. We observed the last
one on an Apple M1 Max with Metal.

## The Boolean fallback can reject valid meshes on NVIDIA

When compiled on its own, the Boolean fallback rejected valid meshes with the status
`NoPair`. The complete one-dispatch Boolean gave the correct result on the same test.
The test also passed on an Apple M1 Max using Metal. We haven't tested other GPUs.

**What went wrong.** Each corner has a key with one slot per input mesh. In this loop
over corners, `k` identifies the corner and `side` selects the mesh at run time.

```wesl
p.key[k][side] = id;
```

For the first corner of each cut face, the driver wrote the vertex ID to the other
mesh's slot. As a result, neighbouring faces no longer matched.

**Status.** The issue is open. We haven't reported it to NVIDIA yet. We've only seen
it in a large shader. Two smaller examples with the same loop gave the correct result.
[Slang issue 14415](https://github.com/shader-slang/slang/issues/14415) describes
similar problems.

**What Pecania does.** The `side_key` function in
[`splitter.wesl`](../shaders/boolean/internal/splitter.wesl) builds the whole key so
the loop can store both slots in one step. The maintainer approved this exception to
the rule against working around driver bugs.

**What you can do.** If your shader gives different results on NVIDIA, check loops
that write to a vector component chosen at run time. Many such writes work correctly.
Compare the results with and without a whole-vector write before changing your shader.
For example, the loop above can store both slots at once.

```wesl
p.key[k] = select(vec2u(id, INVALID), vec2u(INVALID, id), side == 1u);
```

## The one-dispatch Boolean compiles slowly on NVIDIA

The first time a program uses the
[one-dispatch Boolean](boolean_dispatch.md#when-a-single-operation-is-known), the driver
takes about 8 to 10 minutes and uses up to 10 GB of memory to compile the shader.
The driver saves the compiled shader, so later runs start within seconds until the
shader or driver changes.

**What you can do.** To shorten the first run, use the
[separate passes](mesh_booleans.md#record-the-passes). Their shaders take well under
a minute to compile in total.

## Testing a uniform twice can skip code on NVIDIA with Direct3D 12

On Direct3D 12, our shader for building meshlets (small groups of triangles) produced
the correct result on the first run. Every later run produced only zeros. We used
version 1.8.2502 of the DXC shader compiler. The same shader worked on Vulkan and on
an Apple M1 Max using Metal. We haven't tested other GPUs or drivers.

**What went wrong.** The shader used `step.phase` to choose which phase to run.
This uniform has the same value for every thread in a dispatch. The condition
below reads that value twice. Starting with the second run, writes after the
`if` block had no effect.

```wesl
if step.phase == MEASURE || step.phase == MERGE {
    // Read the mesh and return.
}
// Read the same mesh buffers and write the result.
```

We reproduced the failure in a 20-line shader, but only when it read the same
buffers inside the `if` block and after it.

**Status.** The issue is open. We haven't reported it to NVIDIA yet.

**What Pecania does.** Pecania creates a separate pipeline for each phase of
[`arrange.wesl`](../shaders/kernels/meshlets/arrange.wesl). It sets the phase once
when creating the pipeline, so the shader no longer reads it from a uniform.
The maintainer approved this exception to the rule against working around driver bugs.

**What you can do.** If you get only zeros after the first run on Direct3D 12,
look for conditions that read the same uniform more than once. Try copying the
value to a local variable and using that variable in both comparisons. This also
gave the correct result in our tests.

## Early returns can change results on Metal

An unreleased version of `sees_meshlet` kept a meshlet that faces away from the camera. It
happened when a loop tested four meshlets and stored each answer, on an Apple M1 Max through
wgpu with strict math. With fast math, the same shader gave the correct result.

**What went wrong.** `sees_meshlet` calls a helper that had two early returns.

```wesl
if uneven { return false; }
if orthographic { return facing_along_the_view; }
return facing_from_the_camera;
```

Each value going into the helper was correct, but the combined answer for the first
meshlet was wrong. It didn't matter whether the inputs were constants or came from a buffer.
The usual culling loop, which lists the visible meshlets instead of storing every answer,
gave the correct result. The helper itself was not new. The error appeared only after we
rewrote the plane tests that run next to it.

**Status.** The issue is open, and we haven't reported it. We don't know if the cause is in
wgpu's shader compiler or in Metal. Metal code from the Tint compiler gave the correct
result. Nibe lists a
[similar issue](https://github.com/phayes/nibe/blob/master/docs/known_issues.md#early-returns-in-loops-on-apple-silicon),
but that one needs fast math.

**What Pecania does.** The `turned_away` function in
[`cull.wesl`](../shaders/meshlets/cull.wesl) returns one expression. The maintainer approved
this exception to the rule against working around driver bugs.

**What you can do.** If a function gives a wrong answer only when a loop calls it, try
replacing its early returns with `select`.
