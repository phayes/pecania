# Known driver issues

We observed both issues on an NVIDIA RTX 3050 Laptop GPU using Vulkan with driver
621.47.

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
