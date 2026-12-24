# Contributing to Pecania

Pecania is a WESL library of triangle mesh functions. A contribution should give
callers a useful operation, a clear account of when it is safe to use, and tests
that would fail if it were wrong.

Read these first when they apply to your change:

- [Calling conventions](calling.md) for local queries, local writes and collectives.
- [Workgroup parallelism](workgroup_parallelism.md) for how lanes share a mesh.
- [Numerical contract](numerical_contract.md) for any decision that depends on
  geometry, such as a sign, an ordering or a threshold.
- [Retired experiments](failed_experiments.md) before optimizing a Boolean.

Use the [roadmap](../ROADMAP.md) for planned work. Use the source to establish
what exists today.

## Set up a checkout

Keep `pecania`, `nibe`, `workgroup` and `niffer` side by side. The
[wesl.toml](../wesl.toml) file finds Nibe and workgroup by relative path, so a
git worktree must also sit beside them:

```sh
git worktree add -b my-change ../pecania-my-change
```

A worktree inside the repository, such as one under `.claude/worktrees/`, fails
with `no shader directory at .../nibe/shaders`.

Install [Niffer](https://github.com/phayes/niffer), which runs the shader tests,
and the tools that build the book:

```sh
cargo install --locked --path ../niffer
cargo install --locked mdbook@0.5.4 rust-script@0.36.0
```

The [check script](#check-your-change) also needs Python 3.11 or later, and its
shader suite needs Tint. Its GPU suite includes a test that requires a device
with 20 storage buffers per shader stage.

## Choose where the code goes

Put each module in the [domain](../README.md#modules) that matches its
subject, at `shaders/<domain>/<module>.wesl`. Add to an existing module when the
new function serves the same purpose. Avoid catch-all `utils` modules.

Domains must not depend on each other in a cycle. Today they import only these:

| Domain | Imports |
| --- | --- |
| `mesh`, `parallel` | no other domain |
| `geom`, `topology` | `mesh` |
| `surface` | `mesh`, `geom`, `topology` |
| `edit` | `mesh`, `geom`, `topology` |
| `spatial` | `mesh`, `parallel`, `geom`, `topology`, `surface`, `edit` |
| `simplification` | `mesh`, `parallel`, `geom`, `edit` |
| `meshlets` | `mesh`, `geom`, `edit` |
| `boolean` | `mesh`, `geom`, `topology`, `spatial` |
| `field` | `mesh`, `geom`, `spatial`, `boolean` |
| `remeshing` | `mesh`, `geom`, `topology`, `surface`, `edit` |
| `patches` | `topology` |

Treat a new dependency between domains as a design decision and mention it in
your change. Library modules never import from `kernels`.

Helpers shared by several modules but not meant for callers go in
`shaders/<domain>/internal/`. The reference leaves that folder out. Mark these
helpers `public` too, because WESL 0.6.0 requires it on anything shared between
modules when another package links Pecania.

## Reuse before writing

Search Pecania, then Nibe and workgroup, for an existing function. General
maths, bit operations, sorting, reductions and scans usually belong in Nibe. If
a function has nothing to do with meshes, suggest adding it there instead.

**Check Nibe imports against the pinned revision.** Niffer reads the sibling
Nibe checkout, while Cargo builds use the revision pinned in
[Cargo.toml](../Cargo.toml). A function that exists only in the newer checkout
passes every Niffer test and is still missing for Rust users. Cargo does not
report it unless a kernel uses it. For each Nibe module you import, confirm the
item exists at the pinned revision:

```sh
git -C ../nibe show <pinned-rev>:shaders/math/float/comparison.wesl
```

Raising the pin is a separate change that needs the full checks.

## Write a function

Decide what the function promises before writing it: its input domain, its
result, what happens at the edges, and who may call it.

- Import other Pecania modules as `package::domain::module`.
- Mark what callers use `public` and new helpers local to the module `private`.
  Many older helpers have no marker. Leave them as they are.
- Take storage buffers as pointer parameters and leave bindings to the kernels.
  Some `patches` passes and `boolean::verify` declare their own bindings, so
  follow the existing pattern when you extend those.
- Take `ctx: WorkgroupContext` as the last parameter of a collective.
- Name a whole-mesh operation with a verb and `_mesh`, such as `summarize_mesh`.
- In a new stored report, never let a zero `status` mean success, because an
  unwritten buffer reads as zero. A refusal must leave the mesh unchanged.
- Support the `mesh_read_only` feature, which makes the mesh pointer read-only.
  Functions that only read a mesh must compile with it. Put
  `@if(!mesh_read_only)` on functions that write one, and on the imports only
  they use. [mesh/quad.wesl](../shaders/mesh/quad.wesl) shows both kinds.

### Document it

The [reference](src/SUMMARY.md) is generated from these comments:

- `//!` at the top of the file says what the module is for. Make the first
  sentence name the operation and what it returns or changes. The module
  table shows that sentence on its own. Put dispatch and caller requirements
  after it. This applies to kernels too.
- `///` above each public declaration and field is for callers. Start with what
  the function returns or changes. Then give the preconditions, edge-case
  results and any refusal statuses.
- `//` is for people changing the code. Implementation and design notes belong
  here, and the reference leaves them out.

A collective must also document:

- That every lane calls it, in uniform control flow.
- How many scratch words it needs.
- Which barriers it performs, and which the caller must add.

Use short sentences and describe current behavior only.

For each shader folder, write `docs/overviews/<folder>.md`, including nested
folders such as `docs/overviews/kernels/mesh.md`. Start with a title, define
the subject and give a concrete example of when to use it. Mention size
limits when they affect the choice. Link relevant terms inline to Wikipedia
after checking the articles.

Under `## Modules`, list each documented entry once in the order readers
will need it. Write `- name` for a module and `- name — description` for a
subfolder. The generator checks the list and turns it into a table.
Start a new `##` section after the list for usage examples. Keep examples
short and compile them. Write links relative to the generated page in
`docs/src/reference/`. See [remeshing](overviews/remeshing.md) and
[kernels](overviews/kernels.md).

Longer guides live in `docs/`. The generator copies the ones listed in `GUIDES`
in [build_docs.rs](scripts/build_docs.rs) into the book and adjusts their
links. In the README, link to a guide's book page.

## Test it

Put tests in `tests/niffer/<domain>/<module>.test.wesl` and import the library
through `pecania::`. Name each test function `test_...` and give its expected
result with `@expects(...)`. Niffer's [README](https://github.com/phayes/niffer#write-tests)
explains the test format, storage buffers and multi-step dispatches. For
examples, see the [triangle tests](../tests/niffer/geom/triangle.test.wesl) for
plain functions and the [summary tests](../tests/niffer/mesh/summary.test.wesl)
for a collective. Shared mesh setup is in
[support/mesh.test.wesl](../tests/niffer/support/mesh.test.wesl).

**Call every new public function from a test.** Linking drops unused functions
before they are checked, so a function nobody calls can contain a type error and
still pass both `niffer check` and `cargo build`.

**Make each test able to fail.**

- Compare with literal values or an independent closed form. Never compare a
  function with the call it delegates to, or take the expected value from the
  result being checked.
- Don't assert what WGSL already guarantees, such as `lane < WORKGROUP_SIZE`.
- GPU output alone cannot establish an expected answer. Compute larger fixtures
  independently and record their source in the
  [fixture notes](../tests/fixtures/README.md).

**Cover the edges of the contract.** For mesh operations, consider an empty
mesh, an isolated vertex, a boundary, a closed mesh, exhausted capacity and a
refused descriptor. Collective tests take `ctx: WorkgroupContext` and run at 1,
3, 64, 128 and 256 lanes. Check that a collective releases its scratch and
leaves the caller's scratch intact. Explain any floating-point tolerance.

Use a consumer in `tests/shaders/` when you need an entry point or a compile
feature that a Niffer test cannot express. It compiles but never runs. To
compile it with features such as `mesh_read_only`, list it under a variant in
[niffer.toml](../niffer.toml). A listed consumer compiles only in the variants
that name it.

Run one module's tests by filtering on its path:

```sh
niffer check
niffer test mesh::summary::
```

Tests left out by the filter are counted as `skipped`. Check that the `passed`
count covers the tests you meant to run.

## Add a kernel

Most functions don't need a kernel. Add one only when Rust callers need a
ready-made pass. A kernel has three parts that must land together:

1. The entry point in `shaders/kernels/<domain>/<module>.wesl`. Keep it thin:
   bindings, bounds checks and one call into the library.
2. A row in [src/kernels.rs](../src/kernels.rs) naming `domain::module`, with
   `.variant` when the same module is linked with different features. The
   comment there explains each column.
3. A host binding in `src/workgroup/gpu/` that uses it, with a GPU test. An
   unused row fails Clippy because its `Kernel` variant is never constructed.

`python3 tools/check.py shaders` fails if a kernel file has no row. The Rust
tests check each row's access modes and memory use against the linked shader.

GPU tests written in Rust are marked `#[ignore]`, so `python3 tools/check.py rust`
skips them. Run yours by name:

```sh
cargo test --locked --release --features workgroup-gpu --all-targets -- --ignored <test_name>
```

## Check your change

For documentation-only edits, check the diff and the affected links. Otherwise
run all three suites:

```sh
python3 tools/check.py shaders
python3 tools/check.py gpu
python3 tools/check.py rust
```

Then regenerate the book's pages and commit the result. Never edit
`docs/src/reference/`, `docs/src/guides/` or `docs/src/SUMMARY.md` by hand.

```sh
rust-script docs/scripts/build_docs.rs
mdbook build docs
```

Open `target/book/index.html` to read the result, or run `mdbook serve docs`.

When you add or rename a domain, also update the README's module table and the
import table above.

Report which checks ran, which could not, and the GPU adapter and backend. No
CI job runs these suites. If a correct test fails because of a compiler or
driver bug, keep the test and report the bug. Don't work around it or loosen the
test. See [known driver issues](known_issues.md) for exceptions the maintainer
has approved.

## Reuse code with its provenance intact

Pecania is licensed under either the [MIT license](../LICENSE-MIT) or the
[Apache License, Version 2.0](../LICENSE-APACHE), at the user's option. Unless
you explicitly state otherwise, any contribution you intentionally submit for
inclusion in Pecania, as defined in the Apache-2.0 license, is licensed the same
way, without any additional terms or conditions.

Before porting an implementation, check that its license is compatible with
offering Pecania under both licenses, and add the required notice to
[THIRD_PARTY_NOTICES](../THIRD_PARTY_NOTICES). Reading a paper or another
library for ideas is fine. Copying its code without its notice is not.
