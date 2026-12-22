---
name: add-functions
description: Add functions to the Pecania shader library, as new modules or as additions to existing modules. A coordinator assigns each worker one module (new or existing) in its own worktree, reviews each commit with an Opus agent as second reviewer, merges the approved work, then runs the full checks and a deduplication sweep. Use when asked to add one or more library modules or kernels, to add functions to an existing module, or to work through module items on the roadmap.
---

# Adding functions to the library

You are the coordinator. You assign work, review it, and integrate it. Workers
design and write the functions. Never push.

**Arguments:** a list of modules or functions to add, or a request to pick some
from the roadmap (`ROADMAP.md` and the `docs/roadmap_*.md` files). If neither is
given, ask.

Read `docs/contributing.md` before you start. It holds the rules for placement,
documentation, tests and checks. This skill covers only the workflow.

## 1. Assign

Record the current branch, its commit, and any uncommitted changes. Worktrees
start from a commit, so workers will not see uncommitted work. If any of it
affects an assignment, ask the user before going on.

Split the request into assignments. An assignment is a small number of related
functions in one module: a new module, or additions to one existing module.

For each one, settle:

- **Domain.** Pick it from the README's module table. If the work needs a new
  domain, or a new dependency between domains, ask the user first.
- **Home.** If the functions have nothing to do with meshes, tell the user they
  may belong in Nibe, and ask.
- **Kernel or not.** Assign a kernel only when the user or the roadmap entry
  asks for a ready-made pass or a Rust API. A kernel includes its row in
  `src/kernels.rs`, its host binding and its GPU test.

Assignments in one run must not depend on each other (including by needing the
same new helper), and no two may share a module. If the request has such a
dependency, tell the user which modules are involved and why, and ask before
starting any affected worker.

Kernel assignments all edit `src/kernels.rs` and often the same files in
`src/workgroup/`. Run them one at a time, and create the next kernel worktree
only after the previous kernel has merged. They can run alongside assignments
that touch only library modules.

Run at most **6** workers at a time. Queue the rest and start one as each slot
frees.

## 2. Start workers

Each worker is a full session of its own that the user can open, watch, and talk
to directly. Do not use subagents (the Agent tool) for workers.

First create the worktree yourself, beside this checkout. The desktop app's own
worktrees are nested inside the repository, where `wesl.toml` cannot find Nibe
and workgroup:

```sh
git worktree add -b add-<name> ../pecania-<name>
```

Then call `mcp__ccd_session__start_session` once per worker with:

- `initiation: "user_asked"` and `context: "fresh"`
- `cwd`: the absolute path of that worktree
- `use_worktree: false`, so the session uses that folder as it is
- `title`: the assignment in under 60 characters
- `name`: a short handle of at most 24 lowercase letters, digits and hyphens
- `model`: see below
- `background`: the overall request and how this piece fits, in at least 80
  characters
- `prompt`: the brief below

The app may ask the user to trust each new folder before the session starts, so
tell them to expect it. If the tool is missing or refuses the folder, stop and
tell the user.

Choose each worker's model from the difficulty of its assignment, and always
pass it. A worker started without one inherits yours, which can cost far more
than the work needs.

- **Opus** for fairly straightforward work: known formulas, local queries,
  additions that follow an existing pattern in the module.
- **Fable** for more difficult work: new algorithms, collectives, concurrent
  edits, exact predicates, and subtle numerical or synchronization contracts.

A worker cannot use a more capable model than yours. If an assignment calls for
Fable and you are running on a lesser model, tell the user before starting it.
Tell the user which model each worker runs on.

The user may steer a worker themself. Treat a worker's latest commit and report
as the truth, even where they differ from the assignment you gave.

### Worker brief

Fill in the assignment. Pass on only the topic, the functions wanted, and the
source of the request (the roadmap entry, or the user's words). If the user
asked for a port of a specific implementation, say so and drop the rule against
looking at other implementations for that source. The worker must then follow
"Reuse code with its provenance intact" in the contributor guide.

> You are adding functions to Pecania, working alone in your own worktree at
> <worktree path>, on branch <branch>. They go in one module: a new one, or the
> existing one your assignment names. Do not start other workers, merge or push.
>
> **Assignment:** <topic, domain, functions wanted, source of the request, the
> existing module if the functions extend one, and whether a kernel is included>
>
> Other work happening right now, which you must stay clear of:
> <the other workers' assignments>
>
> Read `AGENTS.md` and `docs/contributing.md` first, then the guides they link
> that apply to your work.
>
> You decide the function names and the contract, and for a new module its name.
> Search Pecania, Nibe (`../nibe/shaders`) and workgroup first, so you do not
> duplicate something that exists and so your names fit their neighbours. Check
> that anything you import from Nibe exists at the revision pinned in
> `Cargo.toml`.
>
> **Do not look up other implementations.** Write the first version from the
> contributor guide, Pecania, Nibe, workgroup and your own knowledge. No web
> search, no reading other libraries' source, including `prior_art/`. This keeps
> the licensing clean. You will be asked to look at prior art later.
>
> **Files you may change:**
>
> - your module and its tests, `tests/niffer/<domain>/<module>.test.wesl`
> - a new helper module in your domain's `internal/` folder, if you need one
> - new fixtures in `tests/fixtures/` and new consumers in `tests/shaders/`, with
>   the lines they need in `niffer.toml` and the fixtures README. Only add lines
>   to those two files.
> - for a kernel: the kernel file, its row in `src/kernels.rs`, its host binding
>   in `src/workgroup/` and its GPU test
> - for a port: the notice in `THIRD_PARTY_NOTICES`
>
> Do not edit `tests/niffer/support/`, which other tests share. Do not regenerate
> `docs/src/`. The coordinator does that once, after merging.
>
> You may ask the coordinator to expand your assignment, including a move to
> another module, changes to an existing public API or contract, or edits to
> shared tests, Rust or docs. Describe the change, why it
> helps, which files it affects and any impact on other workers. Wait for
> explicit approval before making that change. Continue independent work in
> scope.
>
> **Checks:** run `niffer check`, then `niffer test` filtered to your module, for
> example `niffer test mesh::summary::`. For an existing module, also run every
> other test file that imports it. Search `tests/niffer/` for its path to find
> them. If you added a kernel, also run `python3 tools/check.py rust`, then your
> Rust GPU test by name as "Add a kernel" in the guide shows, because the suite
> skips it. Do not run the other suites. Filtered-out tests are counted as
> `skipped`, so check that the `passed` count covers your tests. If a GPU test
> fails unexpectedly, run it once more on its own, because other workers share
> the GPU, and report both results.
>
> If you hit a bug in Pecania, Nibe, workgroup, the toolchain or the platform,
> stop and report it. Do not work around it or weaken a test.
>
> When the work is done, commit it in your worktree as a single commit whose
> message ends with your usual attribution line. Amend that commit for later
> changes. Finish with a report. Put the commit hash on the first line, because
> the coordinator sees only the start of your message. Then give:
>
> - the module path, whether it is new or existing, and the public functions
>   you added
> - each Nibe item you import, and that you checked it at the pin
> - the exact test commands you ran, their results, and the GPU adapter and
>   backend
> - anything you could not do, and anything you are unsure of

### Requests to expand an assignment

Relay every request and its rationale to the user. Check for conflicts with
other assignments and ask a read-only Codex agent for an independent decision on
the specific proposal.

If you and Codex both explicitly approve the same scope, tell the user what you
approved and let the worker proceed without waiting for a reply. Otherwise,
including when Codex is unavailable, ask the user to decide and keep the
proposed change on hold. Respect any limits the user has set. Send the decision
to the worker's session with `SendMessage`, update affected assignments before
edits begin, and review the resulting diff as usual.

## 3. Review each commit

Handle each worker as it reports. Its report reaches you as a short note that
may be cut off, so rely on the commit itself, and ask the worker for anything
the note leaves out.

**Start the prior-art pass.** As soon as a worker reports its hash, send it this
with `SendMessage`, so it works while you review:

> Your commit is under review. Now look up how other implementations handle
> these functions, and note any ideas that would improve yours: better
> algorithms, edge cases you missed, sharper contracts, more useful tests. Use
> what you find for ideas only. Do not copy code, and do not edit anything yet.
> Report the ideas with their sources and each source's licence.

**Get the other reviews.** Start these at the same time, and read the commit
yourself while they run:

- **Opus, always.** Start a fresh agent with the Agent tool and
  `model: "opus"`, using the brief below. Do not give it your own findings, so
  that its review stays independent. If the agent cannot run, tell the user.
  Do not approve the commit on your review alone.
- **Codex, if its subagents are available.** Give a read-only Codex agent the
  same brief.

> Review commit <hash> in the worktree <path>. It adds <functions> to Pecania, a
> WESL library for GPU triangle meshes. Read `docs/contributing.md` there first,
> then the commit (`git show <hash>`), then as much surrounding code as you need.
> Do not edit files, commit, or change git state. You may run `niffer check` and
> filtered `niffer test` commands.
>
> <the review list below>
>
> Report each finding with its file and line, a concrete case that goes wrong,
> and how sure you are. Say so if you find nothing. Do not pad the list.

**Review for:**

- A contract that states the domain, result and failure cases, and an
  implementation that keeps it at the edges.
- Concurrency: disjoint writes, the barriers it needs, uniform control flow
  around collectives, scratch released, and behavior at every lane count.
- Numerical decisions that follow `docs/numerical_contract.md` and refuse or
  fall back when a sign is uncertain.
- Tests that can fail, that call every new public function, and that check
  against independent expected values.
- Nibe imports that exist at the pinned revision.
- Names, domain, and comments that fit the library and the contributor guide.
- In an existing module: public functions and contracts that were already there
  are unchanged (unless you agreed otherwise), and its existing tests still run,
  pass, and were not weakened.
- Changes outside the files the worker was allowed to touch.
- Any other notable issues.

**Send findings back.** Check each reviewer's finding against the code before
passing it on. Combine the ones that hold with your own and with the prior-art
ideas worth adopting, and send them to the same worker with `SendMessage`. It
makes the changes, reruns its checks, amends its commit, and reports the new
hash. Review the new commit the same way (`git diff <old> <new>` shows what
changed), again with Opus.

Aim to approve within two rounds. A further round is fine when it is warranted,
such as a narrow fix that is clearly converging. If the work is not converging,
tell the user what is stuck and the outstanding findings, and ask how to
proceed.

## 4. Merge

As soon as a worker's work is approved, tell it to rebase its commit onto the
integration branch, resolve any conflicts, rerun its checks, and report the new
hash. Compare the two with `git range-diff '<old>^!' '<new>^!'`, which leaves out
the other merged modules. If more than context changed, review the result. Then, in the
main checkout, run `git merge --ff-only <worker branch>`. If that fails because
another module landed first, have the worker rebase again. Do not wait for the
other workers.

## 5. After everyone is done

Do this once, after every worker has finished and all approved work is merged.

1. **Deduplication sweep.** Compare the new and changed modules with each other,
   with the rest of Pecania, and with Nibe. Look for functions that do the same
   thing under different names, helpers repeated across modules, and test
   helpers that belong in `tests/niffer/support/`. Fix what you find, and have
   an Opus agent review that diff too.
2. Regenerate the reference with `rust-script docs/scripts/build_docs.rs` and
   build the book with `mdbook build docs`. Update the README's module table if
   a domain's contents changed noticeably.
3. Update the roadmap: remove or revise the entries that are now done.
4. Run every check under "Check your change" in `docs/contributing.md`. Run the
   three suites one after another, because they share the GPU and Cargo's build
   folder.
5. Commit the results on the integration branch, separately from the module
   commits.

If a check fails, fix it or report it. Never weaken a test to make it pass.

## 6. Report

Tell the user, per module: whether it landed, its path, whether it is new or
existing, the public functions added, who reviewed it (you, Opus and, if used,
Codex), and the adapter and backend its tests ran on.

Then list the checks run in step 5 with their results, what the deduplication
sweep changed, modules that did not land and why, and bugs workers stopped on.
List the commits made, and say that nothing was pushed.

Finally, list the worktrees and branches left in place, and ask before removing
any.
