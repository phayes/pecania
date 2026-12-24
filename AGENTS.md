# Agent instructions

Before changing anything in this repository, read
[the contributor guide](docs/contributing.md) and follow it. It covers where
code goes, how to document and test it, and which checks to run.

These mistakes are easy to make because no tool reports them clearly:

- Worktrees must sit beside this checkout, such as `../pecania-<name>`. Nested
  worktrees cannot find Nibe or workgroup.
- A public function that no test calls is never type-checked.
- Niffer uses the sibling Nibe checkout and Cargo uses a pinned revision. Check
  that anything you import from Nibe exists at the pin.
- `docs/src/reference/`, `docs/src/guides/` and `docs/src/SUMMARY.md` are
  generated. Edit the comments in `shaders/` or the guides in `docs/` instead.

The [roadmap](ROADMAP.md) describes planned work. Use the source to establish
current behavior.
