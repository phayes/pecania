"""Resolve Nibe's repository-level WESL package from the locked Cargo graph."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def absolute_path(config, entry, path):
    if config.count(entry) != 1:
        raise ValueError(f"Expected one {entry} in Niffer or WESL settings for {path}")
    if not path.is_dir():
        raise FileNotFoundError(path)
    return config.replace(entry, json.dumps(str(path), ensure_ascii=False))


def run(args):
    packages = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--locked", "--format-version=1"], cwd=ROOT
    ))["packages"]
    config = (ROOT / "niffer.toml").read_text(encoding="utf-8")
    for name in ("nibe_gpu", "workgroup"):
        # Require an unambiguous package, like Niffer's Cargo resolver.
        matches = [p for p in packages if p["name"] == name]
        if len(matches) != 1:
            raise ValueError(f"Expected one locked {name} package, found {len(matches)}")
        crate = Path(matches[0]["manifest_path"]).parent
        # crates/nibe_gpu/build.rs packages the enclosing repository.
        library = crate.parents[1] if name == "nibe_gpu" else crate
        config = absolute_path(config, '{ cargo = "' + name + '" }', library / "shaders")

    # Keep test modes, overrides and required widths from the checkout.
    # Neither the working tree nor Cargo's cached sources need a symlink.
    config = absolute_path(config, '"tests/niffer"', ROOT / "tests/niffer")
    wesl = (ROOT / "wesl.toml").read_text(encoding="utf-8")
    wesl = absolute_path(wesl, '"shaders"', ROOT / "shaders")
    with tempfile.TemporaryDirectory(prefix="mopmesh-niffer-") as tmp:
        (Path(tmp) / "niffer.toml").write_text(config, encoding="utf-8")
        (Path(tmp) / "wesl.toml").write_text(wesl, encoding="utf-8")
        return subprocess.call(["niffer", "--config", tmp, *args])


if __name__ == "__main__":
    sys.exit(run(sys.argv[1:]))
