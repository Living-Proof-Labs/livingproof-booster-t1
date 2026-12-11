# SPDX-License-Identifier: Apache-2.0
"""Prepare the installed Booster T1 release in a new, writable directory.

Downloads are created with ``tempfile.mkstemp``, which is mode 0600, and replacing
the destination keeps that mode. The job image runs this command as root and the
verifier runs as the host user, so the prepared tree is then made readable and
traversable by other users.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import site
import stat
import sysconfig

from lpl_t1 import RUNTIME_ROOT_ENV, _BUNDLED_ROOT, _PACKAGE


def _writable_destination(destination: Path, *, file: bool = False) -> Path:
    root = destination.expanduser()
    if not root.is_absolute():
        root = Path.cwd() / root
    if ".." in root.parts:
        raise ValueError("The runtime destination cannot contain '..' components")

    installed = {
        _PACKAGE.resolve(),
        _BUNDLED_ROOT.resolve(),
        Path(sysconfig.get_path("purelib")).resolve(),
        Path(sysconfig.get_path("platlib")).resolve(),
        Path(site.getusersitepackages()).resolve(),
    }
    if any(root.is_relative_to(directory) for directory in installed):
        raise ValueError(
            "The runtime destination must be outside the installed package and site-packages"
        )

    # Do not resolve the requested path: that would conceal symlink components.
    for part in (*reversed(root.parents), root):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        if file and part == root:
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError(f"Unsafe output file {part}: expected an unaliased regular file")
        elif not stat.S_ISDIR(info.st_mode):
            raise ValueError(
                f"Unsafe runtime destination component {part}: expected a real directory"
            )
    return root


def _share_runtime(root: Path) -> None:
    """Let a user other than the one who prepared ``root`` read it.

    Files gain world read. Directories gain world execute, so they can be
    traversed. A directory that is already world-writable, such as the model
    cache, stays that way.
    """
    root = Path(root)
    if not root.is_dir():
        return
    for directory, _dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(directory)
        if current.is_symlink():
            continue
        current.chmod(current.stat().st_mode | 0o755)
        for name in filenames:
            path = current / name
            if path.is_symlink():
                continue
            mode = path.lstat().st_mode
            if stat.S_ISREG(mode):
                path.chmod(mode | 0o644)


def _fetch(root: Path, groups: list[str] | None) -> None:
    """Download pinned groups. ``None`` downloads every group in ``pins.json``."""
    from lpl_t1 import pins

    if not groups:
        pins.fetch(root)
        return
    wanted = list(dict.fromkeys(groups))
    original = pins.load_pins

    def load(path: Path) -> dict:
        document = original(path)
        unknown = [name for name in wanted if name not in document["groups"]]
        if unknown:
            raise ValueError(f"Unknown pin group(s): {', '.join(unknown)}")
        selected = {
            name: document["groups"][name] for name in document["groups"] if name in set(wanted)
        }
        return {**document, "groups": selected}

    pins.load_pins = load
    try:
        pins.fetch(root)
    finally:
        pins.load_pins = original


def prepare(destination: Path, *, fetch: bool = False, groups: list[str] | None = None) -> Path:
    """Copy first-party inputs; network access is explicit and verifies the pinned bytes."""
    if not _BUNDLED_ROOT.is_dir():
        raise RuntimeError("This command requires a T1 wheel or source-archive installation")
    root = _writable_destination(destination)
    root.mkdir(parents=True, exist_ok=False)
    for asset in _BUNDLED_ROOT.rglob("*"):
        if asset.is_file():
            path = root / asset.relative_to(_BUNDLED_ROOT)
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(asset, path)
    if fetch:
        _fetch(root, groups)
    _share_runtime(root)
    return root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "destination", type=Path, help="New directory; existing files are left in place"
    )
    parser.add_argument(
        "--fetch", action="store_true", help="Download and verify pinned model and policy files"
    )
    parser.add_argument(
        "--group",
        action="append",
        default=None,
        help="Pin group to fetch (repeatable). Default: every group in pins.json",
    )
    args = parser.parse_args(argv)
    if args.group and not args.fetch:
        parser.error("--group requires --fetch")
    try:
        root = prepare(args.destination, fetch=args.fetch, groups=args.group)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Cannot prepare Booster T1: {error}\n")
    print(f"Set {RUNTIME_ROOT_ENV} to {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
