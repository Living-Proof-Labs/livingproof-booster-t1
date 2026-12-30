# SPDX-License-Identifier: Apache-2.0
"""Prepare the installed Booster T1 release in a new, writable directory.

Pinned upstream assets are bundled at build time and materialized strictly offline
with world-readable modes so a different container user (such as the verifier) can
read and traverse the prepared tree.
"""

from __future__ import annotations

import argparse
import os
import shutil
import site
import stat
import sysconfig
from pathlib import Path

from lpl_t1 import _BUNDLED_ROOT, _PACKAGE, BUNDLED_ASSETS, RUNTIME_ROOT_ENV
from lpl_t1.pins import load_pins, materialize, validate_bundled_assets


def _writable_destination(destination: Path, *, file: bool = False) -> Path:
    root = destination.expanduser()
    if not root.is_absolute():
        root = Path.cwd() / root
    if ".." in root.parts:
        raise ValueError("The runtime destination cannot contain '..' components")

    installed = {
        _PACKAGE.resolve(),
        _BUNDLED_ROOT.resolve(),
        BUNDLED_ASSETS.resolve(),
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
    """Let users other than the one who prepared ``root`` traverse and read its files."""
    if not root.is_dir():
        return
    for directory, _dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(directory)
        mode = current.lstat().st_mode
        if stat.S_ISLNK(mode):
            continue
        current.chmod(stat.S_IMODE(mode) | 0o755)
        for name in filenames:
            path = current / name
            file_mode = path.lstat().st_mode
            if stat.S_ISREG(file_mode):
                path.chmod(stat.S_IMODE(file_mode) | 0o644)


def _copy_runtime_data(bundle: Path, root: Path) -> None:
    """Copy regular first-party files from ``bundle`` into ``root``, refusing symlinks."""
    for directory, dirnames, filenames in os.walk(bundle, followlinks=False):
        current = Path(directory)
        for dirname in dirnames:
            sub = current / dirname
            if sub.is_symlink():
                raise ValueError(
                    f"Unsafe runtime bundle directory {sub}: expected a real directory"
                )
        rel_dir = current.relative_to(bundle)
        target_dir = root / rel_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        for name in filenames:
            src = current / name
            if not stat.S_ISREG(src.lstat().st_mode):
                raise ValueError(f"Unsafe runtime bundle entry {src}: expected a regular file")
            shutil.copyfile(src, target_dir / name)


def _validate_groups(manifest: dict, groups: list[str] | None) -> None:
    if not groups:
        return
    wanted = list(dict.fromkeys(groups))
    unknown = [name for name in wanted if name not in manifest["groups"]]
    if unknown:
        raise ValueError(f"Unknown pin group(s): {', '.join(unknown)}")


def prepare(destination: Path, *, fetch: bool = False, groups: list[str] | None = None) -> Path:
    """Copy first-party inputs and materialize checksum-verified assets strictly offline.

    ``fetch`` and ``groups`` are retained solely as compatibility parameters for existing
    callers; no network calls are made, and every bundled group is materialized offline.
    Unknown group names still raise ``ValueError``.
    """
    del fetch
    if _BUNDLED_ROOT.is_symlink() or not _BUNDLED_ROOT.is_dir():
        raise RuntimeError("This command requires a T1 wheel or source-archive installation")
    root = _writable_destination(destination)
    manifest_path = _BUNDLED_ROOT / "pins.json"
    manifest = load_pins(_BUNDLED_ROOT, manifest_path=manifest_path)
    _validate_groups(manifest, groups)
    validate_bundled_assets(BUNDLED_ASSETS, manifest_path)
    root.mkdir(parents=True, exist_ok=False)
    try:
        _copy_runtime_data(_BUNDLED_ROOT, root)
        materialize(root, BUNDLED_ASSETS, manifest_path=manifest_path)
        _share_runtime(root)
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise
    return root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "destination", type=Path, help="New directory; existing files are left in place"
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Deprecated compatibility flag; pinned assets are bundled and materialized offline",
    )
    parser.add_argument(
        "--group",
        action="append",
        default=None,
        help="Deprecated compatibility flag (repeatable); validated against pins.json; all bundled groups are materialized offline",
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
