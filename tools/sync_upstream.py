"""Sync vendored openbrush package and extracted data from open-brush-stroke-gen-py.

    python3 tools/sync_upstream.py [--source /path/to/open-brush-stroke-gen-py]
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT.parent / "open-brush-stroke-gen-py"

IGNORE_PATTERNS = ("__pycache__", "*.pyc", ".DS_Store")


def _ignore(_directory: str, names: list[str]) -> set[str]:
    ignored = set()
    for name in names:
        if name in {"__pycache__", ".DS_Store"} or name.endswith(".pyc"):
            ignored.add(name)
    return ignored


def sync(source: Path) -> None:
    src_pkg = source / "src" / "openbrush"
    src_data = source / "data"
    if not src_pkg.is_dir():
        raise SystemExit(f"Source package directory not found: {src_pkg}")
    if not src_data.is_dir():
        raise SystemExit(f"Source data directory not found: {src_data}")

    dst_pkg = ROOT / "openbrush"
    dst_data = dst_pkg / "data"

    if dst_pkg.exists():
        shutil.rmtree(dst_pkg)
    shutil.copytree(src_pkg, dst_pkg, ignore=_ignore)
    shutil.copytree(src_data, dst_data, ignore=_ignore)

    py_count = sum(1 for _ in dst_pkg.rglob("*.py"))
    wgsl_count = sum(1 for _ in (dst_pkg / "render" / "shaders").glob("*.wgsl"))
    tex_count = sum(1 for _ in (dst_data / "textures").glob("*.png"))
    print(f"Synced openbrush from {source}: {py_count} .py files, {wgsl_count} .wgsl files, {tex_count} textures")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    args = ap.parse_args()
    sync(args.source.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
