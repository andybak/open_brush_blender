"""Build the add-on as Blender extensions with wgpu included, one zip per platform.

    python tools/build_extension.py --blender /path/to/blender --output-dir dist

Packages the last commit, so uncommitted files are left out. The wheels in wheels.txt are downloaded
from PyPI, checked, and kept in --wheel-dir for next time.
"""

import argparse
import hashlib
import io
import re
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLATFORMS = ("windows-x64", "windows-arm64", "macos-arm64", "macos-x64", "linux-x64")


def fetch_wheels(folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    wheels = []
    for line in (ROOT / "tools" / "wheels.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        digest, url = line.split()
        path = folder / url.rpartition("/")[2]
        if not path.exists():
            print(f"Downloading {path.name}")
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() == digest:
                path.write_bytes(data)
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{path.name} doesn't match its checksum in wheels.txt")
        wheels.append(path)
    return wheels


def build(blender: str, output_dir: Path, wheel_dir: Path, version: str | None = None) -> None:
    wheels = fetch_wheels(wheel_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp)
        archive = subprocess.run(["git", "archive", "HEAD"], cwd=ROOT, check=True, capture_output=True).stdout
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(source, filter="data")
        # third_party isn't packaged, but the brushes and textures taken from it are
        shutil.copy(source / "third_party" / "open-brush-stroke-gen-only" / "LICENSE",
                    source / "LICENSE-open-brush.txt")
        (source / "wheels").mkdir()
        for wheel in wheels:
            shutil.copy(wheel, source / "wheels")

        def toml_list(name, items):
            return f"{name} = [\n" + "".join(f'  "{item}",\n' for item in items) + "]\n\n"

        manifest = source / "blender_manifest.toml"
        text = manifest.read_text(encoding="utf-8")
        assert text.count("[build]\n") == 1
        if version:
            text, count = re.subn(r'(?m)^version = ".*"', f'version = "{version}"', text)
            assert count == 1
        lists = toml_list("platforms", PLATFORMS) + toml_list("wheels", [f"./wheels/{w.name}" for w in wheels])
        manifest.write_text(text.replace("[build]\n", lists + "[build]\n"), encoding="utf-8")
        subprocess.run([blender, "--factory-startup", "--command", "extension", "build", "--split-platforms",
                        "--source-dir", str(source), "--output-dir", str(output_dir.resolve())], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--blender", default="blender", help="Blender 4.5 or later")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist")
    parser.add_argument("--wheel-dir", type=Path, default=ROOT / "dist" / "wheels")
    parser.add_argument("--version", help="Use this instead of the version in blender_manifest.toml")
    args = parser.parse_args()
    build(args.blender, args.output_dir, args.wheel_dir, args.version)