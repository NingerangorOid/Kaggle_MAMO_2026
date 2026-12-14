#!/usr/bin/env python3
"""Create a source/result archive with a hard exclusion of company input data."""
import argparse
import hashlib
import os
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "venv", "local", "__pycache__", ".pytest_cache", ".ipynb_checkpoints"}
SKIP_NAMES = {".env", "kaggle.json", "train.csv", "test.csv", "sample_submission.csv"}


def package(destination):
    destination = Path(destination).resolve()
    if destination.is_relative_to(ROOT):
        raise ValueError("Save the ZIP outside the repository folder.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    files = []
    for current, dirs, names in os.walk(ROOT):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for name in sorted(names):
            path = Path(current) / name
            relative = path.relative_to(ROOT)
            if name in SKIP_NAMES or path.suffix in {".pyc", ".pyo", ".log", ".zip"}:
                continue
            if relative.parts[0] == "data" and name not in {"README.md", ".gitkeep"}:
                continue
            if path.is_symlink():
                continue
            files.append(path)
    with ZipFile(destination, "w", ZIP_DEFLATED, compresslevel=9) as archive:
        for path in files:
            archive.write(path, Path(ROOT.name) / path.relative_to(ROOT))
    with ZipFile(destination) as archive:
        if archive.testzip() is not None:
            raise AssertionError("ZIP integrity check failed")
        for name in archive.namelist():
            parts = Path(name).parts
            if Path(name).name in SKIP_NAMES or any(p in SKIP_DIRS for p in parts):
                raise AssertionError(f"Forbidden archive entry: {name}")
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    print(f"ZIP OK: {len(files)} files, {destination.stat().st_size} bytes")
    print(f"SHA256: {digest}")
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT.parent / "MAMO_SKU_project.zip")
    args = parser.parse_args()
    package(args.output)
