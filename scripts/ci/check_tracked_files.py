#!/usr/bin/env python3
"""Fail if git tracks data, results, model binaries or credential files.

Usage::

    python scripts/ci/check_tracked_files.py           # checks `git ls-files`
    python scripts/ci/check_tracked_files.py PATH ...  # checks the given paths instead

The rules mirror ``.gitignore`` and CONTRIBUTING.md: the M5 data (``data/``), run outputs
(``results/``, except its ``.gitkeep``), model and array binaries, and credential files
(``.env`` and ``.env.*`` such as ``.env.aws``, ``kaggle.json``, Kaggle's
``access_token``, private keys) never belong in the repository. ``.gitignore`` keeps them
out of ``git add .``; this check also catches a forced add (``git add -f``).
"""

from __future__ import annotations

import argparse
import fnmatch
import subprocess  # nosec B404 - fixed git argv, never a shell
import sys
from collections.abc import Iterable, Sequence
from pathlib import PurePosixPath

ALLOWED = frozenset({"results/.gitkeep", ".env.example"})

FOLDERS = {
    "data/": "M5 data is downloaded, never committed (docs/data.md)",
    "results/": "run outputs are generated, never committed",
}

NAMES = {
    ".env": "environment file with account settings",
    ".env.*": "environment file with account settings (e.g. .env.aws)",
    "kaggle.json": "Kaggle API credentials",
    "access_token": "Kaggle API token",
    ".pypirc": "package index credentials",
    "credentials": "AWS or other credentials file",
    "id_rsa*": "SSH private key",
    "*.pem": "private key or certificate",
    "*.key": "private key",
}

SUFFIXES = {
    ".zip": "model archive (model.zip, best_model.zip)",
    ".pt": "PyTorch weights",
    ".pth": "PyTorch weights",
    ".pkl": "pickle (vecnormalize.pkl)",
    ".pickle": "pickle",
    ".joblib": "joblib model",
    ".onnx": "ONNX model",
    ".ckpt": "checkpoint",
    ".safetensors": "model weights",
    ".h5": "model or array file",
    ".npy": "NumPy array",
    ".npz": "NumPy arrays",
    ".parquet": "data table",
    ".feather": "data table",
    ".tar.gz": "archive (model.tar.gz, output.tar.gz)",
    ".tgz": "archive",
}


def problem(path: str) -> str | None:
    """Why ``path`` must not be tracked, or None when it may be."""
    posix = path.replace("\\", "/")
    if posix in ALLOWED:
        return None
    for folder, reason in FOLDERS.items():
        if posix.startswith(folder):
            return reason
    name = PurePosixPath(posix).name
    for pattern, reason in NAMES.items():
        if fnmatch.fnmatchcase(name, pattern) and name not in ALLOWED:
            return reason
    lower = name.lower()
    for suffix, reason in SUFFIXES.items():
        if lower.endswith(suffix):
            return reason
    return None


def check(paths: Iterable[str]) -> list[str]:
    """One line per forbidden path, in input order."""
    return [f"{p}: {reason}" for p in paths if (reason := problem(p)) is not None]


def tracked_files() -> list[str]:
    """Every path in the git index."""
    out = subprocess.run(  # nosec B603 B607 - fixed git argv, no shell
        ["git", "ls-files", "-z"],  # noqa: S607
        check=True,
        capture_output=True,
    ).stdout
    return [p for p in out.decode("utf-8").split("\0") if p]


def main(argv: Sequence[str] | None = None) -> int:
    """Check the paths (default: ``git ls-files``); print each problem; 1 if any."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="*", help="paths to check instead of git ls-files")
    args = parser.parse_args(argv)
    paths = args.paths or tracked_files()
    problems = check(paths)
    for line in problems:
        print(f"tracked but forbidden: {line}", file=sys.stderr)
    if problems:
        print("remove them with `git rm --cached <path>`", file=sys.stderr)
        return 1
    print(f"tracked files OK ({len(paths)} checked)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
