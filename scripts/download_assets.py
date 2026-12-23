#!/usr/bin/env python3
"""Download the released checkpoints and evaluation metrics after verifying their hashes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(destination: Path, problem: str | None = None) -> int:
    from huggingface_hub import snapshot_download

    if problem not in (None, "darcy", "screened-poisson"):
        raise ValueError("unknown problem")

    manifest = json.loads((ROOT / "configs/assets.json").read_text())
    revision = manifest["revision"]
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("Artifact revision must be a full Hugging Face commit hash")
    destination = destination.resolve()
    selected = {}
    missing = []
    for name, record in manifest["files"].items():
        if problem is not None and name.startswith(
            ("datasets/", "checkpoints/", "evaluation/")
        ):
            if name.split("/")[1] not in (problem, problem + ".npz"):
                continue
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError(f"Invalid artifact path: {name}")
        target = destination.joinpath(*path.parts)
        if not target.resolve().is_relative_to(destination):
            raise ValueError(f"Artifact path escapes destination: {name}")
        selected[name] = record
        if target.exists():
            if target.stat().st_size != record["bytes"] or sha256(target) != record["sha256"]:
                raise FileExistsError(
                    f"Local file differs; move it aside before fetching: {target}"
                )
        else:
            missing.append(name)
    if not selected:
        raise ValueError("No assets listed in manifest")
    if not missing:
        print(f"Verified {len(selected)} existing asset files")
        return len(selected)
    snapshot = Path(
        snapshot_download(
            repo_id=manifest["repo_id"],
            repo_type="dataset",
            revision=revision,
            allow_patterns=missing,
            cache_dir=ROOT / ".cache/huggingface",
        )
    )
    # Validate the whole download before materializing anything in the destination.
    for name in missing:
        path = snapshot / name
        record = selected[name]
        if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
            raise ValueError(f"Downloaded artifact failed verification: {name}")
    for name in missing:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            shutil.copyfile(snapshot / name, temporary)
            # Publish atomically without replacing a file created during the download.
            target.hardlink_to(temporary)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Fetched {len(missing)} files; verified {len(selected)} asset files at {revision}")
    return len(selected)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--problem", choices=("darcy", "screened-poisson"), help="download one problem"
    )
    args = parser.parse_args()
    try:
        download(args.destination, args.problem)
    except ImportError as error:
        raise SystemExit(
            "Install download support: python -m pip install -e '.[data]'"
        ) from error


if __name__ == "__main__":
    main()
