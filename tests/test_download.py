"""Check artifact integrity and preservation of the caller's local files."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location(
    "fetch_artifacts", Path(__file__).resolve().parents[1] / "scripts/download_assets.py"
)
FETCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FETCH)


def setup_download(tmp_path, monkeypatch):
    root, snapshot, destination = [tmp_path / name for name in ("repo", "snapshot", "local")]
    (root / "configs").mkdir(parents=True)
    files = {"evaluation/a.npz": b"result", "checkpoints/b.pt": b"weights"}
    manifest = {
        "repo_id": "example/release",
        "revision": "a" * 40,
        "files": {
            name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for name, data in files.items()
        },
    }
    (root / "configs/assets.json").write_text(json.dumps(manifest))
    for name, data in files.items():
        path = snapshot / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return str(snapshot)

    monkeypatch.setattr(FETCH, "ROOT", root)
    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download)
    )
    return root, snapshot, destination, files, calls


def test_verified_download_is_pinned_and_repeatable(tmp_path, monkeypatch):
    _, _, destination, files, calls = setup_download(tmp_path, monkeypatch)
    assert FETCH.download(destination) == 2
    assert calls[0]["revision"] == "a" * 40
    assert calls[0]["repo_type"] == "dataset"
    for name, data in files.items():
        assert (destination / name).read_bytes() == data
    assert FETCH.download(destination) == 2
    assert len(calls) == 1


def test_problem_filter_keeps_shared_metadata_and_matching_assets(tmp_path, monkeypatch):
    root, snapshot, destination, _, calls = setup_download(tmp_path, monkeypatch)
    files = {
        "metadata.json": b"metadata",
        "datasets/darcy/training.npz": b"train",
        "evaluation/darcy.npz": b"errors",
        "datasets/screened-poisson/test.npz": b"other",
    }
    manifest = json.loads((root / "configs/assets.json").read_text())
    manifest["files"] = {}
    for name, value in files.items():
        path = snapshot / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value)
        manifest["files"][name] = {
            "bytes": len(value),
            "sha256": hashlib.sha256(value).hexdigest(),
        }
    (root / "configs/assets.json").write_text(json.dumps(manifest))
    assert FETCH.download(destination, "darcy") == 3
    assert set(calls[0]["allow_patterns"]) == set(files) - {
        "datasets/screened-poisson/test.npz"
    }
    assert not (destination / "datasets/screened-poisson/test.npz").exists()


def test_corrupt_batch_writes_no_destination_files(tmp_path, monkeypatch):
    _, snapshot, destination, _, _ = setup_download(tmp_path, monkeypatch)
    (snapshot / "checkpoints/b.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="failed verification"):
        FETCH.download(destination)
    assert not destination.exists()


def test_differing_local_file_is_preserved(tmp_path, monkeypatch):
    _, _, destination, _, calls = setup_download(tmp_path, monkeypatch)
    path = destination / "evaluation/a.npz"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"my local result")
    with pytest.raises(FileExistsError, match="Local file differs"):
        FETCH.download(destination)
    assert path.read_bytes() == b"my local result"
    assert calls == []


def test_manifest_cannot_escape_destination(tmp_path, monkeypatch):
    root, _, destination, _, calls = setup_download(tmp_path, monkeypatch)
    path = root / "configs/assets.json"
    manifest = json.loads(path.read_text())
    manifest["files"]["../outside"] = {"bytes": 0, "sha256": hashlib.sha256(b"").hexdigest()}
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Invalid artifact path"):
        FETCH.download(destination)
    assert calls == []


def test_local_file_created_during_download_is_preserved(tmp_path, monkeypatch):
    _, snapshot, destination, _, _ = setup_download(tmp_path, monkeypatch)
    path = destination / "evaluation/a.npz"

    def download(**kwargs):
        path.parent.mkdir(parents=True)
        path.write_bytes(b"created while downloading")
        return str(snapshot)

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download)
    )
    with pytest.raises(FileExistsError):
        FETCH.download(destination)
    assert path.read_bytes() == b"created while downloading"
