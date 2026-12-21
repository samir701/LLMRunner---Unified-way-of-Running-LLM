"""Tests for Backblaze B2 Cloud Model Repository integration."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import threading

import pytest

from src.gui.api import DesktopAPI
from src.model.cloud_repo import (
    CloudRepoError,
    CloudRepositoryManager,
    DownloadCancelledError,
    parse_manifest_payload,
    validate_https_url,
)


class _FakeHTTPResponse:
    def __init__(self, data: bytes, *, chunk_size: int | None = None) -> None:
        self._buf = io.BytesIO(data)
        self._chunk_size = chunk_size
        self.headers = {"Content-Length": str(len(data))}

    def read(self, size: int = -1) -> bytes:
        if self._chunk_size is not None and size > 0:
            return self._buf.read(min(size, self._chunk_size))
        return self._buf.read(size)

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


def _sample_manifest(payloads: dict[str, bytes]) -> dict:
    return {
        "base_url": "https://f000.backblazeb2.com/file/llm-runner-test/",
        "models": [
            {
                "id": "qwen3-0.6b-q4_k_m",
                "name": "Qwen3 0.6B",
                "parameters": "0.6B",
                "quantization": "Q4_K_M",
                "filename": "Qwen3-0.6B-Q4_K_M.gguf",
                "size_bytes": len(payloads["Qwen3-0.6B-Q4_K_M.gguf"]),
                "sha256": hashlib.sha256(payloads["Qwen3-0.6B-Q4_K_M.gguf"]).hexdigest(),
            },
            {
                "id": "qwen3-1.7b-q4_k_m",
                "name": "Qwen3 1.7B",
                "parameters": "1.7B",
                "quantization": "Q4_K_M",
                "filename": "Qwen3-1.7B-Q4_K_M.gguf",
                "size_bytes": len(payloads["Qwen3-1.7B-Q4_K_M.gguf"]),
                "sha256": hashlib.sha256(payloads["Qwen3-1.7B-Q4_K_M.gguf"]).hexdigest(),
            },
            {
                "id": "qwen3-4b-q4_k_m",
                "name": "Qwen3 4B",
                "parameters": "4B",
                "quantization": "Q4_K_M",
                "filename": "Qwen3-4B-Q4_K_M.gguf",
                "size_bytes": len(payloads["Qwen3-4B-Q4_K_M.gguf"]),
                "sha256": hashlib.sha256(payloads["Qwen3-4B-Q4_K_M.gguf"]).hexdigest(),
            },
        ],
    }


def _make_opener(manifest_bytes: bytes, payloads: dict[str, bytes], *, cancel_on_read: threading.Event | None = None):
    def fake_open(req, timeout=15):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if url.endswith("manifest.json"):
            return _FakeHTTPResponse(manifest_bytes)
        for fname, data in payloads.items():
            if url.endswith(fname):
                if cancel_on_read is not None:
                    cancel_on_read.set()
                return _FakeHTTPResponse(data, chunk_size=4)
        raise FileNotFoundError(f"Unexpected URL: {url}")

    return fake_open


def test_validate_https_url_rejects_http_and_embedded_credentials() -> None:
    assert validate_https_url("https://f000.backblazeb2.com/file/b/manifest.json").startswith("https://")
    with pytest.raises(CloudRepoError):
        validate_https_url("http://f000.backblazeb2.com/file/b/manifest.json")
    with pytest.raises(CloudRepoError):
        validate_https_url("https://user:pass@f000.backblazeb2.com/file/b/manifest.json")


def test_parse_manifest_categorizes_qwen3_models() -> None:
    blobs = {
        "Qwen3-0.6B-Q4_K_M.gguf": b"a" * 16,
        "Qwen3-1.7B-Q4_K_M.gguf": b"b" * 24,
        "Qwen3-4B-Q4_K_M.gguf": b"c" * 32,
    }
    models = parse_manifest_payload(_sample_manifest(blobs))
    by_id = {m.id: m for m in models}
    assert by_id["qwen3-0.6b-q4_k_m"].category == "Lightweight"
    assert by_id["qwen3-1.7b-q4_k_m"].category == "Lightweight"
    assert by_id["qwen3-4b-q4_k_m"].category == "Medium"
    assert by_id["qwen3-4b-q4_k_m"].download_url.endswith("Qwen3-4B-Q4_K_M.gguf")


def test_parse_live_b2_manifest_array_schema_prefers_worker_url() -> None:
    live_payload = [
        {
            "model_name": "Qwen3 0.6B",
            "version": "2.5-0.5B",
            "file_size_bytes": 491400032,
            "sha256_checksum": "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
            "hf_download_url": "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf",
            "b2_destination_path": "lightweight/qwen2.5-0.5b-instruct-q4_k_m.gguf",
        },
        {
            "model_name": "Qwen3 1.7B",
            "version": "2.5-1.5B",
            "file_size_bytes": 1117320736,
            "sha256_checksum": "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
            "hf_download_url": "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
            "b2_destination_path": "medium/qwen2.5-1.5b-instruct-q4_k_m.gguf",
        },
    ]
    worker_manifest_url = "https://llm-models.example.workers.dev/manifest.json"
    models = parse_manifest_payload(live_payload, manifest_url=worker_manifest_url)
    assert len(models) == 2
    assert models[0].download_url == "https://llm-models.example.workers.dev/lightweight/qwen2.5-0.5b-instruct-q4_k_m.gguf"
    assert models[0].category == "Lightweight"
    assert models[0].quantization == "Q4_K_M"
    assert models[0].size_bytes == 491400032
    assert models[1].download_url == "https://llm-models.example.workers.dev/medium/qwen2.5-1.5b-instruct-q4_k_m.gguf"
    assert models[1].category == "Medium"


def test_download_verify_skip_load_unload_delete_lifecycle(tmp_path: Path) -> None:
    blobs = {
        "Qwen3-0.6B-Q4_K_M.gguf": b"qwen3-0.6b-gguf-payload",
        "Qwen3-1.7B-Q4_K_M.gguf": b"qwen3-1.7b-gguf-payload",
        "Qwen3-4B-Q4_K_M.gguf": b"qwen3-4b-gguf-payload",
    }
    manifest_bytes = json.dumps(_sample_manifest(blobs)).encode("utf-8")
    models_root = tmp_path / "models"
    cloud_dir = models_root / "cloud"
    cfg_path = tmp_path / "config" / "cloud.json"

    repo = CloudRepositoryManager(
        cloud_dir=cloud_dir,
        models_root=models_root,
        config_path=cfg_path,
        opener=_make_opener(manifest_bytes, blobs),
    )
    repo.set_manifest_url("https://f000.backblazeb2.com/file/llm-runner-test/manifest.json")
    fetched = repo.fetch_manifest()
    assert len(fetched) == 3

    events: list[dict] = []
    local_path = repo.download_model("qwen3-0.6b-q4_k_m", on_progress=events.append)
    assert local_path.is_file()
    assert local_path.read_bytes() == blobs["Qwen3-0.6B-Q4_K_M.gguf"]
    assert any(e["status"] == "verifying" for e in events)
    assert events[-1]["status"] == "downloaded"

    # Re-downloading a valid cached copy skips network transfer.
    skip_events: list[dict] = []
    repo.download_model("qwen3-0.6b-q4_k_m", on_progress=skip_events.append)
    assert skip_events[-1].get("skipped") is True

    # Loading returns local file path; deleting while loaded is blocked.
    resolved = repo.resolve_model_for_loading("qwen3-0.6b-q4_k_m")
    assert resolved == local_path
    repo.mark_loaded("qwen3-0.6b-q4_k_m", role="host")
    with pytest.raises(CloudRepoError):
        repo.delete_local_copy("qwen3-0.6b-q4_k_m")

    repo.mark_unloaded("qwen3-0.6b-q4_k_m", role="host")
    repo.delete_local_copy("qwen3-0.6b-q4_k_m")
    assert not local_path.exists()


def test_download_sha256_mismatch_and_cancel_clean_up_part_file(tmp_path: Path) -> None:
    blobs = {
        "Qwen3-0.6B-Q4_K_M.gguf": b"good-bytes-here",
        "Qwen3-1.7B-Q4_K_M.gguf": b"good-bytes-1.7b",
        "Qwen3-4B-Q4_K_M.gguf": b"good-bytes-4b",
    }
    manifest = _sample_manifest(blobs)
    manifest["models"][0]["sha256"] = "0" * 64  # force checksum failure
    manifest_bytes = json.dumps(manifest).encode("utf-8")

    cloud_dir = tmp_path / "models" / "cloud"
    repo = CloudRepositoryManager(
        cloud_dir=cloud_dir,
        models_root=tmp_path / "models",
        config_path=tmp_path / "config" / "cloud.json",
        opener=_make_opener(manifest_bytes, blobs),
    )
    repo.set_manifest_url("https://f000.backblazeb2.com/file/llm-runner-test/manifest.json")
    repo.fetch_manifest()

    with pytest.raises(CloudRepoError, match="SHA-256"):
        repo.download_model("qwen3-0.6b-q4_k_m")
    assert not (cloud_dir / "Qwen3-0.6B-Q4_K_M.gguf").exists()
    assert not (cloud_dir / "Qwen3-0.6B-Q4_K_M.gguf.part").exists()

    # Cancel cleans up partial file cleanly.
    cancel = threading.Event()
    repo_cancel = CloudRepositoryManager(
        cloud_dir=cloud_dir,
        models_root=tmp_path / "models",
        config_path=tmp_path / "config" / "cloud.json",
        opener=_make_opener(manifest_bytes, blobs, cancel_on_read=cancel),
    )
    repo_cancel.fetch_manifest()
    with pytest.raises(DownloadCancelledError):
        repo_cancel.download_model("qwen3-1.7b-q4_k_m", cancel_event=cancel)
    assert not (cloud_dir / "Qwen3-1.7B-Q4_K_M.gguf").exists()
    assert not (cloud_dir / "Qwen3-1.7B-Q4_K_M.gguf.part").exists()


def test_custom_models_separated_and_cloud_url_blocked_in_api(tmp_path: Path) -> None:
    models_root = tmp_path / "models"
    cloud_dir = models_root / "cloud"
    cloud_dir.mkdir(parents=True)
    custom_gguf = models_root / "custom-local.gguf"
    custom_gguf.write_bytes(b"custom")
    (cloud_dir / "cached-cloud.gguf").write_bytes(b"cloud")

    repo = CloudRepositoryManager(
        cloud_dir=cloud_dir,
        models_root=models_root,
        config_path=tmp_path / "config" / "cloud.json",
    )
    custom_names = [m["name"] for m in repo.list_custom_local_models()]
    assert custom_names == ["custom-local.gguf"]
    stats = repo.get_storage_stats()
    assert stats["cloud_used_bytes"] == 5
    assert stats["total_models_used_bytes"] == 11

    api = DesktopAPI()
    with pytest.raises(ValueError, match="cloud URL"):
        api.start_host(
            {
                "model": "https://f000.backblazeb2.com/file/bucket/Qwen3-0.6B-Q4_K_M.gguf",
                "peers": [{"name": "p1", "mode": "inbound"}],
            }
        )
    with pytest.raises(ValueError, match="cloud URL"):
        api.start_peer(
            {
                "name": "p1",
                "model": "https://f000.backblazeb2.com/file/bucket/Qwen3-0.6B-Q4_K_M.gguf",
                "conn_mode": "lan",
                "listen_port": 5001,
            }
        )
