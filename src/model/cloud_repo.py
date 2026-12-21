"""Cloud Model Repository manager for Backblaze B2 hosted GGUF models.

Uses a remote HTTPS `manifest.json` as the single source of truth for model
metadata, download URLs, file sizes, and SHA-256 checksums. No Backblaze
credentials are ever stored or required by the client.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Any, Callable
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)

DEFAULT_CLOUD_DIR = Path("models/cloud")
DEFAULT_MODELS_ROOT = Path("models")
DEFAULT_CONFIG_PATH = Path("config/cloud.json")
MANIFEST_CACHE_FILENAME = ".manifest_cache.json"
MANIFEST_ENV_VAR = "LLM_RUNNER_CLOUD_MANIFEST_URL"
# Set your public read-only HTTPS manifest.json URL here before building releases.
# Never embed Backblaze API keys or write credentials in client builds.
EMBEDDED_MANIFEST_URL = "https://llm-runner-models.samirbrahma2003.workers.dev/manifest.json"
_CHUNK_SIZE = 4 * 1024 * 1024  # 4 MiB streaming chunks
_PARALLEL_WORKERS = 6
_PARALLEL_THRESHOLD = 16 * 1024 * 1024  # Enable multi-stream Range download >= 16 MiB
_PARAM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([bBmM])")
_QUANT_RE = re.compile(r"(Q\d+(?:_[A-Za-z0-9]+)+)", re.IGNORECASE)


class CloudRepoError(RuntimeError):
    """Base exception for cloud model repository operations."""


class DownloadCancelledError(CloudRepoError):
    """Raised when a user cancels an active model download."""


def is_cloud_url(value: str) -> bool:
    """Return True if `value` looks like an HTTP(S) or cloud scheme URL."""
    lowered = (value or "").strip().lower()
    return lowered.startswith(("http://", "https://", "b2://", "s3://"))


def validate_https_url(url: str, *, label: str = "URL") -> str:
    """Validate that `url` is a clean HTTPS URL with no embedded credentials."""
    clean = (url or "").strip()
    if not clean:
        raise CloudRepoError(f"{label} is empty.")
    parsed = urlparse(clean)
    if parsed.scheme.lower() != "https":
        raise CloudRepoError(f"{label} must use HTTPS (got '{parsed.scheme or 'none'}').")
    if not parsed.netloc:
        raise CloudRepoError(f"{label} is missing a host name.")
    if parsed.username or parsed.password:
        raise CloudRepoError(f"{label} must not embed credentials.")
    return clean


def _safe_filename(name: str, fallback_id: str) -> str:
    base = Path(name).name.strip() if name else ""
    if not base or base in (".", ".."):
        safe_id = re.sub(r"[^A-Za-z0-9._-]+", "-", fallback_id).strip("-") or "model"
        base = f"{safe_id}.gguf"
    if not base.lower().endswith(".gguf"):
        base = f"{base}.gguf"
    return base


def _infer_category(parameters: str, name: str, raw_category: str = "") -> str:
    cat = (raw_category or "").strip().lower()
    if cat in ("lightweight", "light", "small"):
        return "Lightweight"
    if cat in ("medium", "mid", "standard"):
        return "Medium"
    if cat in ("large", "heavy"):
        return "Medium"

    source = parameters or name
    m = _PARAM_RE.search(source)
    if m:
        val = float(m.group(1))
        unit = m.group(2).lower()
        billions = val / 1000.0 if unit == "m" else val
        if billions <= 2.0:
            return "Lightweight"
    return "Medium"


def _parse_int(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().lower()


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                continue
    return total


@dataclass(frozen=True)
class ManifestModel:
    """Single model entry parsed from the Backblaze B2 `manifest.json`."""

    id: str
    name: str
    parameters: str
    quantization: str
    category: str
    filename: str
    download_url: str
    size_bytes: int
    sha256: str = ""
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_manifest_payload(payload: Any, *, manifest_url: str = "") -> list[ManifestModel]:
    """Parse `manifest.json` into validated `ManifestModel` records.

    Supports both `{"models": [...], "base_url": "..."}` and a bare JSON list.
    Download URLs, file sizes, and SHA-256 digests are taken strictly from the manifest.
    """
    base_url = ""
    if isinstance(payload, dict):
        base_url = str(payload.get("base_url") or "").strip()
        raw_models = payload.get("models")
        if raw_models is None and isinstance(payload.get("items"), list):
            raw_models = payload["items"]
    elif isinstance(payload, list):
        raw_models = payload
    else:
        raise CloudRepoError("Invalid manifest.json format: expected an object or array.")

    if not isinstance(raw_models, list):
        raise CloudRepoError("Invalid manifest.json format: 'models' must be an array.")

    if not base_url and manifest_url:
        base_url = manifest_url.rsplit("/", 1)[0] + "/"

    models: list[ManifestModel] = []
    seen_ids: set[str] = set()
    for entry in raw_models:
        if not isinstance(entry, dict):
            continue
        name = str(
            entry.get("name")
            or entry.get("display_name")
            or entry.get("model_name")
            or entry.get("id")
            or ""
        ).strip()
        model_id = str(entry.get("id") or "").strip()
        if not model_id:
            model_id = re.sub(r"[^a-z0-9._-]+", "-", name.lower()).strip("-")
        if not model_id or not name:
            continue
        if model_id in seen_ids:
            continue
        seen_ids.add(model_id)

        raw_url = str(entry.get("download_url") or entry.get("url") or "").strip()
        rel_path = str(
            entry.get("b2_destination_path")
            or entry.get("path")
            or entry.get("key")
            or entry.get("filename")
            or entry.get("file")
            or ""
        ).strip()
        if not raw_url and rel_path and base_url:
            raw_url = urljoin(base_url if base_url.endswith("/") else base_url + "/", rel_path.lstrip("/"))
        if not raw_url:
            raw_url = str(entry.get("hf_download_url") or "").strip()
        if not raw_url:
            raise CloudRepoError(f"Manifest entry '{model_id}' is missing a download URL.")
        download_url = validate_https_url(raw_url, label=f"Model '{model_id}' download URL")

        filename_source = str(entry.get("filename") or entry.get("file") or Path(urlparse(download_url).path).name)
        filename = _safe_filename(filename_source, model_id)
        parameters = str(
            entry.get("parameters")
            or entry.get("parameter_size")
            or entry.get("params")
            or entry.get("version")
            or ""
        ).strip()
        quantization = str(entry.get("quantization") or entry.get("quant") or "").strip()
        if not quantization:
            qm = _QUANT_RE.search(filename)
            if qm:
                quantization = qm.group(1).upper()
        raw_category = str(entry.get("category") or "").strip()
        if not raw_category and "/" in rel_path:
            prefix = rel_path.split("/", 1)[0].strip().lower()
            if prefix in ("lightweight", "medium"):
                raw_category = prefix
        category = _infer_category(parameters, name, raw_category)
        size_bytes = _parse_int(
            entry.get("size_bytes")
            or entry.get("file_size_bytes")
            or entry.get("file_size")
            or entry.get("size")
        )
        sha256 = str(
            entry.get("sha256")
            or entry.get("sha256_checksum")
            or entry.get("checksum")
            or ""
        ).strip().lower()
        if sha256.startswith("sha256:"):
            sha256 = sha256.split(":", 1)[1].strip()
        description = str(entry.get("description") or "").strip()

        models.append(
            ManifestModel(
                id=model_id,
                name=name,
                parameters=parameters,
                quantization=quantization,
                category=category,
                filename=filename,
                download_url=download_url,
                size_bytes=size_bytes,
                sha256=sha256,
                description=description,
            )
        )

    return models


class CloudRepositoryManager:
    """Manages manifest fetching, local `.gguf` caching, SHA-256 verification, and disk stats."""

    def __init__(
        self,
        *,
        cloud_dir: Path | None = None,
        models_root: Path | None = None,
        config_path: Path | None = None,
        opener: Callable[..., Any] = urlopen,
    ) -> None:
        self.cloud_dir = Path(cloud_dir) if cloud_dir is not None else DEFAULT_CLOUD_DIR
        self.models_root = Path(models_root) if models_root is not None else DEFAULT_MODELS_ROOT
        self.config_path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
        self._opener = opener
        self._lock = threading.RLock()
        self._models: dict[str, ManifestModel] = {}
        self._manifest_source: str = "unconfigured"  # live | cached | unconfigured | error
        self._manifest_error: str = ""
        self._last_fetched_ts: float = 0.0
        self._active_downloads: dict[str, dict[str, Any]] = {}
        self._loaded_model_ids: dict[str, str] = {}  # role -> model_id
        self._load_cached_manifest_silent()

    def _manifest_cache_path(self) -> Path:
        return self.cloud_dir / MANIFEST_CACHE_FILENAME

    def _sha_marker_path(self, model_path: Path) -> Path:
        return model_path.with_suffix(model_path.suffix + ".sha256")

    def get_manifest_url(self) -> str:
        env_url = os.environ.get(MANIFEST_ENV_VAR, "").strip()
        if env_url:
            return env_url
        if self.config_path.exists():
            try:
                data = json.loads(self.config_path.read_text(encoding="utf-8"))
                cfg_url = str(data.get("manifest_url") or "").strip()
                if cfg_url:
                    return cfg_url
            except Exception:
                pass
        return EMBEDDED_MANIFEST_URL.strip()

    def set_manifest_url(self, url: str) -> str:
        clean = validate_https_url(url, label="Manifest URL")
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(json.dumps({"manifest_url": clean}, indent=2) + "\n", encoding="utf-8")
        return clean

    def _load_cached_manifest_silent(self) -> None:
        cache_path = self._manifest_cache_path()
        if not cache_path.exists():
            return
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            cached_url = str(data.get("manifest_url") or "")
            models = parse_manifest_payload(data.get("payload"), manifest_url=cached_url)
            with self._lock:
                self._models = {m.id: m for m in models}
                self._manifest_source = "cached"
                self._last_fetched_ts = float(data.get("fetched_ts") or 0.0)
        except Exception as exc:
            logger.debug("Ignoring unreadable manifest cache %s: %s", cache_path, exc)

    def fetch_manifest(self, *, timeout: int = 15) -> list[ManifestModel]:
        """Fetch and validate `manifest.json` from the configured Backblaze B2 HTTPS URL."""
        raw_url = self.get_manifest_url()
        if not raw_url:
            with self._lock:
                self._manifest_source = "unconfigured"
                self._manifest_error = "Cloud model catalogue is not configured in this build."
            return list(self._models.values())

        url = validate_https_url(raw_url, label="Manifest URL")
        req = Request(url, headers={"User-Agent": "LocalLLMRunner/3.0"})
        try:
            with self._opener(req, timeout=timeout) as resp:
                body = resp.read().decode("utf-8")
            payload = json.loads(body)
            models = parse_manifest_payload(payload, manifest_url=url)
        except CloudRepoError as exc:
            with self._lock:
                self._manifest_error = str(exc)
                self._manifest_source = "cached" if self._models else "error"
            raise
        except Exception as exc:
            with self._lock:
                self._manifest_error = "Unable to reach the cloud model catalogue. Check your internet connection and retry."
                self._manifest_source = "cached" if self._models else "error"
            raise CloudRepoError(f"Failed to fetch cloud catalogue: {exc}") from exc

        now = time.time()
        self.cloud_dir.mkdir(parents=True, exist_ok=True)
        cache_data = {"manifest_url": url, "fetched_ts": now, "payload": payload}
        tmp_cache = self._manifest_cache_path().with_suffix(".tmp")
        tmp_cache.write_text(json.dumps(cache_data, indent=2), encoding="utf-8")
        os.replace(tmp_cache, self._manifest_cache_path())

        with self._lock:
            self._models = {m.id: m for m in models}
            self._manifest_source = "live"
            self._manifest_error = ""
            self._last_fetched_ts = now
        return models

    def get_model(self, model_id: str) -> ManifestModel:
        with self._lock:
            if model_id not in self._models:
                raise CloudRepoError(f"Unknown cloud model ID: '{model_id}'.")
            return self._models[model_id]

    def local_model_path(self, model: ManifestModel) -> Path:
        return self.cloud_dir / model.filename

    def _is_verified_local(self, model: ManifestModel) -> bool:
        path = self.local_model_path(model)
        if not path.is_file():
            return False
        try:
            actual_size = path.stat().st_size
        except OSError:
            return False
        if actual_size <= 0:
            return False
        if model.size_bytes > 0 and actual_size != model.size_bytes:
            return False
        if model.sha256:
            marker = self._sha_marker_path(path)
            if marker.is_file():
                recorded = marker.read_text(encoding="utf-8").strip().lower()
                if recorded == model.sha256:
                    return True
            actual_sha = _compute_sha256(path)
            if actual_sha != model.sha256:
                return False
            marker.write_text(actual_sha + "\n", encoding="utf-8")
        return True

    def is_model_downloaded(self, model_id: str) -> bool:
        model = self.get_model(model_id)
        return self._is_verified_local(model)

    def mark_loaded(self, model_id: str, role: str = "host") -> None:
        with self._lock:
            self._loaded_model_ids[role] = model_id

    def mark_unloaded(self, model_id: str | None = None, role: str | None = None) -> None:
        with self._lock:
            if role is not None:
                if model_id is None or self._loaded_model_ids.get(role) == model_id:
                    self._loaded_model_ids.pop(role, None)
                return
            if model_id is None:
                self._loaded_model_ids.clear()
                return
            for r in [k for k, v in self._loaded_model_ids.items() if v == model_id]:
                self._loaded_model_ids.pop(r, None)

    def get_loaded_roles(self, model_id: str) -> list[str]:
        with self._lock:
            return sorted(r for r, mid in self._loaded_model_ids.items() if mid == model_id)

    def resolve_model_for_loading(self, model_id: str) -> Path:
        """Return the validated local `.gguf` path for `model_id`; never return a cloud URL."""
        if is_cloud_url(model_id):
            raise CloudRepoError("Cannot load a cloud URL directly. Download the model from the Cloud Library first.")
        model = self.get_model(model_id)
        if not self._is_verified_local(model):
            raise CloudRepoError(f"Model '{model.name}' is not downloaded or failed integrity check.")
        return self.local_model_path(model)

    def download_model(
        self,
        model_id: str,
        *,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
        timeout: int = 60,
    ) -> Path:
        """Download a manifest model to `models/cloud/`, verify size & SHA-256, and promote atomically."""
        model = self.get_model(model_id)
        download_url = validate_https_url(model.download_url, label=f"Model '{model.name}' download URL")
        self.cloud_dir.mkdir(parents=True, exist_ok=True)
        final_path = self.local_model_path(model)
        part_path = final_path.with_suffix(final_path.suffix + ".part")
        marker_path = self._sha_marker_path(final_path)

        if self._is_verified_local(model):
            if on_progress:
                on_progress(
                    {
                        "model_id": model.id,
                        "status": "downloaded",
                        "downloaded_bytes": final_path.stat().st_size,
                        "total_bytes": model.size_bytes or final_path.stat().st_size,
                        "percent": 100.0,
                        "speed_bps": 0,
                        "path": final_path.as_posix(),
                        "skipped": True,
                    }
                )
            return final_path

        # Check available disk space before starting a large download.
        if model.size_bytes > 0:
            free_bytes = shutil.disk_usage(self.cloud_dir).free
            required = model.size_bytes + 64 * 1024 * 1024  # 64 MiB safety margin
            if free_bytes < required:
                raise CloudRepoError(
                    f"Insufficient disk space for '{model.name}': "
                    f"need {required / (1024**3):.2f} GiB free, have {free_bytes / (1024**3):.2f} GiB."
                )

        if part_path.exists():
            try:
                part_path.unlink()
            except OSError:
                pass

        started = time.perf_counter()
        downloaded = 0
        expected_total = model.size_bytes
        digest = hashlib.sha256()

        with self._lock:
            self._active_downloads[model.id] = {
                "status": "downloading",
                "downloaded_bytes": 0,
                "total_bytes": expected_total,
                "percent": 0.0,
                "speed_bps": 0,
                "error": "",
            }

        def _emit(status: str, *, speed_bps: int = 0, error: str = "", path_str: str = "") -> None:
            pct = (downloaded / expected_total * 100.0) if expected_total > 0 else 0.0
            pct = min(100.0, max(0.0, pct))
            payload: dict[str, Any] = {
                "model_id": model.id,
                "status": status,
                "downloaded_bytes": downloaded,
                "total_bytes": expected_total,
                "percent": round(pct, 1),
                "speed_bps": int(speed_bps),
                "error": error,
            }
            if path_str:
                payload["path"] = path_str
            with self._lock:
                if status in ("downloading", "verifying"):
                    self._active_downloads[model.id] = payload
                else:
                    self._active_downloads.pop(model.id, None)
            if on_progress:
                on_progress(payload)

        def _supports_range() -> bool:
            if expected_total < _PARALLEL_THRESHOLD:
                return False
            probe = Request(
                download_url,
                headers={"User-Agent": "LocalLLMRunner/3.0", "Range": "bytes=0-0"},
            )
            try:
                with self._opener(probe, timeout=min(15, timeout)) as resp:
                    status = getattr(resp, "status", None) or (resp.getcode() if hasattr(resp, "getcode") else 200)
                    return int(status) == 206
            except Exception:
                return False

        def _download_parallel() -> str:
            nonlocal downloaded, last_emit
            # Pre-allocate target file so parallel workers write non-overlapping ranges safely.
            with part_path.open("wb") as pre:
                pre.truncate(expected_total)

            slice_size = max(_CHUNK_SIZE, (expected_total + _PARALLEL_WORKERS - 1) // _PARALLEL_WORKERS)
            ranges = [
                (start, min(expected_total - 1, start + slice_size - 1))
                for start in range(0, expected_total, slice_size)
            ]
            prog_lock = threading.Lock()
            abort_event = threading.Event()

            def _fetch_slice(start: int, end: int) -> None:
                nonlocal downloaded, last_emit
                req_slice = Request(
                    download_url,
                    headers={
                        "User-Agent": "LocalLLMRunner/3.0",
                        "Range": f"bytes={start}-{end}",
                    },
                )
                with self._opener(req_slice, timeout=timeout) as resp:
                    with part_path.open("r+b") as fh:
                        fh.seek(start)
                        while True:
                            if abort_event.is_set() or (cancel_event is not None and cancel_event.is_set()):
                                abort_event.set()
                                raise DownloadCancelledError(f"Download cancelled for '{model.name}'.")
                            chunk = resp.read(_CHUNK_SIZE)
                            if not chunk:
                                break
                            fh.write(chunk)
                            with prog_lock:
                                downloaded += len(chunk)
                                now = time.perf_counter()
                                if now - last_emit >= 0.15 or downloaded >= expected_total:
                                    elapsed = max(1e-6, now - started)
                                    _emit("downloading", speed_bps=int(downloaded / elapsed))
                                    last_emit = now

            with ThreadPoolExecutor(max_workers=min(_PARALLEL_WORKERS, len(ranges))) as pool:
                futures = [pool.submit(_fetch_slice, s, e) for s, e in ranges]
                try:
                    for fut in as_completed(futures):
                        fut.result()
                except Exception:
                    abort_event.set()
                    for f in futures:
                        f.cancel()
                    raise

            if downloaded != expected_total:
                raise CloudRepoError(
                    f"Download incomplete for '{model.name}': received {downloaded} of {expected_total} bytes."
                )
            _emit("verifying")
            return _compute_sha256(part_path)

        _emit("downloading")
        last_emit = 0.0
        try:
            if _supports_range():
                actual_sha = _download_parallel()
            else:
                req = Request(download_url, headers={"User-Agent": "LocalLLMRunner/3.0"})
                with self._opener(req, timeout=timeout) as resp:
                    if expected_total <= 0:
                        header_len = resp.headers.get("Content-Length") if getattr(resp, "headers", None) else None
                        if header_len:
                            expected_total = _parse_int(header_len)

                    with part_path.open("wb") as fh:
                        while True:
                            if cancel_event is not None and cancel_event.is_set():
                                raise DownloadCancelledError(f"Download cancelled for '{model.name}'.")
                            chunk = resp.read(_CHUNK_SIZE)
                            if not chunk:
                                break
                            fh.write(chunk)
                            digest.update(chunk)
                            downloaded += len(chunk)

                            now = time.perf_counter()
                            if now - last_emit >= 0.15 or (expected_total > 0 and downloaded >= expected_total):
                                elapsed = max(1e-6, now - started)
                                _emit("downloading", speed_bps=int(downloaded / elapsed))
                                last_emit = now

                if expected_total > 0 and downloaded != expected_total:
                    raise CloudRepoError(
                        f"Download incomplete for '{model.name}': received {downloaded} of {expected_total} bytes."
                    )

                _emit("verifying")
                actual_sha = digest.hexdigest().lower()

            if model.sha256 and actual_sha != model.sha256:
                raise CloudRepoError(
                    f"SHA-256 verification failed for '{model.name}': "
                    f"expected {model.sha256[:12]}..., got {actual_sha[:12]}..."
                )

            os.replace(part_path, final_path)
            marker_path.write_text(actual_sha + "\n", encoding="utf-8")
            _emit("downloaded", path_str=final_path.as_posix())
            return final_path
        except DownloadCancelledError:
            if part_path.exists():
                part_path.unlink(missing_ok=True)
            _emit("cancelled")
            raise
        except Exception as exc:
            if part_path.exists():
                part_path.unlink(missing_ok=True)
            _emit("error", error=str(exc))
            if isinstance(exc, CloudRepoError):
                raise
            raise CloudRepoError(f"Download failed for '{model.name}': {exc}") from exc

    def delete_local_copy(self, model_id: str) -> None:
        """Delete a cached cloud model `.gguf`, its checksum marker, and any partial file."""
        model = self.get_model(model_id)
        if self.get_loaded_roles(model_id):
            raise CloudRepoError(f"Unload '{model.name}' before deleting its local copy.")
        path = self.local_model_path(model)
        part_path = path.with_suffix(path.suffix + ".part")
        marker_path = self._sha_marker_path(path)
        for p in (path, part_path, marker_path):
            if p.exists():
                p.unlink()

    def get_storage_stats(self) -> dict[str, Any]:
        """Return free disk space and local model storage usage in bytes."""
        target = self.cloud_dir if self.cloud_dir.exists() else self.models_root
        if not target.exists():
            target = Path(".")
        usage = shutil.disk_usage(target)
        return {
            "cloud_dir": self.cloud_dir.as_posix(),
            "models_root": self.models_root.as_posix(),
            "free_bytes": int(usage.free),
            "total_disk_bytes": int(usage.total),
            "cloud_used_bytes": _dir_size_bytes(self.cloud_dir),
            "total_models_used_bytes": _dir_size_bytes(self.models_root),
        }

    def list_custom_local_models(self) -> list[dict[str, Any]]:
        """List local Hugging Face folders and `.gguf` files outside `models/cloud/`."""
        if not self.models_root.exists():
            return []
        cloud_resolved = self.cloud_dir.resolve()
        items: list[dict[str, Any]] = []
        for child in sorted(self.models_root.iterdir()):
            try:
                if child.resolve() == cloud_resolved:
                    continue
            except OSError:
                continue
            if child.is_file() and child.suffix.lower() == ".gguf":
                items.append(
                    {
                        "name": child.name,
                        "path": f"{self.models_root.as_posix()}/{child.name}",
                        "kind": "gguf",
                        "size_bytes": int(child.stat().st_size),
                    }
                )
            elif child.is_dir() and (child / "config.json").exists():
                items.append(
                    {
                        "name": child.name,
                        "path": f"{self.models_root.as_posix()}/{child.name}",
                        "kind": "hf_folder",
                        "size_bytes": _dir_size_bytes(child),
                    }
                )
        return items

    def list_catalogue(self) -> list[dict[str, Any]]:
        """Return manifest models enriched with live cache, download, and load status."""
        with self._lock:
            models = list(self._models.values())
            active_map = dict(self._active_downloads)
            loaded_map = dict(self._loaded_model_ids)

        rows: list[dict[str, Any]] = []
        for m in models:
            path = self.local_model_path(m)
            active = active_map.get(m.id)
            roles = sorted(r for r, mid in loaded_map.items() if mid == m.id)
            downloaded = path.is_file() and (m.size_bytes == 0 or path.stat().st_size == m.size_bytes)

            if active:
                state = active.get("status", "downloading").capitalize()
            elif roles:
                state = "Loaded"
            elif downloaded:
                state = "Downloaded"
            else:
                state = "Available"

            rows.append(
                {
                    **m.to_dict(),
                    "state": state,
                    "downloaded": downloaded,
                    "loaded_roles": roles,
                    "local_path": path.as_posix() if downloaded else "",
                    "sha256_verified": self._sha_marker_path(path).is_file() if downloaded else False,
                    "progress": active,
                }
            )
        return rows

    def get_snapshot(self, *, host_running: bool = False, host_port: int = 5000, host_model: str = "") -> dict[str, Any]:
        """Return full serializable state for the Cloud Model Library UI."""
        with self._lock:
            source = self._manifest_source
            error = self._manifest_error
            last_fetched = self._last_fetched_ts
        return {
            "manifest_configured": bool(self.get_manifest_url()),
            "manifest_source": source,
            "manifest_error": error,
            "last_fetched_ts": last_fetched,
            "models": self.list_catalogue(),
            "custom_models": self.list_custom_local_models(),
            "storage": self.get_storage_stats(),
            "host_inference": {
                "active": bool(host_running),
                "port": int(host_port),
                "model": host_model,
            },
        }
