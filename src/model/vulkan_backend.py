"""AMD / generic GPU execution backend powered by llama.cpp + Vulkan (no ROCm).

This module provides:
1. Vulkan GPU discovery & live free-VRAM queries via ggml's C API.
2. On-demand shard GGUF slicing/building from either Hugging Face safetensors
   directories (only reading the node's assigned layer range) or existing `.gguf`
   files, cached on disk for instant subsequent startup.
3. `VulkanLoadedShard` & `VulkanShardEngine` implementing the same `embed_tokens`
   / `forward_shard` / `clear_session` interface as `ShardEngine`, using `cb_eval`
   to extract intermediate `l_out` hidden states and `batch.embd` to resume from
   upstream hidden states — enabling pure-Vulkan pipelines AND mixed
   PyTorch-CUDA + llama.cpp-Vulkan pipelines over the existing wire protocol.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import ctypes
import glob
import json
import logging
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
from typing import Any

import numpy as np
import torch

from src.model.shard import LayerRange

logger = logging.getLogger(__name__)

_GGML_DEV_TYPE_CPU = 0
_GGML_DEV_TYPE_GPU = 1
_GGML_DEV_TYPE_IGPU = 2

_DEFAULT_N_CTX = 4096
_DEFAULT_N_BATCH = 512

# Module-level state keeping loaded ctypes CDLL handles and silenced log callback alive.
_LIBS_LOCK = threading.Lock()
_GGML_LIBS: tuple[Any, ctypes.CDLL, ctypes.CDLL] | None = None
_LOG_CB_REF: Any = None


@dataclass(frozen=True)
class VulkanDeviceInfo:
    """Metadata and live memory stats for one ggml Vulkan device."""

    index: int
    ggml_dev_index: int
    name: str
    description: str
    is_discrete: bool
    free_bytes: int
    total_bytes: int


@dataclass(frozen=True)
class GGUFModelMetadata:
    """Lightweight metadata extracted from a `.gguf` file without loading tensors."""

    arch: str
    num_hidden_layers: int
    hidden_size: int
    vocab_size: int
    context_length: int


def _find_shared_lib(search_dirs: list[Path], names: list[str]) -> Path | None:
    for directory in search_dirs:
        if not directory.exists():
            continue
        for pattern in names:
            direct = directory / pattern
            if direct.exists():
                return direct
            matches = sorted(glob.glob(str(directory / pattern)))
            if matches:
                return Path(matches[0])
    return None


def _ensure_llama_and_ggml() -> tuple[Any, ctypes.CDLL, ctypes.CDLL]:
    """Import `llama_cpp`, bind `ggml` + `ggml-base` C APIs, and configure logging."""
    global _GGML_LIBS, _LOG_CB_REF
    with _LIBS_LOCK:
        if _GGML_LIBS is not None:
            return _GGML_LIBS

        try:
            import llama_cpp  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Vulkan backend requires `llama-cpp-python` (with Vulkan enabled) and `gguf`. "
                "Install them with: pip install llama-cpp-python gguf "
                "--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/vulkan"
            ) from exc

        pkg_dir = Path(llama_cpp.__file__).resolve().parent
        search_dirs = [pkg_dir / "lib", pkg_dir]

        if sys.platform == "win32":
            ggml_candidates = ["ggml.dll"]
            base_candidates = ["ggml-base.dll"]
        elif sys.platform == "darwin":
            ggml_candidates = ["libggml.dylib", "libggml*.dylib"]
            base_candidates = ["libggml-base.dylib", "libggml-base*.dylib"]
        else:
            ggml_candidates = ["libggml.so", "libggml.so.*"]
            base_candidates = ["libggml-base.so", "libggml-base.so.*"]

        ggml_path = _find_shared_lib(search_dirs, ggml_candidates)
        base_path = _find_shared_lib(search_dirs, base_candidates)
        if ggml_path is None or base_path is None:
            raise RuntimeError(
                f"Could not locate ggml shared libraries under {pkg_dir}. "
                "Reinstall Vulkan-enabled llama-cpp-python."
            )

        mode = getattr(ctypes, "RTLD_GLOBAL", 0)
        ggml_base = ctypes.CDLL(str(base_path), mode=mode)
        ggml_lib = ctypes.CDLL(str(ggml_path), mode=mode)

        ggml_lib.ggml_backend_dev_count.argtypes = []
        ggml_lib.ggml_backend_dev_count.restype = ctypes.c_size_t
        ggml_lib.ggml_backend_dev_get.argtypes = [ctypes.c_size_t]
        ggml_lib.ggml_backend_dev_get.restype = ctypes.c_void_p

        ggml_base.ggml_backend_dev_name.argtypes = [ctypes.c_void_p]
        ggml_base.ggml_backend_dev_name.restype = ctypes.c_char_p
        ggml_base.ggml_backend_dev_description.argtypes = [ctypes.c_void_p]
        ggml_base.ggml_backend_dev_description.restype = ctypes.c_char_p
        ggml_base.ggml_backend_dev_type.argtypes = [ctypes.c_void_p]
        ggml_base.ggml_backend_dev_type.restype = ctypes.c_int
        ggml_base.ggml_backend_dev_memory.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        ggml_base.ggml_backend_dev_memory.restype = None

        ggml_base.ggml_get_name.argtypes = [ctypes.c_void_p]
        ggml_base.ggml_get_name.restype = ctypes.c_char_p
        ggml_base.ggml_nbytes.argtypes = [ctypes.c_void_p]
        ggml_base.ggml_nbytes.restype = ctypes.c_size_t
        ggml_base.ggml_nelements.argtypes = [ctypes.c_void_p]
        ggml_base.ggml_nelements.restype = ctypes.c_int64
        ggml_base.ggml_backend_tensor_get.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
        ]
        ggml_base.ggml_backend_tensor_get.restype = None

        if os.environ.get("LLMRUN_LLAMA_LOG", "0") != "1":
            log_cb_type = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)
            _LOG_CB_REF = log_cb_type(lambda _lvl, _txt, _ud: None)
            llama_cpp.llama_log_set(_LOG_CB_REF, None)

        _GGML_LIBS = (llama_cpp, ggml_lib, ggml_base)
        return _GGML_LIBS


def is_vulkan_available() -> bool:
    """Return True if llama.cpp + Vulkan is available with at least one Vulkan GPU."""
    try:
        llama_cpp, _, _ = _ensure_llama_and_ggml()
        if not llama_cpp.llama_supports_gpu_offload():
            return False
        return len(list_vulkan_devices()) > 0
    except Exception:
        return False


def list_vulkan_devices() -> list[VulkanDeviceInfo]:
    """Enumerate available Vulkan GPUs, ordering discrete GPUs ahead of integrated GPUs."""
    _, ggml_lib, ggml_base = _ensure_llama_and_ggml()
    count = int(ggml_lib.ggml_backend_dev_count())
    found: list[tuple[int, int, str, str, int, int, int]] = []

    for dev_idx in range(count):
        dev = ggml_lib.ggml_backend_dev_get(dev_idx)
        if not dev:
            continue
        raw_name = ggml_base.ggml_backend_dev_name(dev)
        name = raw_name.decode("utf-8", errors="replace") if raw_name else ""
        dev_type = int(ggml_base.ggml_backend_dev_type(dev))
        if not name.lower().startswith("vulkan") and dev_type not in (_GGML_DEV_TYPE_GPU, _GGML_DEV_TYPE_IGPU):
            continue
        if "vulkan" not in name.lower():
            continue

        raw_desc = ggml_base.ggml_backend_dev_description(dev)
        desc = (raw_desc.decode("utf-8", errors="replace").strip() if raw_desc else "") or name
        free_c = ctypes.c_size_t(0)
        total_c = ctypes.c_size_t(0)
        ggml_base.ggml_backend_dev_memory(dev, ctypes.byref(free_c), ctypes.byref(total_c))
        sort_rank = 0 if dev_type == _GGML_DEV_TYPE_GPU else 1
        found.append((sort_rank, dev_idx, name, desc, dev_type, int(free_c.value), int(total_c.value)))

    found.sort(key=lambda item: (item[0], item[1]))
    return [
        VulkanDeviceInfo(
            index=logical_idx,
            ggml_dev_index=item[1],
            name=item[2],
            description=item[3],
            is_discrete=(item[4] == _GGML_DEV_TYPE_GPU),
            free_bytes=item[5],
            total_bytes=item[6],
        )
        for logical_idx, item in enumerate(found)
    ]


def get_vulkan_device(index: int | None = None) -> VulkanDeviceInfo:
    """Return metadata for Vulkan device `index` (default 0, discrete GPU preferred)."""
    devices = list_vulkan_devices()
    if not devices:
        raise RuntimeError(
            "Requested Vulkan GPU, but no Vulkan devices were detected by llama.cpp."
        )
    idx = 0 if index is None else index
    if idx < 0 or idx >= len(devices):
        raise RuntimeError(
            f"Requested Vulkan device index vulkan:{idx}, but only {len(devices)} "
            f"Vulkan device(s) are available."
        )
    return devices[idx]


def get_vulkan_free_memory_bytes(index: int | None = None) -> int:
    """Return live free VRAM (bytes) for Vulkan device `index`."""
    info = get_vulkan_device(index)
    return info.free_bytes


def get_vulkan_device_name(index: int | None = None) -> str:
    """Return human-readable GPU name for Vulkan device `index`."""
    info = get_vulkan_device(index)
    return info.description


def resolve_gguf_file(model_path: str | Path) -> Path | None:
    """If `model_path` is a `.gguf` file or directory with one `.gguf` (no HF safetensors), return it."""
    path = Path(model_path)
    if path.is_file() and path.suffix.lower() == ".gguf":
        return path
    if path.is_dir():
        has_hf = (path / "config.json").exists() and (
            (path / "model.safetensors").exists() or (path / "model.safetensors.index.json").exists()
        )
        if not has_hf:
            ggufs = sorted(path.glob("*.gguf"))
            if ggufs:
                return ggufs[0]
    return None


def read_gguf_metadata(gguf_path: str | Path) -> GGUFModelMetadata:
    """Read architecture, layer count, hidden dim, and vocab size from a GGUF file."""
    import gguf  # type: ignore[import-not-found]

    reader = gguf.GGUFReader(str(gguf_path))
    arch = str(reader.get_field("general.architecture").contents())
    n_layers = int(reader.get_field(f"{arch}.block_count").contents())
    n_embd = int(reader.get_field(f"{arch}.embedding_length").contents())
    ctx_field = reader.get_field(f"{arch}.context_length")
    n_ctx = int(ctx_field.contents()) if ctx_field is not None else _DEFAULT_N_CTX
    tokens_field = reader.get_field("tokenizer.ggml.tokens")
    n_vocab = len(tokens_field.data) if tokens_field is not None else 0
    return GGUFModelMetadata(
        arch=arch,
        num_hidden_layers=n_layers,
        hidden_size=n_embd,
        vocab_size=n_vocab,
        context_length=n_ctx,
    )


def _shard_cache_path(model_path: Path, layer_range: LayerRange, is_first: bool, is_last: bool) -> Path:
    base = model_path if model_path.is_dir() else model_path.parent
    tag = model_path.stem if model_path.is_file() else "hf"
    fname = f"{tag}_L{layer_range.start}-{layer_range.end}_f{int(is_first)}_l{int(is_last)}.gguf"
    candidate_dir = base / ".vulkan_cache"
    try:
        candidate_dir.mkdir(parents=True, exist_ok=True)
        probe = candidate_dir / ".write_test"
        probe.write_bytes(b"ok")
        probe.unlink(missing_ok=True)
        return candidate_dir / fname
    except OSError:
        fallback_dir = Path(tempfile.gettempdir()) / "llmrun_vulkan_cache" / re.sub(r"[^A-Za-z0-9._-]+", "_", str(base))
        fallback_dir.mkdir(parents=True, exist_ok=True)
        return fallback_dir / fname


def _add_dummy_token_embd(writer: Any, n_vocab: int, n_embd: int) -> None:
    """Write a compact zero tensor matching `(n_vocab, n_embd)` for non-first shards."""
    import gguf  # type: ignore[import-not-found]

    if n_embd % 32 == 0:
        # Q4_0 stores 32 weights per 18-byte block; all-zero bytes decode to 0.0f.
        blocks_per_row = n_embd // 32
        dummy = np.zeros((n_vocab, blocks_per_row * 18), dtype=np.uint8)
        writer.add_tensor("token_embd.weight", dummy, raw_dtype=gguf.GGMLQuantizationType.Q4_0)
    else:
        writer.add_tensor("token_embd.weight", np.zeros((n_vocab, n_embd), dtype=np.float16))


def _find_safetensors_weight_map(model_dir: Path) -> dict[str, Path]:
    from safetensors import safe_open

    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        data = json.loads(index_path.read_text(encoding="utf-8"))
        return {k: model_dir / v for k, v in data.get("weight_map", {}).items()}
    single = model_dir / "model.safetensors"
    if single.exists():
        with safe_open(str(single), framework="pt", device="cpu") as f:
            return {k: single for k in f.keys()}
    raise FileNotFoundError(
        f"No model.safetensors or model.safetensors.index.json found in {model_dir}."
    )


def _hf_arch_to_gguf_arch(model_type: str) -> str:
    mt = model_type.lower()
    if mt in ("qwen2", "qwen2_moe"):
        return "qwen2"
    if mt in ("qwen3", "qwen3_moe"):
        return "qwen3"
    if mt in ("llama", "mistral", "yi", "deepseek", "internlm2"):
        return "llama"
    raise ValueError(
        f"Unsupported Hugging Face model_type '{model_type}' for automatic GGUF Vulkan sharding. "
        "Supported HF types: qwen2, qwen3, llama, mistral; or pass a `.gguf` file directly."
    )


def _build_shard_gguf_from_hf(
    model_dir: Path,
    out_path: Path,
    layer_range: LayerRange,
    is_first: bool,
    is_last: bool,
) -> Path:
    import gguf  # type: ignore[import-not-found]

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    model_type = str(cfg.get("model_type", "llama"))
    arch = _hf_arch_to_gguf_arch(model_type)

    n_local = layer_range.count
    n_embd = int(cfg["hidden_size"])
    n_vocab = int(cfg["vocab_size"])
    n_ff = int(cfg["intermediate_size"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv = int(cfg.get("num_key_value_heads", n_heads))
    n_ctx_train = min(32768, int(cfg.get("max_position_embeddings", 4096)))
    rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
    rope_theta = float(cfg.get("rope_theta", 10000.0))

    raw_bos = cfg.get("bos_token_id", 1)
    bos_id = int(raw_bos[0] if isinstance(raw_bos, list) else (raw_bos if raw_bos is not None else 0))
    raw_eos = cfg.get("eos_token_id", 2)
    eos_id = int(raw_eos[0] if isinstance(raw_eos, list) else (raw_eos if raw_eos is not None else 2))

    writer = gguf.GGUFWriter(str(out_path), arch)
    writer.add_name(f"{model_dir.name}-shard-{layer_range.start}-{layer_range.end}")
    writer.add_context_length(n_ctx_train)
    writer.add_embedding_length(n_embd)
    writer.add_block_count(n_local)
    writer.add_feed_forward_length(n_ff)
    writer.add_head_count(n_heads)
    writer.add_head_count_kv(n_kv)
    writer.add_layer_norm_rms_eps(rms_eps)
    writer.add_rope_freq_base(rope_theta)

    head_dim = cfg.get("head_dim")
    if isinstance(head_dim, int) and head_dim > 0 and head_dim * n_heads != n_embd:
        writer.add_key_length(head_dim)
        writer.add_value_length(head_dim)

    if cfg.get("use_sliding_window") and isinstance(cfg.get("sliding_window"), int):
        writer.add_sliding_window(int(cfg["sliding_window"]))

    rope_scaling = cfg.get("rope_scaling")
    if isinstance(rope_scaling, dict):
        rtype = str(rope_scaling.get("rope_type") or rope_scaling.get("type") or "").lower()
        factor = rope_scaling.get("factor")
        if rtype in ("linear", "yarn") and factor is not None:
            writer.add_rope_scaling_type(
                gguf.RopeScalingType.YARN if rtype == "yarn" else gguf.RopeScalingType.LINEAR
            )
            writer.add_rope_scaling_factor(float(factor))
            orig_ctx = rope_scaling.get("original_max_position_embeddings")
            if isinstance(orig_ctx, int) and orig_ctx > 0:
                writer.add_rope_scaling_orig_ctx_len(orig_ctx)

    # Host tokenizes using HF AutoTokenizer; llama.cpp only needs vocab metadata sized to n_vocab.
    writer.add_tokenizer_model("llama")
    writer.add_token_list([f"t{i}" for i in range(n_vocab)])
    writer.add_token_scores([0.0] * n_vocab)
    writer.add_token_types([1] * n_vocab)
    writer.add_bos_token_id(bos_id)
    writer.add_eos_token_id(eos_id)

    weight_map = _find_safetensors_weight_map(model_dir)
    needed_prefixes = [f"model.layers.{i}." for i in range(layer_range.start, layer_range.end + 1)]
    if is_first:
        needed_prefixes.append("model.embed_tokens.")
    if is_last:
        needed_prefixes.extend(["model.norm.", "lm_head.", "model.embed_tokens."])
    prefix_tuple = tuple(needed_prefixes)

    by_file: dict[Path, list[str]] = {}
    for k, fpath in weight_map.items():
        if k.startswith(prefix_tuple):
            by_file.setdefault(fpath, []).append(k)

    from safetensors import safe_open

    handles: dict[Path, Any] = {}
    try:
        for fpath in by_file:
            handles[fpath] = safe_open(str(fpath), framework="pt", device="cpu")

        def load_np(tensor_name: str, dtype: torch.dtype) -> np.ndarray:
            fpath = weight_map[tensor_name]
            return handles[fpath].get_tensor(tensor_name).to(dtype=dtype).contiguous().numpy()

        if is_first:
            writer.add_tensor("token_embd.weight", load_np("model.embed_tokens.weight", torch.float16))
        else:
            _add_dummy_token_embd(writer, n_vocab=n_vocab, n_embd=n_embd)

        attn_proj_map = [
            ("q_proj", "attn_q"),
            ("k_proj", "attn_k"),
            ("v_proj", "attn_v"),
            ("o_proj", "attn_output"),
        ]
        for new_idx, old_idx in enumerate(range(layer_range.start, layer_range.end + 1)):
            base = f"model.layers.{old_idx}"
            writer.add_tensor(f"blk.{new_idx}.attn_norm.weight", load_np(f"{base}.input_layernorm.weight", torch.float32))
            writer.add_tensor(
                f"blk.{new_idx}.ffn_norm.weight",
                load_np(f"{base}.post_attention_layernorm.weight", torch.float32),
            )
            for hf_name, gg_name in attn_proj_map:
                w_key = f"{base}.self_attn.{hf_name}.weight"
                writer.add_tensor(f"blk.{new_idx}.{gg_name}.weight", load_np(w_key, torch.float16))
                b_key = f"{base}.self_attn.{hf_name}.bias"
                if b_key in weight_map:
                    writer.add_tensor(f"blk.{new_idx}.{gg_name}.bias", load_np(b_key, torch.float32))

            q_norm_key = f"{base}.self_attn.q_norm.weight"
            k_norm_key = f"{base}.self_attn.k_norm.weight"
            if q_norm_key in weight_map:
                writer.add_tensor(f"blk.{new_idx}.attn_q_norm.weight", load_np(q_norm_key, torch.float32))
            if k_norm_key in weight_map:
                writer.add_tensor(f"blk.{new_idx}.attn_k_norm.weight", load_np(k_norm_key, torch.float32))

            writer.add_tensor(f"blk.{new_idx}.ffn_gate.weight", load_np(f"{base}.mlp.gate_proj.weight", torch.float16))
            writer.add_tensor(f"blk.{new_idx}.ffn_up.weight", load_np(f"{base}.mlp.up_proj.weight", torch.float16))
            writer.add_tensor(f"blk.{new_idx}.ffn_down.weight", load_np(f"{base}.mlp.down_proj.weight", torch.float16))

        if is_last:
            writer.add_tensor("output_norm.weight", load_np("model.norm.weight", torch.float32))
            if "lm_head.weight" in weight_map:
                writer.add_tensor("output.weight", load_np("lm_head.weight", torch.float16))
            elif "model.embed_tokens.weight" in weight_map:
                writer.add_tensor("output.weight", load_np("model.embed_tokens.weight", torch.float16))
        else:
            # Omit `output.weight` so llama.cpp ties output to token_embd with 0 extra VRAM.
            writer.add_tensor("output_norm.weight", np.ones((n_embd,), dtype=np.float32))

        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        for h in handles.values():
            if hasattr(h, "close"):
                try:
                    h.close()
                except Exception:
                    pass
        writer.close()

    return out_path


def _copy_gguf_kv(reader: Any, writer: Any, arch: str, local_layers: int) -> None:
    import gguf  # type: ignore[import-not-found]

    skip_keys = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture"}
    vtype_handlers = {
        gguf.GGUFValueType.UINT8: lambda k, v: writer.add_uint8(k, int(v)),
        gguf.GGUFValueType.INT8: lambda k, v: writer.add_int8(k, int(v)),
        gguf.GGUFValueType.UINT16: lambda k, v: writer.add_uint16(k, int(v)),
        gguf.GGUFValueType.INT16: lambda k, v: writer.add_int16(k, int(v)),
        gguf.GGUFValueType.UINT32: lambda k, v: writer.add_uint32(k, int(v)),
        gguf.GGUFValueType.INT32: lambda k, v: writer.add_int32(k, int(v)),
        gguf.GGUFValueType.FLOAT32: lambda k, v: writer.add_float32(k, float(v)),
        gguf.GGUFValueType.UINT64: lambda k, v: writer.add_uint64(k, int(v)),
        gguf.GGUFValueType.INT64: lambda k, v: writer.add_int64(k, int(v)),
        gguf.GGUFValueType.FLOAT64: lambda k, v: writer.add_float64(k, float(v)),
        gguf.GGUFValueType.BOOL: lambda k, v: writer.add_bool(k, bool(v)),
        gguf.GGUFValueType.STRING: lambda k, v: writer.add_string(k, str(v)),
    }

    for key, field in reader.fields.items():
        if key in skip_keys:
            continue
        if key == f"{arch}.block_count":
            writer.add_uint32(key, local_layers)
            continue
        val = field.contents()
        t = field.types[0]
        if t in vtype_handlers:
            vtype_handlers[t](key, val)
        elif t == gguf.GGUFValueType.ARRAY and len(field.types) > 1:
            elem_t = field.types[1]
            if elem_t == gguf.GGUFValueType.STRING:
                writer.add_array(key, [str(x) for x in val])
            elif elem_t in (gguf.GGUFValueType.FLOAT32, gguf.GGUFValueType.FLOAT64):
                writer.add_array(key, [float(x) for x in val])
            elif elem_t in (
                gguf.GGUFValueType.INT32,
                gguf.GGUFValueType.UINT32,
                gguf.GGUFValueType.INT64,
                gguf.GGUFValueType.UINT64,
                gguf.GGUFValueType.INT16,
                gguf.GGUFValueType.UINT16,
                gguf.GGUFValueType.INT8,
                gguf.GGUFValueType.UINT8,
            ):
                writer.add_array(key, [int(x) for x in val])


def _build_shard_gguf_from_gguf(
    src_gguf: Path,
    out_path: Path,
    layer_range: LayerRange,
    is_first: bool,
    is_last: bool,
) -> Path:
    import gguf  # type: ignore[import-not-found]

    reader = gguf.GGUFReader(str(src_gguf))
    meta = read_gguf_metadata(src_gguf)
    writer = gguf.GGUFWriter(str(out_path), meta.arch)
    _copy_gguf_kv(reader, writer, meta.arch, layer_range.count)

    token_embd_tensor = None
    output_weight_written = False
    layer_re = re.compile(r"^blk\.(\d+)\.(.+)$")

    for tensor in reader.tensors:
        name = tensor.name
        m = layer_re.match(name)
        if m:
            idx = int(m.group(1))
            if layer_range.start <= idx <= layer_range.end:
                new_idx = idx - layer_range.start
                writer.add_tensor(f"blk.{new_idx}.{m.group(2)}", tensor.data, raw_dtype=tensor.tensor_type)
        elif name == "token_embd.weight":
            token_embd_tensor = tensor
            if is_first:
                writer.add_tensor(name, tensor.data, raw_dtype=tensor.tensor_type)
            else:
                _add_dummy_token_embd(writer, n_vocab=meta.vocab_size, n_embd=meta.hidden_size)
        elif name == "output_norm.weight":
            if is_last:
                writer.add_tensor(name, tensor.data, raw_dtype=tensor.tensor_type)
            else:
                writer.add_tensor(name, np.ones((meta.hidden_size,), dtype=np.float32))
        elif name == "output.weight":
            if is_last:
                writer.add_tensor(name, tensor.data, raw_dtype=tensor.tensor_type)
                output_weight_written = True

    if is_last and not output_weight_written and token_embd_tensor is not None:
        writer.add_tensor("output.weight", token_embd_tensor.data, raw_dtype=token_embd_tensor.tensor_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return out_path


def ensure_vulkan_shard_gguf(
    model_dir: str | Path,
    layer_range: LayerRange,
    is_first: bool,
    is_last: bool,
) -> Path:
    """Return path to cached GGUF shard containing only `layer_range`."""
    path = Path(model_dir)
    if not path.exists():
        raise FileNotFoundError(f"Model path not found: {path}")

    gguf_src = resolve_gguf_file(path)
    src_mtime = gguf_src.stat().st_mtime if gguf_src else (path / "config.json").stat().st_mtime
    cache_path = _shard_cache_path(gguf_src or path, layer_range, is_first=is_first, is_last=is_last)

    if cache_path.exists() and cache_path.stat().st_mtime >= src_mtime:
        logger.info("Using cached Vulkan GGUF shard: %s", cache_path)
        return cache_path

    tmp_path = cache_path.with_suffix(".gguf.tmp")
    logger.info(
        "Building Vulkan GGUF shard layers %s (first=%s, last=%s) -> %s",
        layer_range,
        is_first,
        is_last,
        cache_path,
    )
    try:
        if gguf_src is not None:
            _build_shard_gguf_from_gguf(gguf_src, tmp_path, layer_range, is_first, is_last)
        else:
            _build_shard_gguf_from_hf(path, tmp_path, layer_range, is_first, is_last)
        os.replace(tmp_path, cache_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return cache_path


@dataclass
class VulkanLoadedShard:
    """Loaded llama.cpp Vulkan model shard implementing the `LoadedShard` surface."""

    model_dir: Path
    gguf_shard_path: Path
    layer_range: LayerRange
    is_first: bool
    is_last: bool
    device: Any  # ComputeDevice(type="vulkan", index=...)
    tensor_device: torch.device
    dtype: torch.dtype
    n_embd: int
    n_vocab: int
    n_ctx: int
    n_batch: int
    model_ptr: Any
    ctx_ptr: Any
    _llama_cpp: Any
    _ggml_base: Any
    _keepalive_refs: list[Any] = field(default_factory=list)
    _capture_state: dict[str, Any] = field(default_factory=dict)
    _closed: bool = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.ctx_ptr:
                self._llama_cpp.llama_free(self.ctx_ptr)
        except Exception:
            pass
        try:
            if self.model_ptr:
                self._llama_cpp.llama_model_free(self.model_ptr)
        except Exception:
            pass
        self.ctx_ptr = None
        self.model_ptr = None
        self._keepalive_refs.clear()

    def __del__(self) -> None:
        self.close()


def load_vulkan_shard_file(
    gguf_shard_path: str | Path,
    layer_range: LayerRange,
    is_first: bool,
    is_last: bool,
    device: Any,
    *,
    model_dir: str | Path | None = None,
    use_cpu: bool = False,
) -> VulkanLoadedShard:
    """Open an already-sliced GGUF shard on Vulkan GPU (or CPU when `use_cpu=True`)."""
    shard_path = Path(gguf_shard_path)
    llama_cpp, ggml_lib, ggml_base = _ensure_llama_and_ggml()
    meta = read_gguf_metadata(shard_path)

    mparams = llama_cpp.llama_model_default_params()
    keepalive_refs: list[Any] = []
    if use_cpu:
        mparams.n_gpu_layers = 0
        mparams.main_gpu = 0
        mparams.split_mode = llama_cpp.LLAMA_SPLIT_MODE_NONE
    else:
        vk_info = get_vulkan_device(getattr(device, "index", None))
        ggml_dev = ggml_lib.ggml_backend_dev_get(vk_info.ggml_dev_index)
        if not ggml_dev:
            raise RuntimeError(f"Failed to acquire ggml handle for {vk_info.name} ({vk_info.description}).")
        dev_arr = (ctypes.c_void_p * 2)(ggml_dev, None)
        mparams.n_gpu_layers = -1
        mparams.main_gpu = 0
        mparams.split_mode = llama_cpp.LLAMA_SPLIT_MODE_NONE
        dev_ptr_type = llama_cpp.llama_model_params._fields_[0][1]
        mparams.devices = ctypes.cast(dev_arr, dev_ptr_type)
        keepalive_refs.append(dev_arr)

    model_ptr = llama_cpp.llama_model_load_from_file(str(shard_path).encode("utf-8"), mparams)
    if not model_ptr:
        raise RuntimeError(
            f"llama.cpp failed to load shard GGUF: {shard_path}"
        )

    env_ctx = int(os.environ.get("LLMRUN_VULKAN_N_CTX", str(_DEFAULT_N_CTX)))
    n_ctx = max(256, min(meta.context_length, env_ctx))
    n_batch = min(_DEFAULT_N_BATCH, n_ctx)

    capture_state: dict[str, Any] = {
        "target_name": f"l_out-{layer_range.count - 1}".encode("ascii"),
        "act": None,
        "abort": False,
    }

    cparams = llama_cpp.llama_context_default_params()
    cparams.n_ctx = n_ctx
    cparams.n_batch = n_batch
    cparams.n_ubatch = n_batch

    if not is_last:
        cb_type = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_bool, ctypes.c_void_p)
        target_name = capture_state["target_name"]

        def _cb_eval(tensor_ptr: Any, ask: bool, _ud: Any) -> bool:
            name = ggml_base.ggml_get_name(tensor_ptr)
            if ask:
                return name == target_name
            if name == target_name:
                nbytes = int(ggml_base.ggml_nbytes(tensor_ptr))
                buf = (ctypes.c_uint8 * nbytes)()
                ggml_base.ggml_backend_tensor_get(tensor_ptr, buf, 0, nbytes)
                capture_state["act"] = np.frombuffer(buf, dtype=np.float32).copy()
                # Returning False skips trailing result_norm + lm_head on non-last shards.
                return False
            return True

        cb_ref = cb_type(_cb_eval)
        cparams.cb_eval = cb_ref
        keepalive_refs.append(cb_ref)

    ctx_ptr = llama_cpp.llama_init_from_model(model_ptr, cparams)
    if not ctx_ptr:
        llama_cpp.llama_model_free(model_ptr)
        raise RuntimeError(
            f"llama.cpp failed to create context (n_ctx={n_ctx}) for {shard_path}"
        )

    return VulkanLoadedShard(
        model_dir=Path(model_dir) if model_dir is not None else shard_path,
        gguf_shard_path=shard_path,
        layer_range=layer_range,
        is_first=is_first,
        is_last=is_last,
        device=device,
        tensor_device=torch.device("cpu"),
        dtype=torch.float32,
        n_embd=meta.hidden_size,
        n_vocab=meta.vocab_size,
        n_ctx=n_ctx,
        n_batch=n_batch,
        model_ptr=model_ptr,
        ctx_ptr=ctx_ptr,
        _llama_cpp=llama_cpp,
        _ggml_base=ggml_base,
        _keepalive_refs=keepalive_refs,
        _capture_state=capture_state,
    )


def load_vulkan_shard(
    model_dir: str | Path,
    layer_range: LayerRange,
    is_first: bool,
    is_last: bool,
    device: Any,
) -> VulkanLoadedShard:
    """Build/open the GGUF shard for `layer_range` and load it onto a Vulkan GPU."""
    gguf_shard_path = ensure_vulkan_shard_gguf(
        model_dir=model_dir,
        layer_range=layer_range,
        is_first=is_first,
        is_last=is_last,
    )
    return load_vulkan_shard_file(
        gguf_shard_path=gguf_shard_path,
        layer_range=layer_range,
        is_first=is_first,
        is_last=is_last,
        device=device,
        model_dir=model_dir,
        use_cpu=False,
    )


class VulkanShardEngine:
    """Executes layer-shard forward passes on a Vulkan GPU via llama.cpp."""

    def __init__(self, shard: VulkanLoadedShard) -> None:
        self.shard = shard
        self._lock = threading.Lock()
        self._active_session_id: str | None = None
        self._llama = shard._llama_cpp
        self._batch_tokens = (
            self._llama.llama_batch_init(shard.n_batch, 0, 1) if shard.is_first else None
        )
        self._batch_embd = self._llama.llama_batch_init(shard.n_batch, shard.n_embd, 1)

    def clear_session(self, session_id: str | None = None) -> None:
        with self._lock:
            if session_id is None or session_id == self._active_session_id:
                mem = self._llama.llama_get_memory(self.shard.ctx_ptr)
                self._llama.llama_memory_clear(mem, True)
                self._active_session_id = None

    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Pass integer token IDs directly through to `forward_shard` on the Vulkan host."""
        if not self.shard.is_first:
            raise RuntimeError("embed_tokens() can only be called on the first shard (host).")
        return input_ids.detach().to(device="cpu", dtype=torch.long)

    def _populate_batch_meta(self, batch: Any, n_tok: int, pos_start: int, logits_mode: str) -> None:
        batch.n_tokens = n_tok
        for i in range(n_tok):
            batch.pos[i] = pos_start + i
            batch.n_seq_id[i] = 1
            batch.seq_id[i][0] = 0
            if logits_mode == "all":
                batch.logits[i] = 1
            elif logits_mode == "last":
                batch.logits[i] = 1 if i == n_tok - 1 else 0
            else:
                batch.logits[i] = 0

    def _run_token_chunk(self, chunk_ids: np.ndarray, pos_start: int, logits_mode: str) -> None:
        assert self._batch_tokens is not None
        n_tok = int(chunk_ids.shape[0])
        batch = self._batch_tokens
        for i in range(n_tok):
            batch.token[i] = int(chunk_ids[i])
        self._populate_batch_meta(batch, n_tok, pos_start, logits_mode)
        rc = self._llama.llama_decode(self.shard.ctx_ptr, batch)
        if rc != 0:
            raise RuntimeError(f"llama_decode (token mode) failed with code {rc}")

    def _run_embd_chunk(self, chunk_embd: np.ndarray, pos_start: int, logits_mode: str) -> None:
        n_tok = int(chunk_embd.shape[0])
        batch = self._batch_embd
        flat = np.ascontiguousarray(chunk_embd, dtype=np.float32).reshape(-1)
        ctypes.memmove(batch.embd, flat.ctypes.data, flat.nbytes)
        self._populate_batch_meta(batch, n_tok, pos_start, logits_mode)
        rc = self._llama.llama_decode(self.shard.ctx_ptr, batch)
        if rc != 0:
            raise RuntimeError(f"llama_decode (embd mode) failed with code {rc}")

    def forward_shard(
        self,
        hidden_states: torch.Tensor,
        session_id: str,
        token_pos: int,
    ) -> torch.Tensor:
        """Run all assigned layers on Vulkan GPU and return hidden activations or final logits."""
        with self._lock:
            if token_pos == 0 or session_id != self._active_session_id:
                mem = self._llama.llama_get_memory(self.shard.ctx_ptr)
                self._llama.llama_memory_clear(mem, True)
                self._active_session_id = session_id

            use_tokens = self.shard.is_first and not hidden_states.is_floating_point()
            if use_tokens:
                ids_arr = hidden_states.detach().to(device="cpu", dtype=torch.int32).numpy()
                if ids_arr.ndim == 1:
                    ids_arr = ids_arr[None, :]
                batch_size, seq_len = ids_arr.shape
            else:
                emb_arr = hidden_states.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
                if emb_arr.ndim == 2:
                    emb_arr = emb_arr[None, :]
                batch_size, seq_len, _ = emb_arr.shape

            if batch_size != 1:
                raise ValueError(f"VulkanShardEngine currently expects batch_size=1, got {batch_size}.")
            if token_pos + seq_len > self.shard.n_ctx:
                raise RuntimeError(
                    f"Sequence length {token_pos + seq_len} exceeds Vulkan context limit n_ctx={self.shard.n_ctx}."
                )

            act_chunks: list[np.ndarray] = []

            for offset in range(0, seq_len, self.shard.n_batch):
                chunk_len = min(self.shard.n_batch, seq_len - offset)
                is_final_chunk = offset + chunk_len == seq_len
                if not self.shard.is_last:
                    logits_mode = "all"
                elif is_final_chunk:
                    logits_mode = "last"
                else:
                    logits_mode = "none"

                self.shard._capture_state["act"] = None

                if use_tokens:
                    self._run_token_chunk(
                        ids_arr[0, offset : offset + chunk_len],
                        pos_start=token_pos + offset,
                        logits_mode=logits_mode,
                    )
                else:
                    self._run_embd_chunk(
                        emb_arr[0, offset : offset + chunk_len, :],
                        pos_start=token_pos + offset,
                        logits_mode=logits_mode,
                    )

                if not self.shard.is_last:
                    captured = self.shard._capture_state.get("act")
                    if captured is None:
                        raise RuntimeError(
                            f"Vulkan cb_eval failed to capture {self.shard._capture_state['target_name']!r}."
                        )
                    act_chunks.append(captured.reshape(chunk_len, self.shard.n_embd))

            if self.shard.is_last:
                logits_ptr = self._llama.llama_get_logits_ith(self.shard.ctx_ptr, -1)
                if not logits_ptr:
                    raise RuntimeError("llama_get_logits_ith returned NULL on last shard.")
                logits_np = np.ctypeslib.as_array(logits_ptr, shape=(self.shard.n_vocab,)).copy()
                return torch.from_numpy(logits_np).unsqueeze(0)

            full_act = np.concatenate(act_chunks, axis=0)
            return torch.from_numpy(full_act).unsqueeze(0)

    def close(self) -> None:
        with self._lock:
            if getattr(self, "_batch_tokens", None) is not None:
                try:
                    self._llama.llama_batch_free(self._batch_tokens)
                except Exception:
                    pass
                self._batch_tokens = None
            if getattr(self, "_batch_embd", None) is not None:
                try:
                    self._llama.llama_batch_free(self._batch_embd)
                except Exception:
                    pass
                self._batch_embd = None
        self.shard.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class GGUFTokenizerWrapper:
    """Minimal AutoTokenizer-compatible wrapper for standalone `.gguf` models without HF tokenizer files."""

    def __init__(self, gguf_path: str | Path) -> None:
        llama_cpp, _, _ = _ensure_llama_and_ggml()
        self._llama = llama_cpp
        mparams = llama_cpp.llama_model_default_params()
        mparams.vocab_only = True
        self._model = llama_cpp.llama_model_load_from_file(str(gguf_path).encode("utf-8"), mparams)
        if not self._model:
            raise RuntimeError(f"Failed to load GGUF vocabulary from {gguf_path}")
        self._vocab = llama_cpp.llama_model_get_vocab(self._model)
        self.eos_token_id = int(llama_cpp.llama_vocab_eos(self._vocab))
        self.bos_token_id = int(llama_cpp.llama_vocab_bos(self._vocab))
        self.unk_token_id = None
        self.chat_template = None

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        return_tensors: str | None = None,
    ) -> Any:
        raw = text.encode("utf-8")
        cap = max(len(raw) + 8, 64)
        buf = (self._llama.llama_token * cap)()
        n = self._llama.llama_tokenize(
            self._vocab, raw, len(raw), buf, cap, add_special_tokens, True
        )
        if n < 0:
            cap = -n + 8
            buf = (self._llama.llama_token * cap)()
            n = self._llama.llama_tokenize(
                self._vocab, raw, len(raw), buf, cap, add_special_tokens, True
            )
        ids = [int(buf[i]) for i in range(max(0, n))]
        if return_tensors == "pt":
            return torch.tensor([ids], dtype=torch.long)
        return ids

    def decode(self, token_ids: Any, skip_special_tokens: bool = True) -> str:
        out = bytearray()
        piece = ctypes.create_string_buffer(256)
        for tid in token_ids:
            tid_int = int(tid)
            if skip_special_tokens and self._llama.llama_vocab_is_control(self._vocab, tid_int):
                continue
            n = self._llama.llama_token_to_piece(self._vocab, tid_int, piece, 256, 0, False)
            if n > 0:
                out.extend(piece.raw[:n])
        return out.decode("utf-8", errors="replace")

    def convert_tokens_to_ids(self, token: str) -> int | None:
        ids = self.encode(token, add_special_tokens=False)
        return ids[0] if len(ids) == 1 else None

    def __del__(self) -> None:
        if getattr(self, "_model", None):
            try:
                self._llama.llama_model_free(self._model)
            except Exception:
                pass
            self._model = None
