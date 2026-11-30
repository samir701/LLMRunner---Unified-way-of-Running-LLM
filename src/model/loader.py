"""Model loader: reads config/manifest and loads ONLY this machine's assigned layer shard.

Only this module knows where model files live on disk. Everything else asks
it for a LoadedShard or tokenizer.
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import json
import os
from pathlib import Path
import platform
from types import SimpleNamespace
from typing import Any

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

try:
    from safetensors import safe_open
except ImportError:
    safe_open = None  # type: ignore[assignment]

try:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig as HFGenerationConfig
except ImportError:
    AutoConfig = None  # type: ignore[assignment]
    AutoModelForCausalLM = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]
    HFGenerationConfig = None  # type: ignore[assignment]

from src.model.shard import LayerRange


@dataclass(frozen=True)
class ComputeDevice:
    """Device handle for llama.cpp backends (`vulkan`, `hybrid`, `llama-cpu`)."""

    type: str
    index: int | None = None

    def to_torch_device(self) -> Any:
        if torch is None:
            return "cpu"
        return torch.device("cpu")

    def __str__(self) -> str:
        return f"{self.type}:{self.index}" if self.index is not None else self.type


@dataclass
class LoadedShard:
    """Holds only the model components belonging to this machine's layer range."""

    model_dir: Path
    config: Any
    layer_range: LayerRange
    is_first: bool
    is_last: bool
    device: Any
    dtype: Any
    embed_tokens: Any
    rotary_emb: Any
    layers: Any
    norm: Any
    lm_head: Any


def _cpu_label() -> str:
    from src.model.vulkan_backend import is_android_environment

    arch = platform.machine() or "cpu"
    if is_android_environment():
        return f"Android {arch} CPU (llama.cpp)"
    return f"{arch} CPU (llama.cpp)"


def resolve_device(preference: str = "auto") -> Any:
    """Select CUDA GPU, Vulkan/hybrid (desktop AMD or phone GPU+CPU+RAM), llama-cpu, or PyTorch CPU."""
    from src.model.vulkan_backend import (
        get_vulkan_device,
        is_android_environment,
        is_llama_cpp_available,
        is_vulkan_available,
    )

    pref = (preference or "auto").strip()
    cuda_ok = torch is not None and torch.cuda.is_available()

    if pref == "auto":
        if cuda_ok:
            return torch.device("cuda")
        if is_android_environment():
            if is_vulkan_available():
                return ComputeDevice(type="hybrid", index=0)
            if is_llama_cpp_available():
                return ComputeDevice(type="llama-cpu")
        if is_vulkan_available():
            return ComputeDevice(type="vulkan", index=0)
        if torch is not None:
            return torch.device("cpu")
        if is_llama_cpp_available():
            return ComputeDevice(type="llama-cpu")
        raise RuntimeError("No supported backend available (install PyTorch or llama-cpp-python).")

    if pref in ("hybrid", "phone") or pref.startswith("hybrid:"):
        idx = int(pref.split(":", 1)[1]) if ":" in pref else 0
        if is_vulkan_available():
            return ComputeDevice(type="hybrid", index=idx)
        if is_llama_cpp_available():
            return ComputeDevice(type="llama-cpu")
        if torch is not None:
            return torch.device("cpu")
        raise RuntimeError("Hybrid/phone mode requires llama-cpp-python or PyTorch.")

    if pref == "llama-cpu":
        if not is_llama_cpp_available():
            raise RuntimeError("Requested 'llama-cpu', but llama-cpp-python is not installed.")
        return ComputeDevice(type="llama-cpu")

    if pref == "vulkan" or pref.startswith("vulkan:"):
        idx = int(pref.split(":", 1)[1]) if ":" in pref else None
        vk_info = get_vulkan_device(idx)
        return ComputeDevice(type="vulkan", index=vk_info.index)

    if pref.startswith("cuda") and not cuda_ok:
        raise RuntimeError(f"Requested device '{pref}', but CUDA is not available.")

    if pref == "cpu" and torch is None:
        if is_llama_cpp_available():
            return ComputeDevice(type="llama-cpu")
        raise RuntimeError("Requested 'cpu', but neither PyTorch nor llama-cpp-python is installed.")

    assert torch is not None
    return torch.device(pref)


def get_device_name(device: Any) -> str:
    """Return a human-readable device name (e.g. 'Tesla T4', 'Radeon RX 5500M', 'Adreno + CPU')."""
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        return str(torch.cuda.get_device_name(idx))
    if device.type == "vulkan":
        from src.model.vulkan_backend import get_vulkan_device_name

        return get_vulkan_device_name(device.index)
    if device.type == "hybrid":
        from src.model.vulkan_backend import get_vulkan_device_name, is_vulkan_available

        if is_vulkan_available():
            return f"{get_vulkan_device_name(device.index)} + CPU"
        return _cpu_label()
    if device.type == "llama-cpu":
        return _cpu_label()
    return "cpu"


def get_free_memory_bytes(device: Any) -> int:
    """Return available VRAM (for CUDA/Vulkan) or safe system RAM (for hybrid/CPU) in bytes."""
    from src.model.vulkan_backend import (
        get_system_ram_bytes,
        get_vulkan_free_memory_bytes,
        safe_mobile_memory_budget,
    )

    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        free_bytes, _ = torch.cuda.mem_get_info(idx)
        return int(free_bytes)
    if device.type == "vulkan":
        return get_vulkan_free_memory_bytes(device.index)
    if device.type in ("hybrid", "llama-cpu"):
        avail_sys, _ = get_system_ram_bytes()
        return safe_mobile_memory_budget(avail_sys)

    avail_sys, _ = get_system_ram_bytes()
    return safe_mobile_memory_budget(avail_sys)


def read_model_config(model_dir: str | Path) -> Any:
    """Read model config metadata from HF `config.json` or a `.gguf` file without loading weights."""
    path = Path(model_dir)
    if not path.exists():
        raise FileNotFoundError(f"Model directory not found: {path}")
    from src.model.vulkan_backend import read_gguf_metadata, resolve_gguf_file

    gguf_file = resolve_gguf_file(path)
    if gguf_file is not None:
        return read_gguf_metadata(gguf_file)
    if AutoConfig is not None:
        return AutoConfig.from_pretrained(str(path), local_files_only=True)
    cfg_path = path / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Model config.json not found in: {path}")
    return SimpleNamespace(**json.loads(cfg_path.read_text(encoding="utf-8")))


def get_num_layers(model_config: Any) -> int:
    """Extract total transformer layer count from a Hugging Face or GGUF config."""
    for attr in ("num_hidden_layers", "n_layer", "num_layers"):
        val = getattr(model_config, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    raise ValueError("Could not determine layer count from model config.json.")


def load_tokenizer(model_dir: str | Path) -> Any:
    """Load the model's tokenizer (used by the host only)."""
    path = Path(model_dir)
    from src.model.vulkan_backend import GGUFTokenizerWrapper, resolve_gguf_file

    gguf_file = resolve_gguf_file(path)
    if gguf_file is not None:
        tok_dir = gguf_file.parent
        if (tok_dir / "tokenizer.json").exists() or (tok_dir / "tokenizer_config.json").exists():
            return AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
        return GGUFTokenizerWrapper(gguf_file)
    return AutoTokenizer.from_pretrained(str(path), local_files_only=True)


def load_generation_eos_ids(model_dir: str | Path) -> set[int]:
    """Read official EOS token IDs from `generation_config.json` if present."""
    eos_ids: set[int] = set()
    gen_path = Path(model_dir) / "generation_config.json"
    if not gen_path.exists():
        return eos_ids
    try:
        hf_gen = HFGenerationConfig.from_pretrained(str(model_dir), local_files_only=True)
        eos = getattr(hf_gen, "eos_token_id", None)
        if isinstance(eos, int):
            eos_ids.add(eos)
        elif isinstance(eos, (list, tuple, set)):
            eos_ids.update(int(x) for x in eos)
    except Exception:
        pass
    return eos_ids


def _find_safetensors_files(model_dir: Path) -> dict[str, Path]:
    """Return mapping of tensor_name -> safetensors file path."""
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map", {})
        return {k: model_dir / v for k, v in weight_map.items()}

    single_path = model_dir / "model.safetensors"
    if single_path.exists():
        with safe_open(str(single_path), framework="pt", device="cpu") as f:
            return {k: single_path for k in f.keys()}

    raise FileNotFoundError(
        f"No model.safetensors or model.safetensors.index.json found in {model_dir}."
    )


def _needed_prefixes(layer_range: LayerRange, is_first: bool, is_last: bool) -> tuple[str, ...]:
    prefixes: list[str] = [
        f"model.layers.{i}." for i in range(layer_range.start, layer_range.end + 1)
    ]
    if is_first:
        prefixes.append("model.embed_tokens.")
    if is_last:
        prefixes.extend(["model.norm.", "lm_head."])
    return tuple(prefixes)


def _load_filtered_weights(
    weight_map: dict[str, Path],
    prefixes: tuple[str, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Load only tensors matching `prefixes` from safetensors files."""
    by_file: dict[Path, list[str]] = {}
    for key, file_path in weight_map.items():
        if key.startswith(prefixes):
            by_file.setdefault(file_path, []).append(key)

    loaded: dict[str, torch.Tensor] = {}
    target_device = str(device)
    for file_path, keys in by_file.items():
        with safe_open(str(file_path), framework="pt", device="cpu") as f:
            for key in keys:
                loaded[key] = f.get_tensor(key).to(dtype=dtype, device=target_device)
    return loaded


def load_model_shard(
    model_dir: str | Path,
    layer_range: LayerRange,
    is_first: bool,
    is_last: bool,
    device_pref: str = "auto",
) -> Any:
    """Load only the assigned layer shard into GPU/RAM and discard the rest."""
    path = Path(model_dir)
    device = resolve_device(device_pref)
    if device.type in ("vulkan", "hybrid", "llama-cpu"):
        from src.model.vulkan_backend import load_vulkan_shard

        return load_vulkan_shard(
            model_dir=path,
            layer_range=layer_range,
            is_first=is_first,
            is_last=is_last,
            device=device,
        )

    assert torch is not None and isinstance(device, torch.device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    config = read_model_config(path)
    weight_map = _find_safetensors_files(path)
    prefixes = _needed_prefixes(layer_range, is_first=is_first, is_last=is_last)
    weights = _load_filtered_weights(weight_map, prefixes, dtype=dtype, device=device)

    # Build module skeleton on meta device so unused layers consume zero RAM/VRAM.
    with torch.device("meta"):
        skeleton = AutoModelForCausalLM.from_config(config)

    inner_model = getattr(skeleton, "model", skeleton)
    all_layers = inner_model.layers

    shard_layers = nn.ModuleDict()
    for idx in range(layer_range.start, layer_range.end + 1):
        layer_mod = all_layers[idx].to_empty(device=device)
        prefix = f"model.layers.{idx}."
        layer_state = {
            k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)
        }
        layer_mod.load_state_dict(layer_state, strict=False, assign=True)
        layer_mod.eval()
        shard_layers[str(idx)] = layer_mod

    embed_tokens: nn.Module | None = None
    if is_first:
        embed_tokens = inner_model.embed_tokens.to_empty(device=device)
        embed_state = {
            k[len("model.embed_tokens.") :]: v
            for k, v in weights.items()
            if k.startswith("model.embed_tokens.")
        }
        embed_tokens.load_state_dict(embed_state, strict=False, assign=True)
        embed_tokens.eval()

    rotary_emb: nn.Module | None = getattr(inner_model, "rotary_emb", None)
    if rotary_emb is not None:
        rotary_cls = type(rotary_emb)
        init_params = inspect.signature(rotary_cls.__init__).parameters
        if "config" in init_params and "device" in init_params:
            rotary_emb = rotary_cls(config=config, device=device)
        elif "config" in init_params:
            rotary_emb = rotary_cls(config=config).to(device)
        else:
            with torch.device(device):
                rotary_emb = rotary_cls(config)
        if (
            hasattr(rotary_emb, "original_inv_freq")
            and isinstance(rotary_emb.original_inv_freq, torch.Tensor)
        ):
            rotary_emb.original_inv_freq = rotary_emb.original_inv_freq.to(device)
        rotary_emb.eval()

    norm: nn.Module | None = None
    lm_head: nn.Module | None = None
    if is_last:
        norm = inner_model.norm.to_empty(device=device)
        norm_state = {
            k[len("model.norm.") :]: v
            for k, v in weights.items()
            if k.startswith("model.norm.")
        }
        norm.load_state_dict(norm_state, strict=False, assign=True)
        norm.eval()

        lm_head = skeleton.lm_head.to_empty(device=device)
        lm_state = {
            k[len("lm_head.") :]: v
            for k, v in weights.items()
            if k.startswith("lm_head.")
        }
        # Handle tied embeddings if lm_head.weight was not stored separately.
        if not lm_state and "model.embed_tokens.weight" in weight_map:
            tied = _load_filtered_weights(
                weight_map, ("model.embed_tokens.",), dtype=dtype, device=device
            )
            if "model.embed_tokens.weight" in tied:
                lm_state["weight"] = tied["model.embed_tokens.weight"]
        lm_head.load_state_dict(lm_state, strict=False, assign=True)
        lm_head.eval()

    return LoadedShard(
        model_dir=path,
        config=config,
        layer_range=layer_range,
        is_first=is_first,
        is_last=is_last,
        device=device,
        dtype=dtype,
        embed_tokens=embed_tokens,
        rotary_emb=rotary_emb,
        layers=shard_layers,
        norm=norm,
        lm_head=lm_head,
    )
