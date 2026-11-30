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
from typing import Any

import torch
import torch.nn as nn
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig as HFGenerationConfig

from src.model.shard import LayerRange


@dataclass(frozen=True)
class ComputeDevice:
    """Device handle for non-PyTorch accelerator backends such as llama.cpp + Vulkan."""

    type: str
    index: int | None = None

    def to_torch_device(self) -> torch.device:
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
    device: torch.device
    dtype: torch.dtype
    embed_tokens: nn.Module | None
    rotary_emb: nn.Module | None
    layers: nn.ModuleDict
    norm: nn.Module | None
    lm_head: nn.Module | None


def resolve_device(preference: str = "auto") -> torch.device | ComputeDevice:
    """Select CUDA GPU, Vulkan (AMD/generic GPU), or CPU based on preference."""
    pref = (preference or "auto").strip()
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        from src.model.vulkan_backend import is_vulkan_available

        if is_vulkan_available():
            return ComputeDevice(type="vulkan", index=0)
        return torch.device("cpu")

    if pref == "vulkan" or pref.startswith("vulkan:"):
        from src.model.vulkan_backend import get_vulkan_device

        idx = int(pref.split(":", 1)[1]) if ":" in pref else None
        vk_info = get_vulkan_device(idx)
        return ComputeDevice(type="vulkan", index=vk_info.index)

    if pref.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device '{pref}', but CUDA is not available.")
    return torch.device(pref)


def get_device_name(device: torch.device | ComputeDevice) -> str:
    """Return a human-readable device name (e.g. 'Tesla T4', 'Radeon RX 5500M', or 'cpu')."""
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        return str(torch.cuda.get_device_name(idx))
    if device.type == "vulkan":
        from src.model.vulkan_backend import get_vulkan_device_name

        return get_vulkan_device_name(device.index)
    return "cpu"


def get_free_memory_bytes(device: torch.device | ComputeDevice) -> int:
    """Return available VRAM (for CUDA/Vulkan) or system RAM (for CPU) in bytes."""
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        free_bytes, _ = torch.cuda.mem_get_info(idx)
        return int(free_bytes)
    if device.type == "vulkan":
        from src.model.vulkan_backend import get_vulkan_free_memory_bytes

        return get_vulkan_free_memory_bytes(device.index)

    # Cross-platform system RAM check without requiring extra dependencies.
    if os.name == "nt":
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return int(stat.ullAvailPhys)

    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                return kb * 1024

    # Conservative fallback (4 GiB) if OS memory query is unavailable.
    return 4 * 1024 * 1024 * 1024


def read_model_config(model_dir: str | Path) -> Any:
    """Read model config metadata from HF `config.json` or a `.gguf` file without loading weights."""
    path = Path(model_dir)
    if not path.exists():
        raise FileNotFoundError(f"Model directory not found: {path}")
    from src.model.vulkan_backend import read_gguf_metadata, resolve_gguf_file

    gguf_file = resolve_gguf_file(path)
    if gguf_file is not None:
        return read_gguf_metadata(gguf_file)
    return AutoConfig.from_pretrained(str(path), local_files_only=True)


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
    if device.type == "vulkan":
        from src.model.vulkan_backend import load_vulkan_shard

        return load_vulkan_shard(
            model_dir=path,
            layer_range=layer_range,
            is_first=is_first,
            is_last=is_last,
            device=device,
        )

    assert isinstance(device, torch.device)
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
