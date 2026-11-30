"""Tests for Android/mobile phone GPU + CPU + RAM peer support (including torch-free paths)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.common import sampler as sampler_mod
from src.common import tensor_codec as codec_mod
from src.common.config import load_peer_config
from src.model.engine import ShardEngine
from src.model.loader import get_device_name, get_free_memory_bytes, load_model_shard, resolve_device
from src.model.shard import LayerRange, NodeMemoryInfo, compute_shard_assignments, validate_layer_ranges
from src.model.vulkan_backend import (
    _PureNumpySafetensors,
    is_llama_cpp_available,
    is_vulkan_available,
    safe_mobile_memory_budget,
)


def test_numpy_codec_and_sampler_match_pytorch(monkeypatch) -> None:
    arr = np.array([[1.25, -0.5, 3.5]], dtype=np.float32)
    t = torch.from_numpy(arr)

    # Compare NumPy vs PyTorch encoding and decoding.
    b_np, s_np, d_np = codec_mod.encode_tensor(arr)
    b_pt, s_pt, d_pt = codec_mod.encode_tensor(t)
    assert b_np == b_pt
    assert s_np == s_pt == [1, 3]
    assert d_np == d_pt == "float16"

    monkeypatch.setattr(codec_mod, "torch", None)
    decoded_np = codec_mod.decode_tensor(b_np, s_np, d_np)
    assert isinstance(decoded_np, np.ndarray)
    assert np.allclose(decoded_np, arr.astype(np.float16))

    # Verify NumPy sampler matches PyTorch deterministic & top-k/top-p paths.
    logits_np = np.array([[0.1, 2.5, 4.0, -1.0, 3.2]], dtype=np.float32)
    logits_pt = torch.from_numpy(logits_np)

    assert sampler_mod.sample_next_token(logits_pt, temperature=0.0, repetition_penalty=1.5, generated_ids=[2]) == 4
    monkeypatch.setattr(sampler_mod, "torch", None)
    assert sampler_mod.sample_next_token(logits_np, temperature=0.0, repetition_penalty=1.5, generated_ids=[2]) == 4

    sampled = sampler_mod.sample_next_token(
        logits_np,
        temperature=0.6,
        top_p=0.9,
        top_k=2,
        repetition_penalty=1.1,
        generated_ids=[0],
    )
    assert sampled in (2, 4)


def test_pure_numpy_safetensors_reads_bf16_without_torch(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    w_f32 = torch.tensor([[1.5, -2.25], [0.5, 4.0]], dtype=torch.float32)
    sf_path = tmp_path / "bf16.safetensors"
    save_file({"weight": w_f32.to(torch.bfloat16)}, str(sf_path))

    reader = _PureNumpySafetensors(sf_path)
    try:
        assert "weight" in reader.keys()
        out_f16 = reader.get_numpy("weight", np.float16)
        assert out_f16.dtype == np.float16
        assert np.allclose(out_f16.astype(np.float32), w_f32.numpy(), atol=2e-2)
    finally:
        reader.close()


def test_config_and_sharding_for_phone_hybrid_and_llama_cpu(tmp_path: Path, monkeypatch) -> None:
    for dev in ("hybrid", "phone", "llama-cpu"):
        pfile = tmp_path / f"{dev}.yaml"
        pfile.write_text(f'name: "pixel-8"\nmodel: "models/qwen"\ndevice: "{dev}"\n', encoding="utf-8")
        cfg = load_peer_config(pfile)
        assert cfg.device == dev

    # Simulate desktop GPU host + Android Adreno hybrid phone peer sharing layers.
    nodes = [
        NodeMemoryInfo("pc-host", free_memory_bytes=8 * 1024**3, device_type="vulkan", device_name="Radeon RX 6700 XT"),
        NodeMemoryInfo("phone-1", free_memory_bytes=6 * 1024**3, device_type="hybrid", device_name="Adreno (TM) 740 + CPU"),
    ]
    ranges = compute_shard_assignments(total_layers=24, nodes=nodes)
    validate_layer_ranges(ranges, total_layers=24)
    assert ranges[0].count > ranges[1].count
    assert ranges[1].count >= 3

    # Safe Android RAM headroom reserves OS memory instead of taking 100% RAM.
    monkeypatch.setenv("TERMUX_VERSION", "0.118")
    budget = safe_mobile_memory_budget(6 * 1024**3)
    assert 4 * 1024**3 <= budget < 5 * 1024**3


@pytest.mark.skipif(not is_llama_cpp_available(), reason="llama-cpp-python not installed")
def test_llama_cpu_and_hybrid_phone_modes_match_qwen2(tmp_path: Path) -> None:
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    full_model = Qwen2ForCausalLM(cfg).eval()
    full_model.save_pretrained(tmp_path, safe_serialization=True)

    dev0 = resolve_device("hybrid" if is_vulkan_available() else "llama-cpu")
    dev1 = resolve_device("llama-cpu")
    assert get_free_memory_bytes(dev0) > 0
    assert len(get_device_name(dev1)) > 0

    e0 = ShardEngine(load_model_shard(tmp_path, LayerRange(0, 1), is_first=True, is_last=False, device_pref=str(dev0)))
    e1 = ShardEngine(load_model_shard(tmp_path, LayerRange(2, 3), is_first=False, is_last=True, device_pref="llama-cpu"))
    try:
        ids = torch.tensor([[1, 5, 9]], dtype=torch.long)
        next_tok = torch.tensor([[7]], dtype=torch.long)

        with torch.inference_mode():
            ref1 = full_model(ids, use_cache=True)
            ref_logits1 = ref1.logits[:, -1, :]
            ref2 = full_model(next_tok, past_key_values=ref1.past_key_values, use_cache=True)
            ref_logits2 = ref2.logits[:, -1, :]

        # Drive e0 -> e1 using NumPy arrays (simulating torch-free Termux peer execution!).
        h0_np = e0.forward_shard(e0.embed_tokens(ids.numpy()), session_id="mob1", token_pos=0)
        assert isinstance(h0_np, np.ndarray)
        b0, sh0, dt0 = codec_mod.encode_tensor(h0_np)
        logits1_np = e1.forward_shard(
            codec_mod.decode_tensor(b0, sh0, dt0, as_numpy=True),
            session_id="mob1",
            token_pos=0,
        )
        assert isinstance(logits1_np, np.ndarray)
        assert np.allclose(logits1_np, ref_logits1.numpy(), atol=5e-2, rtol=5e-2)

        h0_2 = e0.forward_shard(e0.embed_tokens(next_tok.numpy()), session_id="mob1", token_pos=3)
        b2, sh2, dt2 = codec_mod.encode_tensor(h0_2)
        logits2_np = e1.forward_shard(
            codec_mod.decode_tensor(b2, sh2, dt2, as_numpy=True),
            session_id="mob1",
            token_pos=3,
        )
        assert np.allclose(logits2_np, ref_logits2.numpy(), atol=5e-2, rtol=5e-2)
    finally:
        e0.close()
        e1.close()


def test_cli_devices_and_peer_import_cleanly_without_torch(tmp_path: Path) -> None:
    """Verify Termux / mobile environment with PyTorch & transformers unavailable."""
    import subprocess
    import sys

    probe = """
import sys
class _BlockTorchAndHF:
    def find_spec(self, name, *args, **kwargs):
        root = name.split(".")[0]
        if root in ("torch", "transformers", "safetensors"):
            raise ImportError(f"Blocked {name} in mobile test")
sys.meta_path.insert(0, _BlockTorchAndHF())

from typer.testing import CliRunner
from src.cli import app
runner = CliRunner()
res = runner.invoke(app, ["devices"])
assert res.exit_code == 0, res.output
assert "llama-cpu" in res.output or "CPU" in res.output
res2 = runner.invoke(app, ["doctor"])
assert res2.exit_code == 0, res2.output
print("TORCH_FREE_CLI_OK")
"""
    out = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert out.returncode == 0, out.stderr + out.stdout
    assert "TORCH_FREE_CLI_OK" in out.stdout
