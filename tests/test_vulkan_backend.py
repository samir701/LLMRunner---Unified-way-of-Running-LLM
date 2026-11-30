"""Unit and hardware integration tests for llama.cpp + Vulkan (AMD GPU) backend."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.common.config import (
    HostConfig,
    PeerTarget,
    load_host_config,
    load_peer_config,
    parse_connect_url,
    parse_peer_spec,
)
from src.common.messages import MessageType, activate_msg
from src.common.sampler import sample_next_token
from src.common.tensor_codec import decode_tensor, encode_tensor
from src.common.transport import connect, listen
from src.host.coordinator import Coordinator
from src.host.session import ChatSession
from src.peer.worker import ShardWorker
from src.model.engine import ShardEngine
from src.model.loader import (
    get_device_name,
    get_free_memory_bytes,
    get_num_layers,
    load_model_shard,
    load_tokenizer,
    read_model_config,
    resolve_device,
)
from src.model.shard import (
    LayerRange,
    NodeMemoryInfo,
    compute_shard_assignments,
    validate_layer_ranges,
)
from src.model.vulkan_backend import is_vulkan_available, list_vulkan_devices


def test_config_accepts_vulkan_device_for_host_and_peer(tmp_path: Path) -> None:
    host_yaml = tmp_path / "host.yaml"
    host_yaml.write_text(
        """
model: "models/qwen"
device: "vulkan:0"
peers:
  - name: "amd-peer"
    mode: "inbound"
""",
        encoding="utf-8",
    )
    hcfg = load_host_config(host_yaml)
    assert hcfg.device == "vulkan:0"

    peer_yaml = tmp_path / "peer.yaml"
    peer_yaml.write_text(
        """
name: "amd-peer"
model: "models/qwen"
device: "vulkan"
""",
        encoding="utf-8",
    )
    pcfg = load_peer_config(peer_yaml)
    assert pcfg.device == "vulkan"

    bad_peer = tmp_path / "bad_peer.yaml"
    bad_peer.write_text(
        """
name: "amd-peer"
model: "models/qwen"
device: "vulkan:abc"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsupported device"):
        load_peer_config(bad_peer)


def test_shard_treats_vulkan_as_gpu_over_cpu_and_mixes_with_cuda() -> None:
    # Vulkan GPU peer should take bulk of layers over CPU host.
    nodes = [
        NodeMemoryInfo("cpu-host", free_memory_bytes=16 * 1024**3, device_type="cpu", device_name="cpu"),
        NodeMemoryInfo("amd-peer", free_memory_bytes=4 * 1024**3, device_type="vulkan", device_name="Radeon RX 5500M"),
    ]
    ranges = compute_shard_assignments(total_layers=24, nodes=nodes)
    validate_layer_ranges(ranges, total_layers=24)
    assert ranges[0].count == 1
    assert ranges[1].count == 23

    # Mixed Vulkan AMD + CUDA NVIDIA nodes share layers according to VRAM * throughput tier.
    mixed = [
        NodeMemoryInfo("amd-host", free_memory_bytes=4 * 1024**3, device_type="vulkan", device_name="Radeon RX 5500M"),
        NodeMemoryInfo("kaggle-t4", free_memory_bytes=15 * 1024**3, device_type="cuda", device_name="Tesla T4"),
    ]
    mixed_ranges = compute_shard_assignments(total_layers=24, nodes=mixed)
    validate_layer_ranges(mixed_ranges, total_layers=24)
    assert mixed_ranges[0].count >= 2
    assert mixed_ranges[1].count > mixed_ranges[0].count


@pytest.mark.skipif(not is_vulkan_available(), reason="Vulkan GPU not available")
def test_vulkan_device_discovery_and_discrete_priority() -> None:
    devs = list_vulkan_devices()
    assert len(devs) >= 1
    # Discrete GPUs (if present) must appear before integrated GPUs.
    seen_igpu = False
    for d in devs:
        if not d.is_discrete:
            seen_igpu = True
        else:
            assert not seen_igpu

    dev = resolve_device("vulkan")
    assert dev.type == "vulkan"
    assert get_free_memory_bytes(dev) > 0
    assert len(get_device_name(dev)) > 0

    if not torch.cuda.is_available():
        auto_dev = resolve_device("auto")
        assert auto_dev.type == "vulkan"
        assert auto_dev.index == 0


@pytest.mark.skipif(not is_vulkan_available(), reason="Vulkan GPU not available")
def test_vulkan_three_shard_and_mixed_cpu_pipeline_matches_qwen2(tmp_path: Path) -> None:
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

    s0 = load_model_shard(tmp_path, LayerRange(0, 0), is_first=True, is_last=False, device_pref="vulkan")
    s1 = load_model_shard(tmp_path, LayerRange(1, 2), is_first=False, is_last=False, device_pref="vulkan")
    s2 = load_model_shard(tmp_path, LayerRange(3, 3), is_first=False, is_last=True, device_pref="vulkan")
    e0 = ShardEngine(s0)
    e1 = ShardEngine(s1)
    e2 = ShardEngine(s2)

    try:
        input_ids = torch.tensor([[1, 5, 9]], dtype=torch.long)
        next_tok1 = torch.tensor([[7]], dtype=torch.long)
        next_tok2 = torch.tensor([[12]], dtype=torch.long)

        with torch.inference_mode():
            ref1 = full_model(input_ids, use_cache=True)
            ref_logits1 = ref1.logits[:, -1, :]
            ref2 = full_model(next_tok1, past_key_values=ref1.past_key_values, use_cache=True)
            ref_logits2 = ref2.logits[:, -1, :]
            ref3 = full_model(next_tok2, past_key_values=ref2.past_key_values, use_cache=True)
            ref_logits3 = ref3.logits[:, -1, :]

        # Step 1: prefill
        a0 = e0.forward_shard(e0.embed_tokens(input_ids), session_id="vk1", token_pos=0)
        b0, sh0, dt0 = encode_tensor(a0)
        a1 = e1.forward_shard(decode_tensor(b0, sh0, dt0), session_id="vk1", token_pos=0)
        b1, sh1, dt1 = encode_tensor(a1)
        logits1 = e2.forward_shard(decode_tensor(b1, sh1, dt1), session_id="vk1", token_pos=0)
        assert logits1.shape == (1, cfg.vocab_size)
        assert torch.allclose(logits1, ref_logits1, atol=5e-2, rtol=5e-2)

        # Step 2: decode @ pos 3
        a0_2 = e0.forward_shard(e0.embed_tokens(next_tok1), session_id="vk1", token_pos=3)
        b0_2, sh0_2, dt0_2 = encode_tensor(a0_2)
        a1_2 = e1.forward_shard(decode_tensor(b0_2, sh0_2, dt0_2), session_id="vk1", token_pos=3)
        b1_2, sh1_2, dt1_2 = encode_tensor(a1_2)
        logits2 = e2.forward_shard(decode_tensor(b1_2, sh1_2, dt1_2), session_id="vk1", token_pos=3)
        assert torch.allclose(logits2, ref_logits2, atol=5e-2, rtol=5e-2)

        # Step 3: decode @ pos 4
        a0_3 = e0.forward_shard(e0.embed_tokens(next_tok2), session_id="vk1", token_pos=4)
        b0_3, sh0_3, dt0_3 = encode_tensor(a0_3)
        a1_3 = e1.forward_shard(decode_tensor(b0_3, sh0_3, dt0_3), session_id="vk1", token_pos=4)
        b1_3, sh1_3, dt1_3 = encode_tensor(a1_3)
        logits3 = e2.forward_shard(decode_tensor(b1_3, sh1_3, dt1_3), session_id="vk1", token_pos=4)
        assert torch.allclose(logits3, ref_logits3, atol=5e-2, rtol=5e-2)

        # Mixed pipeline: PyTorch CPU first shard -> Vulkan middle/last shards.
        pt0 = ShardEngine(load_model_shard(tmp_path, LayerRange(0, 0), is_first=True, is_last=False, device_pref="cpu"))
        mix_a0 = pt0.forward_shard(pt0.embed_tokens(input_ids), session_id="mix", token_pos=0)
        mix_a1 = e1.forward_shard(mix_a0, session_id="mix", token_pos=0)
        mix_logits = e2.forward_shard(mix_a1, session_id="mix", token_pos=0)
        assert torch.allclose(mix_logits, ref_logits1, atol=5e-2, rtol=5e-2)
    finally:
        e0.close()
        e1.close()
        e2.close()


def test_parse_connect_url_and_peer_spec() -> None:
    assert parse_connect_url("wss://my-pc.ts.net") == ("my-pc.ts.net", 443, "wss")
    assert parse_connect_url("wss://my-pc.ts.net:8443") == ("my-pc.ts.net", 8443, "wss")
    assert parse_connect_url("tcp://100.64.0.5:5000") == ("100.64.0.5", 5000, "tcp")
    assert parse_connect_url("ws://127.0.0.1:5000") == ("127.0.0.1", 5000, "ws")

    p1 = parse_peer_spec("kaggle-1=inbound")
    assert p1 == PeerTarget(name="kaggle-1", mode="inbound")
    p2 = parse_peer_spec("amd-lan=192.168.1.25:5001")
    assert p2 == PeerTarget(name="amd-lan", address="192.168.1.25", port=5001, mode="outbound")


@pytest.mark.skipif(not is_vulkan_available(), reason="Vulkan GPU not available")
def test_cross_backend_hybrid_network_pipeline_vulkan_pytorch_vulkan(tmp_path: Path) -> None:
    """Verify live hybrid 3-node pipeline (Host Vulkan -> Outbound PyTorch TCP -> Dynamic Inbound Vulkan WS)."""
    import threading
    from transformers import AutoTokenizer

    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        bos_token_id=1,
        eos_token_id=2,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    model.save_pretrained(tmp_path, safe_serialization=True)
    # Write a minimal valid fast tokenizer JSON so AutoTokenizer loads locally.
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    vocab = {f"w{i}": i for i in range(128)}
    vocab["<bos>"] = 1
    vocab["<eos>"] = 2
    tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="w0"))
    tok_obj.pre_tokenizer = Whitespace()
    from transformers import PreTrainedTokenizerFast

    fast_tok = PreTrainedTokenizerFast(tokenizer_object=tok_obj, bos_token="<bos>", eos_token="<eos>")
    fast_tok.save_pretrained(tmp_path)

    # Probe an ephemeral port for the outbound LAN peer (simulating PyTorch CUDA/CPU peer)
    # and another port for host inbound WebSocket peer (simulating dynamic WAN/AMD/Kaggle peer).
    lan_listener = listen("127.0.0.1", 0)
    lan_port = lan_listener._sock.getsockname()[1]

    import socket as _sock
    probe_s = _sock.socket(_sock.AF_INET, _sock.SOCK_STREAM)
    probe_s.bind(("127.0.0.1", 0))
    host_port = probe_s.getsockname()[1]
    probe_s.close()

    from src.common.config import PeerConfig
    from src.peer.server import _run_session
    from rich.console import Console

    peer_errors: list[Exception] = []
    stop_evt = threading.Event()

    def run_lan_pytorch_peer() -> None:
        try:
            conn, _ = lan_listener.accept(timeout=10.0)
            pcfg = PeerConfig(
                name="pytorch-lan",
                listen_port=lan_port,
                model=str(tmp_path),
                device="cpu",
                layers=(1, 2),
                auth_token="cross-secret",
            )
            _run_session(pcfg, resolve_device("cpu"), conn, listener=lan_listener, console=Console(quiet=True), external_stop=stop_evt)
        except Exception as exc:
            peer_errors.append(exc)
        finally:
            lan_listener.close()

    def run_dynamic_ws_vulkan_peer() -> None:
        try:
            import time
            from src.common.messages import PROTOCOL_VERSION, register_msg

            # Wait briefly for coordinator inbound listener
            for _ in range(40):
                try:
                    hconn = connect("127.0.0.1", host_port, timeout=5.0, transport="ws")
                    break
                except Exception:
                    time.sleep(0.1)
            else:
                raise RuntimeError("Could not connect WS peer to host")

            hconn.send_message(register_msg("dyn-vulkan", PROTOCOL_VERSION, auth_token="cross-secret"))
            pcfg = PeerConfig(
                name="dyn-vulkan",
                listen_port=0,
                model=str(tmp_path),
                device="vulkan:0",
                layers=(3, 3),
                host_address="127.0.0.1",
                host_port=host_port,
                host_transport="ws",
                auth_token="cross-secret",
            )
            _run_session(pcfg, resolve_device("vulkan:0"), hconn, listener=None, console=Console(quiet=True), external_stop=stop_evt)
        except Exception as exc:
            peer_errors.append(exc)

    t_lan = threading.Thread(target=run_lan_pytorch_peer, daemon=True)
    t_ws = threading.Thread(target=run_dynamic_ws_vulkan_peer, daemon=True)
    t_lan.start()
    t_ws.start()

    from src.common.config import GenerationConfig

    host_cfg = HostConfig(
        model=str(tmp_path),
        listen_port=host_port,
        peers=[PeerTarget(name="pytorch-lan", address="127.0.0.1", port=lan_port, mode="outbound")],
        generation=GenerationConfig(max_tokens=4, temperature=0.0, history_turns=2),
        device="vulkan:0",
        auth_token="cross-secret",
        accept_extra_peers=1,
    )
    coord = Coordinator(host_cfg)
    try:
        coord.startup()
        assert coord.host_range == LayerRange(0, 0)
        assert [p.target.name for p in coord.peers] == ["pytorch-lan", "dyn-vulkan"]
        assert coord.peers[0].layer_range == LayerRange(1, 2)
        assert coord.peers[1].layer_range == LayerRange(3, 3)

        session = ChatSession(coord, host_cfg.generation)
        out1 = "".join(session.generate("w3 w4 w5"))
        assert session.last_stats.steps >= 1
        assert session.last_stats.rx_mode == "TOKEN"
        assert isinstance(out1, str)

        # Second turn verifies KV reset and multi-turn history across Vulkan <-> PyTorch <-> Vulkan.
        out2 = "".join(session.generate("w6 w7"))
        assert session.last_stats.steps >= 1
        assert isinstance(out2, str)
    finally:
        stop_evt.set()
        coord.shutdown()
        t_lan.join(timeout=3.0)
        t_ws.join(timeout=3.0)

    assert not peer_errors, f"Peer errors: {peer_errors}"


@pytest.mark.skipif(not is_vulkan_available(), reason="Vulkan GPU not available")
def test_direct_gguf_file_sharding_on_vulkan(tmp_path: Path) -> None:
    import gguf

    gguf_path = tmp_path / "tiny.gguf"
    toks = ["<unk>", "<s>", "</s>"] + [f"<0x{b:02X}>" for b in range(256)]
    n_embd, n_vocab, n_ff, n_heads, n_layers = 32, len(toks), 64, 4, 2
    rng = np.random.default_rng(7)
    w = gguf.GGUFWriter(str(gguf_path), "llama")
    w.add_name("tiny-direct")
    w.add_context_length(128)
    w.add_embedding_length(n_embd)
    w.add_block_count(n_layers)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(n_heads)
    w.add_head_count_kv(n_heads)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_freq_base(10000.0)
    w.add_tokenizer_model("llama")
    w.add_token_list(toks)
    w.add_token_scores([0.0] * n_vocab)
    w.add_token_types([2, 3, 3] + [6] * 256)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_tensor("token_embd.weight", (rng.standard_normal((n_vocab, n_embd)) * 0.1).astype(np.float16))
    w.add_tensor("output_norm.weight", np.ones((n_embd,), dtype=np.float32))
    w.add_tensor("output.weight", (rng.standard_normal((n_vocab, n_embd)) * 0.1).astype(np.float16))
    for i in range(n_layers):
        w.add_tensor(f"blk.{i}.attn_norm.weight", np.ones((n_embd,), dtype=np.float32))
        w.add_tensor(f"blk.{i}.ffn_norm.weight", np.ones((n_embd,), dtype=np.float32))
        for k in ("attn_q", "attn_k", "attn_v", "attn_output"):
            w.add_tensor(f"blk.{i}.{k}.weight", (rng.standard_normal((n_embd, n_embd)) * 0.08).astype(np.float16))
        w.add_tensor(f"blk.{i}.ffn_gate.weight", (rng.standard_normal((n_ff, n_embd)) * 0.08).astype(np.float16))
        w.add_tensor(f"blk.{i}.ffn_up.weight", (rng.standard_normal((n_ff, n_embd)) * 0.08).astype(np.float16))
        w.add_tensor(f"blk.{i}.ffn_down.weight", (rng.standard_normal((n_embd, n_ff)) * 0.08).astype(np.float16))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    meta = read_model_config(gguf_path)
    assert get_num_layers(meta) == 2
    tok = load_tokenizer(gguf_path)
    encoded = tok.encode("hi", add_special_tokens=False)
    assert isinstance(encoded, list) and len(encoded) > 0
    assert "hi" in tok.decode(encoded)

    e0 = ShardEngine(load_model_shard(gguf_path, LayerRange(0, 0), is_first=True, is_last=False, device_pref="vulkan"))
    e1 = ShardEngine(load_model_shard(gguf_path, LayerRange(1, 1), is_first=False, is_last=True, device_pref="vulkan"))
    try:
        ids = torch.tensor([[1, 4, 8]], dtype=torch.long)
        h0 = e0.forward_shard(e0.embed_tokens(ids), session_id="g1", token_pos=0)
        assert h0.shape == (1, 3, n_embd)
        logits = e1.forward_shard(h0, session_id="g1", token_pos=0)
        assert logits.shape == (1, n_vocab)
    finally:
        e0.close()
        e1.close()


def test_parse_connect_url_and_peer_spec() -> None:
    assert parse_connect_url("wss://my-pc.ts.net") == ("my-pc.ts.net", 443, "wss")
    assert parse_connect_url("wss://my-pc.ts.net:8443") == ("my-pc.ts.net", 8443, "wss")
    assert parse_connect_url("tcp://100.64.0.5:5000") == ("100.64.0.5", 5000, "tcp")
    assert parse_connect_url("ws://127.0.0.1:5000") == ("127.0.0.1", 5000, "ws")

    p1 = parse_peer_spec("kaggle-1=inbound")
    assert p1 == PeerTarget(name="kaggle-1", mode="inbound")
    p2 = parse_peer_spec("amd-lan=192.168.1.25:5001")
    assert p2 == PeerTarget(name="amd-lan", address="192.168.1.25", port=5001, mode="outbound")


@pytest.mark.skipif(not is_vulkan_available(), reason="Vulkan GPU not available")
def test_cross_backend_hybrid_network_pipeline_vulkan_pytorch_vulkan(tmp_path: Path) -> None:
    """Verify live hybrid 3-node pipeline (Host Vulkan -> Outbound PyTorch TCP -> Dynamic Inbound Vulkan WS)."""
    import threading
    from transformers import AutoTokenizer

    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        bos_token_id=1,
        eos_token_id=2,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    model.save_pretrained(tmp_path, safe_serialization=True)
    # Write a minimal valid fast tokenizer JSON so AutoTokenizer loads locally.
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    vocab = {f"w{i}": i for i in range(128)}
    vocab["<bos>"] = 1
    vocab["<eos>"] = 2
    tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="w0"))
    tok_obj.pre_tokenizer = Whitespace()
    from transformers import PreTrainedTokenizerFast

    fast_tok = PreTrainedTokenizerFast(tokenizer_object=tok_obj, bos_token="<bos>", eos_token="<eos>")
    fast_tok.save_pretrained(tmp_path)

    # Probe an ephemeral port for the outbound LAN peer (simulating PyTorch CUDA/CPU peer)
    # and another port for host inbound WebSocket peer (simulating dynamic WAN/AMD/Kaggle peer).
    lan_listener = listen("127.0.0.1", 0)
    lan_port = lan_listener._sock.getsockname()[1]

    import socket as _sock
    probe_s = _sock.socket(_sock.AF_INET, _sock.SOCK_STREAM)
    probe_s.bind(("127.0.0.1", 0))
    host_port = probe_s.getsockname()[1]
    probe_s.close()

    from src.common.config import PeerConfig
    from src.peer.server import _run_session
    from rich.console import Console

    peer_errors: list[Exception] = []
    stop_evt = threading.Event()

    def run_lan_pytorch_peer() -> None:
        try:
            conn, _ = lan_listener.accept(timeout=10.0)
            pcfg = PeerConfig(
                name="pytorch-lan",
                listen_port=lan_port,
                model=str(tmp_path),
                device="cpu",
                layers=(1, 2),
                auth_token="cross-secret",
            )
            _run_session(pcfg, resolve_device("cpu"), conn, listener=lan_listener, console=Console(quiet=True), external_stop=stop_evt)
        except Exception as exc:
            peer_errors.append(exc)
        finally:
            lan_listener.close()

    def run_dynamic_ws_vulkan_peer() -> None:
        try:
            import time
            from src.common.messages import PROTOCOL_VERSION, register_msg

            # Wait briefly for coordinator inbound listener
            for _ in range(40):
                try:
                    hconn = connect("127.0.0.1", host_port, timeout=5.0, transport="ws")
                    break
                except Exception:
                    time.sleep(0.1)
            else:
                raise RuntimeError("Could not connect WS peer to host")

            hconn.send_message(register_msg("dyn-vulkan", PROTOCOL_VERSION, auth_token="cross-secret"))
            pcfg = PeerConfig(
                name="dyn-vulkan",
                listen_port=0,
                model=str(tmp_path),
                device="vulkan:0",
                layers=(3, 3),
                host_address="127.0.0.1",
                host_port=host_port,
                host_transport="ws",
                auth_token="cross-secret",
            )
            _run_session(pcfg, resolve_device("vulkan:0"), hconn, listener=None, console=Console(quiet=True), external_stop=stop_evt)
        except Exception as exc:
            peer_errors.append(exc)

    t_lan = threading.Thread(target=run_lan_pytorch_peer, daemon=True)
    t_ws = threading.Thread(target=run_dynamic_ws_vulkan_peer, daemon=True)
    t_lan.start()
    t_ws.start()

    from src.common.config import GenerationConfig

    host_cfg = HostConfig(
        model=str(tmp_path),
        listen_port=host_port,
        peers=[PeerTarget(name="pytorch-lan", address="127.0.0.1", port=lan_port, mode="outbound")],
        generation=GenerationConfig(max_tokens=4, temperature=0.0, history_turns=2),
        device="vulkan:0",
        auth_token="cross-secret",
        accept_extra_peers=1,
    )
    coord = Coordinator(host_cfg)
    try:
        coord.startup()
        assert coord.host_range == LayerRange(0, 0)
        assert [p.target.name for p in coord.peers] == ["pytorch-lan", "dyn-vulkan"]
        assert coord.peers[0].layer_range == LayerRange(1, 2)
        assert coord.peers[1].layer_range == LayerRange(3, 3)

        session = ChatSession(coord, host_cfg.generation)
        out1 = "".join(session.generate("w3 w4 w5"))
        assert session.last_stats.steps >= 1
        assert session.last_stats.rx_mode == "TOKEN"
        assert isinstance(out1, str)

        # Second turn verifies KV reset and multi-turn history across Vulkan <-> PyTorch <-> Vulkan.
        out2 = "".join(session.generate("w6 w7"))
        assert session.last_stats.steps >= 1
        assert isinstance(out2, str)
    finally:
        stop_evt.set()
        coord.shutdown()
        t_lan.join(timeout=3.0)
        t_ws.join(timeout=3.0)

    assert not peer_errors, f"Peer errors: {peer_errors}"
