"""Tests for Option B hybrid model distribution (LAN shard streaming + WAN cloud auto-fetch)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import patch

import pytest

from src.common.config import GenerationConfig, HostConfig, PeerConfig, PeerTarget
from src.common.messages import (
    Message,
    MessageType,
    assign_msg,
    shard_chunk_msg,
    shard_meta_msg,
    shard_request_msg,
)
from src.common.transport import TransportError
from src.gui.api import build_peer_config_from_dict
from src.host.coordinator import ConnectedPeer, Coordinator
from src.model.cloud_repo import ManifestModel
from src.model.shard import LayerRange
from src.peer.server import _auto_download_cloud_model_for_wan, _receive_shard_from_host


class _FakeConn:
    def __init__(self, incoming: list[Message] | None = None) -> None:
        self.sent: list[Message] = []
        self._incoming = list(incoming or [])

    def settimeout(self, timeout: float) -> None:
        return None

    def send_message(self, msg: Message) -> None:
        self.sent.append(msg)

    def recv_message(self) -> Message:
        if not self._incoming:
            raise AssertionError("No more incoming messages queued.")
        return self._incoming.pop(0)


def test_shard_transfer_messages_round_trip() -> None:
    req = Message.decode(shard_request_msg("lan-peer", 8, 23, True).encode())
    assert req.msg_type == MessageType.SHARD_REQUEST
    assert req.header["layer_start"] == 8
    assert req.header["layer_end"] == 23
    assert req.header["is_last"] is True

    meta = Message.decode(
        shard_meta_msg("m-8-23.gguf", "gguf", 1024, "ab" * 32, 8, 23, True, 24).encode()
    )
    assert meta.msg_type == MessageType.SHARD_META
    assert meta.header["size_bytes"] == 1024
    assert meta.header["sha256"] == "ab" * 32

    chunk = Message.decode(shard_chunk_msg(0, 0, b"weights!", eof=True).encode())
    assert chunk.msg_type == MessageType.SHARD_CHUNK
    assert chunk.header["eof"] is True
    assert bytes(chunk.payload) == b"weights!"

    assign = Message.decode(
        assign_msg("models/qwen.gguf", 8, 23, True, model_filename="qwen.gguf").encode()
    )
    assert assign.header["model_filename"] == "qwen.gguf"


def test_host_streams_shard_to_lan_outbound_and_rejects_wan_inbound(tmp_path: Path) -> None:
    shard_file = tmp_path / "qwen-layers-8-23.gguf"
    shard_bytes = b"GGUF-SHARD-CONTENT-" * 200
    shard_file.write_bytes(shard_bytes)
    expected_sha = hashlib.sha256(shard_bytes).hexdigest()

    host_cfg = HostConfig(
        model=str(tmp_path / "full.gguf"),
        listen_port=5000,
        peers=[PeerTarget(name="lan-1", mode="outbound", address="192.168.1.50", port=5001)],
        generation=GenerationConfig(),
    )
    coord = Coordinator(host_cfg)
    coord.total_layers = 24

    # 1) LAN outbound peer receives SHARD_META + SHARD_CHUNK frames.
    lan_conn = _FakeConn()
    lan_peer = ConnectedPeer(
        target=PeerTarget(name="lan-1", mode="outbound", address="192.168.1.50", port=5001),
        conn=lan_conn,  # type: ignore[arg-type]
        device_type="cpu",
        free_memory_bytes=4 * 1024**3,
        fixed_layers=None,
        layer_range=LayerRange(8, 23),
        is_last=True,
    )
    with patch("src.model.vulkan_backend.ensure_vulkan_shard_gguf", return_value=shard_file):
        coord._handle_shard_request(lan_peer)

    assert lan_conn.sent[0].msg_type == MessageType.SHARD_META
    assert lan_conn.sent[0].header["size_bytes"] == len(shard_bytes)
    assert lan_conn.sent[0].header["sha256"] == expected_sha
    reassembled = b"".join(bytes(m.payload) for m in lan_conn.sent[1:])
    assert reassembled == shard_bytes
    assert lan_conn.sent[-1].header["eof"] is True

    # 2) WAN inbound peer is rejected and told to use the cloud repository.
    wan_conn = _FakeConn()
    wan_peer = ConnectedPeer(
        target=PeerTarget(name="wan-1", mode="inbound"),
        conn=wan_conn,  # type: ignore[arg-type]
        device_type="cuda",
        free_memory_bytes=8 * 1024**3,
        fixed_layers=None,
        layer_range=LayerRange(8, 23),
        is_last=True,
    )
    coord._handle_shard_request(wan_peer)
    assert len(wan_conn.sent) == 1
    assert wan_conn.sent[0].msg_type == MessageType.ERROR
    assert "cloud" in wan_conn.sent[0].header["detail"].lower()


def test_peer_receives_and_verifies_lan_shard(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("src.peer.server._SHARDS_CACHE_DIR", tmp_path / "shards")
    data = b"ABCDEFGH" * 100
    sha = hashlib.sha256(data).hexdigest()

    peer_cfg = PeerConfig(name="lan-1", listen_port=5001, model="auto")
    conn = _FakeConn(
        incoming=[
            shard_meta_msg("qwen-8-23.gguf", "gguf", len(data), sha, 8, 23, True, 24),
            shard_chunk_msg(0, 0, data[:400], eof=False),
            shard_chunk_msg(1, 400, data[400:], eof=True),
        ]
    )
    saved = _receive_shard_from_host(conn, peer_cfg, LayerRange(8, 23), True)  # type: ignore[arg-type]
    assert conn.sent[0].msg_type == MessageType.SHARD_REQUEST
    assert saved.is_file()
    assert saved.read_bytes() == data

    # SHA-256 mismatch cleans up .part file cleanly.
    bad_conn = _FakeConn(
        incoming=[
            shard_meta_msg("bad.gguf", "gguf", len(data), "0" * 64, 8, 23, True, 24),
            shard_chunk_msg(0, 0, data, eof=True),
        ]
    )
    with pytest.raises(TransportError, match="SHA-256"):
        _receive_shard_from_host(bad_conn, peer_cfg, LayerRange(8, 23), True)  # type: ignore[arg-type]
    assert not (tmp_path / "shards" / "bad.gguf").exists()
    assert not (tmp_path / "shards" / "bad.gguf.part").exists()


def test_wan_peer_auto_downloads_matching_cloud_model(tmp_path: Path) -> None:
    fake_model = ManifestModel(
        id="qwen3-0.6b",
        name="Qwen3 0.6B",
        parameters="0.6B",
        quantization="Q4_K_M",
        category="Lightweight",
        filename="qwen2.5-0.5b-instruct-q4_k_m.gguf",
        download_url="https://example.workers.dev/lightweight/qwen2.5-0.5b-instruct-q4_k_m.gguf",
        size_bytes=1234,
        sha256="aa" * 32,
    )
    target_path = tmp_path / fake_model.filename
    target_path.write_bytes(b"ok")

    with patch("src.model.cloud_repo.CloudRepositoryManager") as mock_cls:
        inst = mock_cls.return_value
        inst.fetch_manifest.return_value = [fake_model]
        inst.download_model.return_value = target_path
        got = _auto_download_cloud_model_for_wan("models/cloud/qwen2.5-0.5b-instruct-q4_k_m.gguf", fake_model.filename)
        assert got == target_path
        inst.download_model.assert_called_once()


def test_lan_peer_config_allows_empty_model() -> None:
    cfg = build_peer_config_from_dict(
        {"name": "lan-laptop", "model": "", "conn_mode": "lan", "listen_port": 5001}
    )
    assert cfg.model == "auto"
