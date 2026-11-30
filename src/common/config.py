"""Load and validate YAML configuration (`host.yaml` and `peer.yaml`).

Config is read once at startup by this module and passed around as an
immutable-style dataclass object; no other module reads YAML directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PeerTarget:
    """A peer entry in the host's configuration.

    `mode="outbound"` (default): host connects to `address:port` (LAN or tunneled peer).
    `mode="inbound"`: peer connects outbound to the host's `listen_port` (for NAT/Kaggle/WAN peers).
    """

    name: str
    address: str | None = None
    port: int | None = None
    mode: str = "outbound"


DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, direct, and realistic AI assistant. "
    "Answer accurately and match the length of your reply to the question: "
    "for simple or factual questions, answer in 1-2 clear sentences without filler; "
    "only write longer explanations when the user asks for detail."
)


@dataclass(frozen=True)
class GenerationConfig:
    """Universal sampling, system prompt, and conversation limits for the host."""

    max_tokens: int = 512
    temperature: float = 0.5
    top_p: float = 0.9
    top_k: int = 40
    repetition_penalty: float = 1.1
    history_turns: int = 6
    system_prompt: str = DEFAULT_SYSTEM_PROMPT


@dataclass(frozen=True)
class HostConfig:
    """Validated configuration for the host machine."""

    model: str
    listen_port: int
    peers: list[PeerTarget]
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    device: str = "auto"  # "auto", "cpu", "cuda[:idx]", or "vulkan[:idx]"
    auth_token: str | None = None
    routing: str = "auto"  # "auto", "direct", or "host_relay"
    peer_wait_timeout: float = 300.0
    accept_extra_peers: int = 0  # Optional count of dynamic authenticated inbound peers


@dataclass(frozen=True)
class PeerConfig:
    """Validated configuration for a peer machine."""

    name: str
    listen_port: int
    model: str
    device: str = "auto"
    layers: tuple[int, int] | None = None
    host_address: str | None = None
    host_port: int | None = None
    host_transport: str = "tcp"  # "tcp", "ws", or "wss" (for port 443 / Cloudflare Tunnel)
    auth_token: str | None = None
    socks5_proxy: str | None = None  # Optional "host:port", e.g. "127.0.0.1:1055" for Tailscale userspace


def _validate_device_preference(raw: Any) -> str:
    device = str(raw or "auto").strip()
    if device in ("auto", "cpu", "cuda", "vulkan", "llama-cpu", "hybrid", "phone"):
        return device
    if device.startswith(("cuda:", "vulkan:", "hybrid:")):
        _, idx_str = device.split(":", 1)
        if idx_str.isdigit():
            return device
    raise ValueError(
        f"Unsupported device '{device}'. Use 'auto', 'cpu', 'cuda[:idx]', "
        "'vulkan[:idx]', 'llama-cpu', 'hybrid', or 'phone'."
    )


def parse_connect_url(url: str) -> tuple[str, int, str]:
    """Parse `wss://host[:port]`, `ws://host[:port]`, or `tcp://host[:port]` into `(host, port, transport)`."""
    text = url.strip()
    if "://" in text:
        scheme, rest = text.split("://", 1)
        transport = scheme.lower()
        if transport not in ("tcp", "ws", "wss"):
            raise ValueError(f"Unsupported scheme '{scheme}'. Use 'wss://', 'ws://', or 'tcp://'.")
    else:
        transport = "tcp"
        rest = text

    rest = rest.split("/", 1)[0]
    default_port = 443 if transport == "wss" else 5000
    if rest.startswith("["):
        end = rest.find("]")
        if end == -1:
            raise ValueError(f"Invalid IPv6 endpoint '{url}'.")
        host = rest[1:end]
        tail = rest[end + 1 :]
        if tail.startswith(":"):
            port = int(tail[1:])
        elif not tail:
            port = default_port
        else:
            raise ValueError(f"Invalid endpoint '{url}'.")
    elif ":" in rest:
        host, port_s = rest.rsplit(":", 1)
        port = int(port_s)
    else:
        host = rest
        port = default_port

    if not host.strip():
        raise ValueError(f"Missing host in connection string '{url}'.")
    return host.strip(), port, transport


def parse_peer_spec(spec: str, fallback_index: int = 1) -> PeerTarget:
    """Parse CLI `--peer` spec: `'name=inbound'`, `'name=host:port'`, `'inbound'`, or `'host:port'`."""
    raw = spec.strip()
    if "=" in raw:
        name, target_str = raw.split("=", 1)
        name = name.strip()
        target_str = target_str.strip()
    else:
        target_str = raw
        name = f"peer-{fallback_index}"

    if not name:
        raise ValueError(f"Empty peer name in '{spec}'.")
    if target_str.lower() == "inbound":
        return PeerTarget(name=name, mode="inbound")

    if ":" not in target_str:
        raise ValueError(
            f"Invalid peer target '{spec}'. Use 'name=inbound' or 'name=host:port'."
        )
    host, port_s = target_str.rsplit(":", 1)
    if not host.strip() or not port_s.strip().isdigit():
        raise ValueError(
            f"Invalid peer address '{spec}'. Use 'name=host:port' (e.g. 'amd-lan=192.168.1.21:5001')."
        )
    return PeerTarget(name=name, address=host.strip(), port=int(port_s), mode="outbound")


def _read_yaml(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration file must contain a YAML mapping: {config_path}")
    return data


def load_host_config(path: str | Path) -> HostConfig:
    """Load and validate a host YAML configuration file."""
    data = _read_yaml(path)

    model = data.get("model")
    if not model or not isinstance(model, str):
        raise ValueError("Host config must specify a non-empty 'model' path.")

    listen_port = int(data.get("listen_port", 5000))
    auth_token = data.get("auth_token")
    if auth_token is not None:
        auth_token = str(auth_token)

    device = _validate_device_preference(data.get("device", "auto"))

    routing = str(data.get("routing", "auto"))
    if routing not in ("auto", "direct", "host_relay"):
        raise ValueError(f"Invalid routing '{routing}'. Use 'auto', 'direct', or 'host_relay'.")

    peer_wait_timeout = float(data.get("peer_wait_timeout", 300.0))
    accept_extra_peers = max(0, int(data.get("accept_extra_peers", 0)))

    raw_peers = data.get("peers")
    if raw_peers is None:
        raw_peers = []
    if not isinstance(raw_peers, list) or (len(raw_peers) == 0 and accept_extra_peers == 0):
        raise ValueError("Host config must specify at least one peer under 'peers'.")

    peers: list[PeerTarget] = []
    seen_names: set[str] = set()
    for idx, entry in enumerate(raw_peers):
        if not isinstance(entry, dict):
            raise ValueError(f"Peer entry #{idx + 1} must be a mapping.")
        name = entry.get("name")
        if not name or not isinstance(name, str):
            raise ValueError(f"Peer entry #{idx + 1} is missing a valid 'name'.")
        if name in seen_names:
            raise ValueError(f"Duplicate peer name in host config: '{name}'.")
        seen_names.add(name)

        mode = str(entry.get("mode", "outbound"))
        if mode not in ("outbound", "inbound"):
            raise ValueError(f"Peer '{name}' has invalid mode '{mode}'. Use 'outbound' or 'inbound'.")

        address = entry.get("address")
        port = entry.get("port")
        if mode == "outbound":
            if not address or not isinstance(address, str):
                raise ValueError(f"Outbound peer '{name}' is missing a valid 'address'.")
            if port is None:
                raise ValueError(f"Outbound peer '{name}' is missing 'port'.")
            peers.append(PeerTarget(name=name.strip(), address=address.strip(), port=int(port), mode=mode))
        else:
            peers.append(
                PeerTarget(
                    name=name.strip(),
                    address=str(address).strip() if address else None,
                    port=int(port) if port is not None else None,
                    mode=mode,
                )
            )

    raw_gen = data.get("generation") or {}
    if not isinstance(raw_gen, dict):
        raise ValueError("'generation' in host config must be a mapping.")
    generation = GenerationConfig(
        max_tokens=int(raw_gen.get("max_tokens", 512)),
        temperature=float(raw_gen.get("temperature", 0.5)),
        top_p=float(raw_gen.get("top_p", 0.9)),
        top_k=int(raw_gen.get("top_k", 40)),
        repetition_penalty=float(raw_gen.get("repetition_penalty", 1.1)),
        history_turns=int(raw_gen.get("history_turns", 6)),
        system_prompt=str(raw_gen.get("system_prompt", DEFAULT_SYSTEM_PROMPT)),
    )
    if generation.max_tokens <= 0:
        raise ValueError("generation.max_tokens must be positive.")
    if generation.temperature < 0:
        raise ValueError("generation.temperature must be >= 0.")
    if not (0.0 < generation.top_p <= 1.0):
        raise ValueError("generation.top_p must be in (0, 1].")
    if generation.top_k < 0:
        raise ValueError("generation.top_k must be >= 0.")
    if generation.repetition_penalty < 1.0:
        raise ValueError("generation.repetition_penalty must be >= 1.0.")
    if generation.history_turns < 0:
        raise ValueError("generation.history_turns must be >= 0.")

    return HostConfig(
        model=model,
        listen_port=listen_port,
        peers=peers,
        generation=generation,
        device=device,
        auth_token=auth_token,
        routing=routing,
        peer_wait_timeout=peer_wait_timeout,
        accept_extra_peers=accept_extra_peers,
    )


def load_peer_config(path: str | Path) -> PeerConfig:
    """Load and validate a peer YAML configuration file."""
    data = _read_yaml(path)

    name = data.get("name")
    if not name or not isinstance(name, str):
        raise ValueError("Peer config must specify a non-empty 'name'.")

    listen_port = int(data.get("listen_port", 5001))
    model = data.get("model")
    if not model or not isinstance(model, str):
        raise ValueError("Peer config must specify a non-empty 'model' path.")

    device = _validate_device_preference(data.get("device", "auto"))

    raw_layers = data.get("layers")
    layers: tuple[int, int] | None = None
    if raw_layers is not None:
        if (
            not isinstance(raw_layers, (list, tuple))
            or len(raw_layers) != 2
            or not all(isinstance(x, int) for x in raw_layers)
        ):
            raise ValueError("Peer config 'layers' must be a two-integer range [start, end].")
        start, end = raw_layers[0], raw_layers[1]
        if start < 0 or end < start:
            raise ValueError(f"Invalid layer range [{start}, {end}].")
        layers = (start, end)

    host_address = data.get("host_address")
    host_port = data.get("host_port")
    if (host_address is None) != (host_port is None):
        raise ValueError("Specify both 'host_address' and 'host_port' for outbound peer mode.")

    host_transport = str(data.get("host_transport", "tcp"))
    if host_transport not in ("tcp", "ws", "wss"):
        raise ValueError(
            f"Unsupported host_transport '{host_transport}'. Use 'tcp', 'ws', or 'wss'."
        )

    auth_token = data.get("auth_token")
    if auth_token is not None:
        auth_token = str(auth_token)

    socks5_proxy = data.get("socks5_proxy")
    if socks5_proxy is not None:
        socks5_proxy = str(socks5_proxy).strip() or None
        if socks5_proxy is not None and ":" not in socks5_proxy:
            raise ValueError("socks5_proxy must be in 'host:port' format (e.g. '127.0.0.1:1055').")

    return PeerConfig(
        name=name,
        listen_port=listen_port,
        model=model,
        device=device,
        layers=layers,
        host_address=str(host_address).strip() if host_address else None,
        host_port=int(host_port) if host_port is not None else None,
        host_transport=host_transport,
        auth_token=auth_token,
        socks5_proxy=socks5_proxy,
    )
