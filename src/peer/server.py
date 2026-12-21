"""Peer TCP server/client: supports listening on LAN or connecting outbound to a global host."""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
from pathlib import Path
import threading
import time
from typing import Callable

from rich.console import Console

from src.common.config import PeerConfig
from src.common.messages import (
    PROTOCOL_VERSION,
    MessageType,
    error_msg,
    info_msg,
    pong_msg,
    ready_msg,
    register_msg,
    shard_request_msg,
)
from src.common.transport import (
    ConnectionClosedError,
    Listener,
    TCPConnection,
    TransportError,
    TransportTimeoutError,
    connect,
    listen,
)
from src.model.engine import ShardEngine
from src.model.loader import (
    get_device_name,
    get_free_memory_bytes,
    get_num_layers,
    load_model_shard,
    read_model_config,
    resolve_device,
)
from src.model.shard import LayerRange
from src.peer.worker import ShardWorker

logger = logging.getLogger(__name__)


def _connect_with_retry(
    address: str,
    port: int,
    label: str,
    attempts: int = 10,
    delay: float = 0.5,
) -> TCPConnection:
    last_exc: Exception | None = None
    for _ in range(attempts):
        try:
            return connect(address, port, timeout=10.0, label=label)
        except TransportError as exc:
            last_exc = exc
            time.sleep(delay)
    raise TransportError(f"Could not connect to {label}: {last_exc}")


def _verify_auth(expected: str | None, received: str | None) -> bool:
    if expected is None:
        return True
    if received is None:
        return False
    return hmac.compare_digest(expected, str(received))


def _serve_upstream_activations(
    listener: Listener,
    worker: ShardWorker,
    stop_event: threading.Event,
) -> None:
    """Accept connection from previous peer (direct mode) and process ACTIVATE messages."""
    upstream_conn: TCPConnection | None = None
    try:
        while not stop_event.is_set():
            try:
                upstream_conn, addr = listener.accept(timeout=1.0)
                logger.info("Accepted upstream peer connection from %s:%d", addr[0], addr[1])
                break
            except TransportTimeoutError:
                continue

        if upstream_conn is None:
            return

        upstream_conn.settimeout(2.0)
        while not stop_event.is_set():
            try:
                msg = upstream_conn.recv_message()
            except TransportTimeoutError:
                continue
            if msg.msg_type == MessageType.ACTIVATE:
                worker.process_activate(msg)
            elif msg.msg_type == MessageType.STOP:
                break
    except ConnectionClosedError:
        logger.info("Upstream peer closed connection.")
    except Exception:
        if not stop_event.is_set():
            logger.exception("Error in upstream activation listener")
    finally:
        if upstream_conn is not None:
            upstream_conn.close()


def _emit(on_status: Callable[[str, str], None] | None, state: str, detail: str) -> None:
    if on_status is not None:
        on_status(state, detail)


_SHARDS_CACHE_DIR = Path("models/shards")


def _receive_shard_from_host(
    host_conn: TCPConnection,
    config: PeerConfig,
    layer_range: LayerRange,
    is_last: bool,
    on_status: Callable[[str, str], None] | None = None,
) -> Path:
    """Request and receive a pre-sliced `.gguf` shard from a LAN Host."""
    _emit(on_status, "LOADING_SHARD", f"Requesting layers {layer_range} from host...")
    host_conn.settimeout(300.0)
    host_conn.send_message(
        shard_request_msg(
            peer_name=config.name,
            layer_start=layer_range.start,
            layer_end=layer_range.end,
            is_last=is_last,
            preferred_format="gguf",
        )
    )

    meta = host_conn.recv_message()
    if meta.msg_type == MessageType.ERROR:
        raise TransportError(str(meta.header.get("detail", "Host rejected shard request")))
    if meta.msg_type != MessageType.SHARD_META:
        raise TransportError(f"Expected SHARD_META, got {meta.msg_type.value}")

    raw_name = str(meta.header.get("filename") or f"shard-{layer_range.start}-{layer_range.end}.gguf")
    safe_name = Path(raw_name).name
    expected_size = int(meta.header.get("size_bytes") or 0)
    expected_sha = str(meta.header.get("sha256") or "").strip().lower()
    if expected_size <= 0:
        raise TransportError("Host sent invalid shard size.")

    _SHARDS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    final_path = _SHARDS_CACHE_DIR / safe_name
    part_path = final_path.with_suffix(final_path.suffix + ".part")

    # Drain incoming chunks cleanly; verify size and SHA-256 before promoting.
    received = 0
    digest = hashlib.sha256()
    try:
        with part_path.open("wb") as fh:
            while True:
                msg = host_conn.recv_message()
                if msg.msg_type == MessageType.ERROR:
                    raise TransportError(str(msg.header.get("detail", "Host aborted shard transfer")))
                if msg.msg_type != MessageType.SHARD_CHUNK:
                    raise TransportError(f"Expected SHARD_CHUNK, got {msg.msg_type.value}")
                if msg.payload:
                    fh.write(msg.payload)
                    digest.update(msg.payload)
                    received += len(msg.payload)
                pct = min(100, int(received * 100 / expected_size))
                _emit(on_status, "LOADING_SHARD", f"Receiving layers {layer_range} from host... {pct}%")
                if bool(msg.header.get("eof")) or received >= expected_size:
                    break

        if received != expected_size:
            raise TransportError(f"Incomplete shard received: {received} of {expected_size} bytes.")
        actual_sha = digest.hexdigest().lower()
        if expected_sha and actual_sha != expected_sha:
            raise TransportError("Received shard failed SHA-256 verification.")

        os.replace(part_path, final_path)
        return final_path
    except Exception:
        part_path.unlink(missing_ok=True)
        raise


def _auto_download_cloud_model_for_wan(
    model_name: str,
    model_filename: str,
    on_status: Callable[[str, str], None] | None = None,
) -> Path:
    """Auto-download the matching model from the cloud repository for WAN peers."""
    from src.model.cloud_repo import CloudRepositoryManager

    repo = CloudRepositoryManager()
    models = repo.fetch_manifest()
    if not models:
        raise FileNotFoundError(
            "Model not found locally and no cloud models are available for auto-download."
        )

    target_fname = (model_filename or Path(model_name).name).strip().lower()
    target_name = (model_name or "").strip().lower()
    matched = None
    for m in models:
        if target_fname and m.filename.lower() == target_fname:
            matched = m
            break
    if matched is None:
        for m in models:
            if m.name.lower() in target_name or m.id.lower() in target_name:
                matched = m
                break
    if matched is None:
        raise FileNotFoundError(
            f"Host model '{model_filename or model_name}' not found locally or in cloud catalogue."
        )

    def _on_prog(prog: dict) -> None:
        st = prog.get("status")
        if st == "verifying":
            _emit(on_status, "LOADING_SHARD", f"Verifying {matched.name}...")
        elif st == "downloading":
            pct = int(round(float(prog.get("percent") or 0.0)))
            _emit(on_status, "LOADING_SHARD", f"Preparing {matched.name} from cloud... {pct}%")

    return repo.download_model(matched.id, on_progress=_on_prog)


def _load_gguf_shard_path(
    shard_path: Path,
    layer_range: LayerRange,
    is_last: bool,
    device,
    *,
    is_prebuilt_shard: bool,
):
    """Load a `.gguf` model or pre-sliced shard on Vulkan GPU (or CPU via llama.cpp)."""
    from src.model.vulkan_backend import ensure_vulkan_shard_gguf, load_vulkan_shard_file

    use_cpu = device.type != "vulkan"
    if is_prebuilt_shard:
        target = shard_path
    else:
        target = ensure_vulkan_shard_gguf(
            model_dir=shard_path,
            layer_range=layer_range,
            is_first=False,
            is_last=is_last,
        )
    return load_vulkan_shard_file(
        gguf_shard_path=target,
        layer_range=layer_range,
        is_first=False,
        is_last=is_last,
        device=device,
        model_dir=shard_path,
        use_cpu=use_cpu,
    )


def _run_session(
    config: PeerConfig,
    device,
    host_conn: TCPConnection,
    listener: Listener | None,
    console: Console,
    on_status: Callable[[str, str], None] | None = None,
    external_stop: threading.Event | None = None,
) -> None:
    """Run one host session over an established `host_conn`."""
    next_conn: TCPConnection | None = None
    worker: ShardWorker | None = None
    stop_event = threading.Event()
    upstream_thread: threading.Thread | None = None

    try:
        host_conn.settimeout(30.0)
        _emit(on_status, "HANDSHAKE", "Waiting for HELLO from host...")

        # 1. HELLO -> INFO
        hello = host_conn.recv_message()
        if hello.msg_type == MessageType.ERROR:
            raise TransportError(str(hello.header.get("detail", "Rejected by host")))
        if hello.msg_type != MessageType.HELLO:
            raise TransportError(f"Expected HELLO, got {hello.msg_type.value}")

        if not _verify_auth(config.auth_token, hello.header.get("auth_token")):
            host_conn.send_message(error_msg(config.name, "Invalid auth_token"))
            raise TransportError("Host failed auth_token verification.")

        free_mem = get_free_memory_bytes(device)
        device_name = get_device_name(device)
        host_conn.send_message(
            info_msg(
                peer_name=config.name,
                free_memory_bytes=free_mem,
                device_type=device.type,
                device_name=device_name,
                ready=True,
                fixed_layers=config.layers,
            )
        )

        # If this was only `llmrun status`, host closes after INFO.
        try:
            assign = host_conn.recv_message()
        except ConnectionClosedError:
            logger.info("Host disconnected after INFO (status probe).")
            return

        if assign.msg_type != MessageType.ASSIGN:
            raise TransportError(f"Expected ASSIGN, got {assign.msg_type.value}")

        layer_start = int(assign.header["layer_start"])
        layer_end = int(assign.header["layer_end"])
        is_last = bool(assign.header["is_last"])
        relay_via_host = bool(assign.header.get("relay_via_host", False))
        next_address = assign.header.get("next_address")
        next_port = assign.header.get("next_port")
        assigned_model_name = str(assign.header.get("model_name") or "")
        assigned_model_filename = str(assign.header.get("model_filename") or "")
        layer_range = LayerRange(layer_start, layer_end)
        is_wan_peer = bool(config.host_address and config.host_port)

        assign_desc = (
            f"Layers {layer_range} ({'last' if is_last else 'middle'}, "
            f"{'host-relay' if relay_via_host else 'direct'})"
        )
        _emit(on_status, "LOADING_SHARD", f"{assign_desc}. Loading weights...")
        console.print(
            f"Assigned layers [green]{layer_range}[/green] "
            f"({'last' if is_last else 'middle'}, "
            f"{'host-relay' if relay_via_host else 'direct'}). Loading shard..."
        )

        # 2. Hybrid model resolution:
        #    - Use local model/cache if present
        #    - LAN mode: receive ONLY the assigned shard from Host (no download needed!)
        #    - WAN mode: auto-download from cloud repository via Cloudflare Worker
        try:
            configured_model = (config.model or "").strip()
            local_model_path: Path | None = None
            if configured_model and configured_model.lower() != "auto":
                cand = Path(configured_model)
                if cand.exists():
                    local_model_path = cand

            if local_model_path is None and assigned_model_filename:
                cloud_cand = Path("models/cloud") / Path(assigned_model_filename).name
                if cloud_cand.is_file():
                    local_model_path = cloud_cand

            if local_model_path is not None:
                local_total_layers = get_num_layers(read_model_config(local_model_path))
                if layer_end >= local_total_layers:
                    raise ValueError(
                        f"Host assigned layers {layer_range}, but local model '{local_model_path}' "
                        f"only has {local_total_layers} layers (0-{local_total_layers - 1})."
                    )
                if local_model_path.is_file() and local_model_path.suffix.lower() == ".gguf":
                    shard = _load_gguf_shard_path(
                        local_model_path,
                        layer_range,
                        is_last,
                        device,
                        is_prebuilt_shard=False,
                    )
                else:
                    shard = load_model_shard(
                        model_dir=local_model_path,
                        layer_range=layer_range,
                        is_first=False,
                        is_last=is_last,
                        device_pref=config.device,
                    )
            elif not is_wan_peer:
                # LAN / Same Wi-Fi hybrid path: stream only assigned shard from Host.
                shard_file = _receive_shard_from_host(
                    host_conn,
                    config,
                    layer_range,
                    is_last,
                    on_status=on_status,
                )
                shard = _load_gguf_shard_path(
                    shard_file,
                    layer_range,
                    is_last,
                    device,
                    is_prebuilt_shard=True,
                )
            else:
                # Internet / WAN hybrid path: auto-download from cloud repository CDN.
                downloaded_gguf = _auto_download_cloud_model_for_wan(
                    assigned_model_name,
                    assigned_model_filename,
                    on_status=on_status,
                )
                shard = _load_gguf_shard_path(
                    downloaded_gguf,
                    layer_range,
                    is_last,
                    device,
                    is_prebuilt_shard=False,
                )
        except Exception as exc:
            host_conn.send_message(error_msg(config.name, str(exc)))
            raise

        if not is_last and not relay_via_host and next_address and next_port:
            next_conn = _connect_with_retry(
                str(next_address),
                int(next_port),
                label=f"{next_address}:{next_port}",
            )

        engine = ShardEngine(shard)
        worker = ShardWorker(
            peer_name=config.name,
            engine=engine,
            is_last=is_last,
            host_conn=host_conn,
            next_conn=next_conn,
            relay_via_host=relay_via_host,
        )

        # Start upstream listener thread only in direct mode when listening.
        if listener is not None and not relay_via_host:
            upstream_thread = threading.Thread(
                target=_serve_upstream_activations,
                args=(listener, worker, stop_event),
                daemon=True,
            )
            upstream_thread.start()

        host_conn.send_message(ready_msg(config.name, layer_start, layer_end))
        _emit(on_status, "READY", f"Serving layers {layer_range} on {device_name}")
        console.print(f"[bold green]READY[/bold green] (layers {layer_range}).")

        # 3. Serve control messages (PING/STOP) and ACTIVATE.
        host_conn.settimeout(1.0)
        while external_stop is None or not external_stop.is_set():
            try:
                msg = host_conn.recv_message()
            except TransportTimeoutError:
                continue

            if msg.msg_type == MessageType.ACTIVATE:
                worker.process_activate(msg)
            elif msg.msg_type == MessageType.PING:
                host_conn.send_message(
                    pong_msg(config.name, float(msg.header.get("ts", 0.0)))
                )
            elif msg.msg_type == MessageType.STOP:
                _emit(on_status, "STOPPED", "Received STOP from host. Clearing KV caches.")
                console.print("[dim]Received STOP. Clearing caches...[/dim]")
                break
            else:
                logger.warning("Ignoring unexpected message: %s", msg.msg_type.value)
    finally:
        stop_event.set()
        if upstream_thread is not None:
            upstream_thread.join(timeout=2.0)
        if worker is not None:
            worker.close()
        if next_conn is not None:
            next_conn.close()
        host_conn.close()


def run_peer_server(
    config: PeerConfig,
    on_status: Callable[[str, str], None] | None = None,
    external_stop: threading.Event | None = None,
) -> None:
    """Run peer in either outbound-to-host mode (for NAT/Kaggle/WAN) or LAN listen mode."""
    console = Console()
    device = resolve_device(config.device)
    dev_name = get_device_name(device)
    free_gib = get_free_memory_bytes(device) / (1024**3)
    dev_summary = f"{device} · {dev_name} ({free_gib:.2f} GiB free)"
    shown_tls_hint = False

    def stopped() -> bool:
        return external_stop is not None and external_stop.is_set()

    if config.host_address and config.host_port:
        _emit(
            on_status,
            "CONNECTING",
            f"Connecting to {config.host_address}:{config.host_port} ({config.host_transport})",
        )
        console.print(
            f"[bold cyan]Peer '{config.name}'[/bold cyan] connecting to host "
            f"[green]{config.host_address}:{config.host_port}[/green] "
            f"via [bold]{config.host_transport}[/bold] ([cyan]{dev_summary}[/cyan])"
        )
        try:
            while not stopped():
                try:
                    host_conn = connect(
                        config.host_address,
                        config.host_port,
                        timeout=15.0,
                        label=f"host({config.host_address}:{config.host_port})",
                        transport=config.host_transport,
                        socks5_proxy=config.socks5_proxy,
                    )
                    shown_tls_hint = False
                    host_conn.send_message(
                        register_msg(
                            peer_name=config.name,
                            protocol_version=PROTOCOL_VERSION,
                            auth_token=config.auth_token,
                        )
                    )
                    _run_session(
                        config,
                        device,
                        host_conn,
                        listener=None,
                        console=console,
                        on_status=on_status,
                        external_stop=external_stop,
                    )
                except ConnectionClosedError:
                    if not stopped():
                        _emit(on_status, "RECONNECTING", "Host disconnected. Retrying in 3s...")
                        console.print("[yellow]Host disconnected. Reconnecting in 3s...[/yellow]")
                except Exception as exc:
                    if not stopped():
                        _emit(on_status, "WAITING", f"Waiting for host ({exc}). Retrying in 3s...")
                        console.print(f"[yellow]Waiting for host ({exc}). Retrying in 3s...[/yellow]")
                        if not shown_tls_hint and "TLS handshake failed" in str(exc):
                            shown_tls_hint = True
                            console.print(
                                "[dim]Hint: Ensure the host started `llmrun host` AND enabled "
                                "`tailscale funnel <listen_port>` (for wss:443), or connect directly "
                                "via Tailscale TCP with `--transport tcp --port 5000`.[/dim]"
                            )
                if external_stop is not None:
                    if external_stop.wait(3.0):
                        break
                else:
                    time.sleep(3.0)
        except KeyboardInterrupt:
            console.print("\n[yellow]Peer stopped by user.[/yellow]")
        _emit(on_status, "STOPPED", "Peer stopped.")
        return

    # Classic LAN listen mode.
    listener = listen("0.0.0.0", config.listen_port)
    _emit(on_status, "LISTENING", f"Listening on 0.0.0.0:{config.listen_port} ({dev_summary})")
    console.print(
        f"[bold cyan]Peer '{config.name}'[/bold cyan] listening on port "
        f"[green]{config.listen_port}[/green] ([cyan]{dev_summary}[/cyan])"
    )

    try:
        while not stopped():
            try:
                host_conn = None
                while not stopped():
                    try:
                        host_conn, addr = listener.accept(timeout=1.0)
                        break
                    except TransportTimeoutError:
                        continue
                if host_conn is None:
                    break

                logger.info("Host connected from %s:%d", addr[0], addr[1])
                _run_session(
                    config,
                    device,
                    host_conn,
                    listener=listener,
                    console=console,
                    on_status=on_status,
                    external_stop=external_stop,
                )
            except ConnectionClosedError:
                if not stopped():
                    _emit(on_status, "LISTENING", "Host disconnected. Listening again...")
                    console.print("[yellow]Host disconnected. Returning to listening state...[/yellow]")
            except Exception as exc:
                if not stopped():
                    _emit(on_status, "ERROR", str(exc))
                    console.print(f"[red]Session error: {exc}[/red]")
                    logger.exception("Peer session error")
    except KeyboardInterrupt:
        console.print("\n[yellow]Peer stopped by user.[/yellow]")
    finally:
        listener.close()
        _emit(on_status, "STOPPED", "Peer stopped.")
