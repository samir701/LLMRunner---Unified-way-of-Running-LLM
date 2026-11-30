"""CLI entry point for Local LLM Runner (`host`, `peer`, `status`, `devices`, `doctor`)."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from typing import Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.common.config import (
    HostConfig,
    PeerConfig,
    _validate_device_preference,
    load_host_config,
    load_peer_config,
    parse_connect_url,
    parse_peer_spec,
)
from src.common.logging_setup import setup_logging

app = typer.Typer(
    name="llmrun",
    help="Local LLM Runner V2 - split an LLM across AMD Vulkan, NVIDIA CUDA, and CPU machines (LAN, WAN, Kaggle).",
    no_args_is_help=True,
)


def _parse_layers_opt(raw: str | None) -> tuple[int, int] | None:
    if raw is None:
        return None
    cleaned = raw.strip().replace(":", "-").replace(",", "-")
    parts = [p.strip() for p in cleaned.split("-") if p.strip()]
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        raise typer.BadParameter("Use 'START-END' for --layers (e.g. '12-23').")
    start, end = int(parts[0]), int(parts[1])
    if start < 0 or end < start:
        raise typer.BadParameter(f"Invalid layer range [{start}, {end}].")
    return (start, end)


def _get_lan_ips() -> list[str]:
    ips: list[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            primary = s.getsockname()[0]
            if primary and not primary.startswith("127."):
                ips.append(primary)
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, family=socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith(("127.", "169.254.", "100.")) and ip not in ips:
                ips.append(ip)
    except OSError:
        pass
    return ips


def _probe_tailscale() -> dict[str, Any]:
    ts_bin = shutil.which("tailscale")
    if not ts_bin:
        return {"installed": False, "running": False, "ips": [], "dns": "", "funnel": ""}
    info: dict[str, Any] = {"installed": True, "running": False, "ips": [], "dns": "", "funnel": ""}
    try:
        proc = subprocess.run([ts_bin, "status", "--json"], capture_output=True, text=True, timeout=3)
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout)
            info["running"] = data.get("BackendState") == "Running"
            self_node = data.get("Self") or {}
            info["ips"] = [str(ip) for ip in (self_node.get("TailscaleIPs") or []) if "." in str(ip)]
            info["dns"] = str(self_node.get("DNSName") or "").rstrip(".")
    except Exception:
        pass
    try:
        fproc = subprocess.run([ts_bin, "funnel", "status"], capture_output=True, text=True, timeout=3)
        if fproc.returncode == 0:
            info["funnel"] = fproc.stdout.strip()
    except Exception:
        pass
    return info


def _print_host_connect_guide(console: Console, cfg: HostConfig) -> None:
    inbound_names = [p.name for p in cfg.peers if p.mode == "inbound"]
    if not inbound_names and cfg.accept_extra_peers == 0:
        return

    lan_ips = _get_lan_ips()
    ts = _probe_tailscale()
    sample_name = inbound_names[0] if inbound_names else "peer-1"
    token_flag = f" --token {cfg.auth_token}" if cfg.auth_token else ""
    lines: list[str] = []

    if lan_ips:
        lines.append(
            f"[bold]Local LAN peer:[/bold]  llmrun peer -n {sample_name} -m {cfg.model} "
            f"--connect tcp://{lan_ips[0]}:{cfg.listen_port}{token_flag} -d auto"
        )
        lines.append(
            f"[bold]Android Termux:[/bold]  python -m src.cli peer -n phone-1 -m {cfg.model} "
            f"--connect tcp://{lan_ips[0]}:{cfg.listen_port}{token_flag} -d phone"
        )
    if ts.get("ips"):
        lines.append(
            f"[bold]Tailscale TCP:[/bold]   llmrun peer -n {sample_name} -m {cfg.model} "
            f"--connect tcp://{ts['ips'][0]}:{cfg.listen_port}{token_flag} -d auto"
        )
        lines.append(
            f"[bold]Kaggle SOCKS5:[/bold]   llmrun peer -n {sample_name} -m {cfg.model} "
            f"--connect tcp://{ts['ips'][0]}:{cfg.listen_port} --socks5 127.0.0.1:1055{token_flag}"
        )
    if ts.get("dns"):
        lines.append(
            f"[bold]Funnel WSS:[/bold]      llmrun peer -n {sample_name} -m {cfg.model} "
            f"--connect wss://{ts['dns']}:443{token_flag}"
        )
    if not lines:
        lines.append(
            f"[bold]Peer command:[/bold]    llmrun peer -n {sample_name} -m {cfg.model} "
            f"--connect tcp://<HOST_IP>:{cfg.listen_port}{token_flag} -d auto"
        )

    console.print(Panel("\n".join(lines), title="Peer Quick-Connect Commands", border_style="cyan"))


@app.command()
def ui() -> None:
    """Launch the V2 Desktop Application (Host + Peer in one window)."""
    from src.gui.app import main as launch_gui

    launch_gui()


@app.command()
def peer(
    config: Path | None = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to peer YAML config file (optional if --model and endpoint flags are given).",
    ),
    name: str | None = typer.Option(None, "--name", "-n", help="Peer name override (defaults to hostname)."),
    model: str | None = typer.Option(None, "--model", "-m", help="Local model directory or .gguf path."),
    device: str | None = typer.Option(
        None,
        "--device",
        "-d",
        help="Device override ('auto', 'cuda[:idx]', 'vulkan[:idx]' for AMD GPUs, or 'cpu').",
    ),
    connect_url: str | None = typer.Option(
        None,
        "--connect",
        "-u",
        help="Outbound host URL shorthand ('wss://host:443', 'ws://host:port', or 'tcp://host:port').",
    ),
    host_address: str | None = typer.Option(None, "--host", help="Host IP or hostname for outbound mode."),
    host_port: int | None = typer.Option(None, "--port", help="Host port for outbound mode."),
    host_transport: str | None = typer.Option(None, "--transport", help="Outbound transport: tcp, ws, or wss."),
    socks5: str | None = typer.Option(None, "--socks5", help="SOCKS5 proxy 'host:port' (e.g. 127.0.0.1:1055)."),
    listen_port: int | None = typer.Option(None, "--listen", "-l", help="Local TCP port for LAN listen mode."),
    token: str | None = typer.Option(None, "--token", "-t", help="Shared auth_token matching host."),
    layers: str | None = typer.Option(None, "--layers", help="Optional fixed layer range 'START-END'."),
) -> None:
    """Start this machine as a peer worker (AMD Vulkan, NVIDIA CUDA, or CPU)."""
    setup_logging("peer")

    default_cfg_path = Path("config/peer.yaml")
    if config is not None:
        base_cfg = load_peer_config(config)
    elif default_cfg_path.exists() and not any(
        x is not None for x in (connect_url, host_address, listen_port, model)
    ):
        base_cfg = load_peer_config(default_cfg_path)
    elif default_cfg_path.exists() and model is None:
        base_cfg = load_peer_config(default_cfg_path)
    else:
        if not model:
            raise typer.BadParameter(
                "Provide --model <path> (and --connect / --host / --listen) or --config config/peer.yaml."
            )
        base_cfg = PeerConfig(
            name=name or socket.gethostname(),
            listen_port=listen_port or 5001,
            model=model,
        )

    addr = host_address if host_address is not None else base_cfg.host_address
    port = host_port if host_port is not None else base_cfg.host_port
    transport = host_transport if host_transport is not None else base_cfg.host_transport
    if connect_url is not None:
        u_host, u_port, u_transport = parse_connect_url(connect_url)
        addr = host_address or u_host
        port = host_port or u_port
        transport = host_transport or u_transport

    if listen_port is not None and connect_url is None and host_address is None:
        # Explicitly requesting LAN listen mode overrides YAML outbound target.
        addr = None
        port = None

    if transport not in ("tcp", "ws", "wss"):
        raise typer.BadParameter(f"Unsupported transport '{transport}'. Use 'tcp', 'ws', or 'wss'.")

    dev_pref = _validate_device_preference(device) if device is not None else base_cfg.device
    parsed_layers = _parse_layers_opt(layers) if layers is not None else base_cfg.layers

    peer_cfg = replace(
        base_cfg,
        name=(name.strip() if name else base_cfg.name),
        listen_port=listen_port if listen_port is not None else base_cfg.listen_port,
        model=model if model is not None else base_cfg.model,
        device=dev_pref,
        layers=parsed_layers,
        host_address=addr.strip() if addr else None,
        host_port=port,
        host_transport=transport,
        auth_token=token if token is not None else base_cfg.auth_token,
        socks5_proxy=socks5.strip() if socks5 is not None else base_cfg.socks5_proxy,
    )

    from src.peer.server import run_peer_server

    run_peer_server(peer_cfg)


@app.command()
def host(
    config: Path | None = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to host YAML config file (optional if --model and --peer/--wait-peers are passed).",
    ),
    model: str | None = typer.Option(None, "--model", "-m", help="Local model directory or .gguf path."),
    device: str | None = typer.Option(
        None,
        "--device",
        "-d",
        help="Host device override ('auto', 'cuda[:idx]', 'vulkan[:idx]' for AMD GPUs, or 'cpu').",
    ),
    listen_port: int | None = typer.Option(None, "--listen-port", "-p", help="Inbound peer listen port."),
    token: str | None = typer.Option(None, "--token", "-t", help="Shared auth_token required from peers."),
    routing: str | None = typer.Option(None, "--routing", help="Pipeline routing: auto, direct, or host_relay."),
    wait_timeout: float | None = typer.Option(None, "--wait-timeout", help="Seconds to wait for inbound peers."),
    peer_specs: list[str] = typer.Option(
        [],
        "--peer",
        "-P",
        help="Repeatable peer target: 'name=inbound' or 'name=ip:port' (replaces YAML peers when set).",
    ),
    wait_peers: int | None = typer.Option(
        None,
        "--wait-peers",
        "-w",
        help="Accept N dynamic authenticated inbound peers (zero YAML peer list needed).",
    ),
) -> None:
    """Start host coordinator (AMD Vulkan, NVIDIA CUDA, or CPU), connect peers, and open chat."""
    setup_logging("host")
    console = Console()

    default_cfg_path = Path("config/host.yaml")
    if config is not None:
        base_cfg = load_host_config(config)
    elif default_cfg_path.exists() and not (model and (peer_specs or wait_peers)):
        base_cfg = load_host_config(default_cfg_path)
    else:
        if not model or (not peer_specs and not wait_peers):
            raise typer.BadParameter(
                "Provide --config config/host.yaml OR (--model <path> with --peer / --wait-peers)."
            )
        base_cfg = HostConfig(
            model=model,
            listen_port=listen_port or 5000,
            peers=[],
        )

    parsed_peers = base_cfg.peers
    if peer_specs:
        parsed_peers = [parse_peer_spec(spec, fallback_index=i + 1) for i, spec in enumerate(peer_specs)]

    extra_peers = wait_peers if wait_peers is not None else base_cfg.accept_extra_peers
    if not parsed_peers and extra_peers <= 0:
        raise typer.BadParameter("At least one peer (--peer or --wait-peers) is required.")

    chosen_routing = routing if routing is not None else base_cfg.routing
    if chosen_routing not in ("auto", "direct", "host_relay"):
        raise typer.BadParameter(f"Invalid routing '{chosen_routing}'. Use 'auto', 'direct', or 'host_relay'.")

    host_cfg = replace(
        base_cfg,
        model=model if model is not None else base_cfg.model,
        listen_port=listen_port if listen_port is not None else base_cfg.listen_port,
        peers=parsed_peers,
        device=_validate_device_preference(device) if device is not None else base_cfg.device,
        auth_token=token if token is not None else base_cfg.auth_token,
        routing=chosen_routing,
        peer_wait_timeout=wait_timeout if wait_timeout is not None else base_cfg.peer_wait_timeout,
        accept_extra_peers=extra_peers,
    )

    from src.host.coordinator import Coordinator
    from src.host.repl import run_repl

    _print_host_connect_guide(console, host_cfg)

    coordinator = Coordinator(host_cfg)
    try:
        console.print("[bold]Connecting to peers and loading shards...[/bold]")
        coordinator.startup(on_status=lambda msg: console.print(f"[dim]• {msg}[/dim]"))
    except Exception as exc:
        console.print(f"[bold red]Startup failed:[/bold red] {exc}")
        coordinator.shutdown(reason="startup_failed")
        raise typer.Exit(code=1)

    run_repl(coordinator)


@app.command()
def status(
    config: Path = typer.Option(
        Path("config/host.yaml"),
        "--config",
        "-c",
        help="Path to host YAML config file.",
    ),
) -> None:
    """Check which configured peers are reachable and report their GPU/RAM."""
    setup_logging("status")
    console = Console()
    host_cfg = load_host_config(config)

    from src.host.coordinator import Coordinator

    coordinator = Coordinator(host_cfg)
    statuses = coordinator.probe_status()

    table = Table(title="Peer Status")
    table.add_column("Peer", style="bold cyan")
    table.add_column("Address")
    table.add_column("Reachable")
    table.add_column("Device")
    table.add_column("Free Memory")
    table.add_column("Detail")

    all_ok = True
    for s in statuses:
        if s.reachable:
            mem_gib = f"{s.free_memory_bytes / (1024**3):.2f} GiB" if s.free_memory_bytes else "-"
            dev_label = f"{s.device_type} ({s.device_name})" if s.device_name else s.device_type
            addr_label = s.address if s.address.startswith("inbound") else f"{s.address}:{s.port}"
            table.add_row(
                s.name,
                addr_label,
                "[green]YES[/green]",
                dev_label,
                mem_gib,
                s.error or "-",
            )
        else:
            all_ok = False
            table.add_row(
                s.name,
                f"{s.address}:{s.port}",
                "[red]NO[/red]",
                "-",
                "-",
                s.error,
            )

    console.print(table)
    if not all_ok:
        raise typer.Exit(code=1)


@app.command()
def devices() -> None:
    """List local compute devices (CUDA, AMD/Android Vulkan, Hybrid Phone GPU+CPU+RAM, CPU)."""
    try:
        import torch
    except ImportError:
        torch = None  # type: ignore[assignment]

    from src.model.loader import ComputeDevice, resolve_device
    from src.model.vulkan_backend import (
        get_system_ram_bytes,
        is_android_environment,
        is_llama_cpp_available,
        is_mobile_gpu_name,
        list_vulkan_devices,
        safe_mobile_memory_budget,
    )

    console = Console()
    table = Table(title="Local Compute Devices")
    table.add_column("Selector", style="bold cyan")
    table.add_column("Backend")
    table.add_column("Device Name")
    table.add_column("Free / Total")

    if torch is not None and torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            free_b, total_b = torch.cuda.mem_get_info(i)
            table.add_row(
                f"cuda:{i}",
                "CUDA",
                torch.cuda.get_device_name(i),
                f"{free_b / (1024**3):.2f} / {total_b / (1024**3):.2f} GiB",
            )

    vk_devs = []
    try:
        vk_devs = list_vulkan_devices()
        for vk in vk_devs:
            if is_mobile_gpu_name(vk.description) or is_android_environment():
                kind = "Vulkan (Phone GPU)"
            elif vk.is_discrete:
                kind = "Vulkan (Discrete)"
            else:
                kind = "Vulkan (iGPU)"
            table.add_row(
                f"vulkan:{vk.index}",
                kind,
                vk.description,
                f"{vk.free_bytes / (1024**3):.2f} / {vk.total_bytes / (1024**3):.2f} GiB",
            )
    except Exception:
        pass

    avail_ram, total_ram = get_system_ram_bytes()
    safe_ram = safe_mobile_memory_budget(avail_ram)
    ram_str = f"{safe_ram / (1024**3):.2f} / {total_ram / (1024**3):.2f} GiB"

    if vk_devs:
        table.add_row(
            "hybrid / phone",
            "GPU + CPU + RAM",
            f"{vk_devs[0].description} + CPU",
            ram_str,
        )

    if is_llama_cpp_available():
        table.add_row(
            "llama-cpu",
            "CPU + RAM (GGUF)",
            "Android/System CPU (llama.cpp)" if is_android_environment() else "CPU (llama.cpp)",
            ram_str,
        )

    if torch is not None:
        table.add_row("cpu", "PyTorch CPU RAM", "cpu", f"{safe_ram / (1024**3):.2f} GiB free")

    console.print(table)
    auto_dev = resolve_device("auto")
    env_tag = " [Android/Termux]" if is_android_environment() else ""
    console.print(f"[bold]Default (`auto`{env_tag}):[/bold] {auto_dev}")


@app.command()
def doctor(
    config: Path | None = typer.Option(
        None,
        "--config",
        "-c",
        help="Optional host.yaml to also probe configured outbound peers.",
    ),
) -> None:
    """Inspect local GPUs (CUDA + Vulkan + Mobile/Hybrid CPU), Tailscale/Funnel, LAN IPs, and peers."""
    try:
        import torch
    except ImportError:
        torch = None  # type: ignore[assignment]

    from src.model.loader import resolve_device
    from src.model.vulkan_backend import is_android_environment, is_llama_cpp_available, list_vulkan_devices

    console = Console()
    table = Table(title="Local LLM Runner Environment & Network Check")
    table.add_column("Check", style="bold cyan")
    table.add_column("Status")
    table.add_column("Details")

    plat_note = " | Android/Termux" if is_android_environment() else ""
    table.add_row("Python", "[green]OK[/green]", f"{sys.version.split()[0]} ({sys.executable}){plat_note}")

    cuda_ok = torch is not None and torch.cuda.is_available()
    cuda_desc = (
        ", ".join(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count()))
        if cuda_ok
        else ("PyTorch not installed (mobile mode)" if torch is None else "Not available")
    )
    table.add_row("NVIDIA CUDA", "[green]YES[/green]" if cuda_ok else "[dim]NO[/dim]", cuda_desc)

    try:
        vk_devs = list_vulkan_devices()
        if vk_devs:
            vk_desc = ", ".join(f"vulkan:{d.index} {d.description}" for d in vk_devs)
            table.add_row("Vulkan GPU", "[green]YES[/green]", vk_desc)
        else:
            table.add_row("Vulkan GPU", "[yellow]NONE[/yellow]", "llama_cpp loaded, 0 Vulkan devices")
    except Exception:
        hint = (
            "Termux: ./scripts/setup_android_termux.sh"
            if is_android_environment()
            else "Optional: pip install llama-cpp-python gguf --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/vulkan"
        )
        table.add_row("Vulkan GPU", "[dim]NOT INSTALLED[/dim]", hint)

    table.add_row(
        "CPU GGUF Engine",
        "[green]YES[/green]" if is_llama_cpp_available() else "[dim]NO[/dim]",
        "Multi-core CPU + RAM ready (zero PyTorch required)" if is_llama_cpp_available() else "Install llama-cpp-python",
    )

    table.add_row("Default (`auto`)", "[cyan]AUTO[/cyan]", str(resolve_device("auto")))

    lan_ips = _get_lan_ips()
    table.add_row("LAN IPv4", "[green]OK[/green]" if lan_ips else "[yellow]NONE[/yellow]", ", ".join(lan_ips) or "-")

    ts = _probe_tailscale()
    if not ts["installed"]:
        table.add_row("Tailscale", "[dim]NOT INSTALLED[/dim]", "Only needed for WAN/Kaggle peers")
    elif not ts["running"]:
        table.add_row("Tailscale", "[yellow]STOPPED[/yellow]", "Run `tailscale up` for WAN/Kaggle")
    else:
        ts_detail = f"IP: {', '.join(ts['ips']) or '-'} | DNS: {ts['dns'] or '-'}"
        if ts["funnel"]:
            ts_detail += f" | Funnel: {ts['funnel'].splitlines()[0]}"
        table.add_row("Tailscale", "[green]RUNNING[/green]", ts_detail)

    console.print(table)

    cfg_path = config or (Path("config/host.yaml") if Path("config/host.yaml").exists() else None)
    if cfg_path is not None and cfg_path.exists():
        console.print()
        status(config=cfg_path)


if __name__ == "__main__":
    app()
