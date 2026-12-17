"""First-run installation & environment setup wizard backend for Local LLM Runner V2."""

from __future__ import annotations

import glob
import importlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path
from typing import Any, Callable

_MIN_PYTHON = (3, 11)
_PY_PROBE_CODE = (
    "import sys; "
    "print(f'{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}|{sys.executable}')"
)
_PY_LIST_PATH_RE = re.compile(r"([A-Za-z]:\\[^\r\n]+?\.exe)\s*$", re.IGNORECASE)
_URL_RE = re.compile(r"https://[^\s\"'<>]+")
_REQUIRED_PKGS = [
    "torch",
    "transformers",
    "safetensors",
    "typer",
    "yaml",
    "rich",
    "numpy",
    "webview",
    "huggingface_hub",
]


def _find_tailscale_exe() -> str | None:
    found = shutil.which("tailscale")
    if found:
        return found
    if os.name == "nt":
        candidates = [
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Tailscale" / "tailscale.exe",
            Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Tailscale" / "tailscale.exe",
        ]
        for c in candidates:
            if c.exists():
                return str(c)
    return None


def _run_cmd_stream(
    cmd: list[str],
    on_output: Callable[[str], None] | None = None,
    on_url: Callable[[str], None] | None = None,
    timeout: int = 600,
) -> int:
    """Run a command with DEVNULL stdin (safe in console=False EXEs) and stream output."""
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        encoding="utf-8",
        errors="replace",
        creationflags=creationflags,
    )
    assert proc.stdout is not None
    opened_urls: set[str] = set()
    for line in proc.stdout:
        clean = line.rstrip()
        if clean:
            if on_output:
                on_output(clean)
            for match in _URL_RE.findall(clean):
                if ("tailscale.com" in match or "login." in match) and match not in opened_urls:
                    opened_urls.add(match)
                    try:
                        webbrowser.open(match)
                    except Exception:
                        pass
                    if on_url:
                        on_url(match)
    return proc.wait(timeout=timeout)


def _probe_python_cmd(cmd: list[str]) -> tuple[tuple[int, int, int], str] | None:
    """Run a quick probe on `cmd` and return `((maj, min, mic), sys_executable)` if >= 3.11."""
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    env = os.environ.copy()
    env["PYLAUNCHER_ALLOW_INSTALL"] = "0"
    try:
        out = subprocess.check_output(
            [*cmd, "-c", _PY_PROBE_CODE],
            stdin=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
            env=env,
            creationflags=creationflags,
        ).strip()
    except Exception:
        return None

    line = out.splitlines()[-1] if out else ""
    ver_str, sep, resolved = line.partition("|")
    if not sep or not resolved:
        return None
    parts = ver_str.strip().split(".")
    if len(parts) < 2:
        return None
    try:
        version = (int(parts[0]), int(parts[1]), int(parts[2]) if len(parts) > 2 else 0)
    except ValueError:
        return None
    if version[:2] < _MIN_PYTHON:
        return None
    return version, resolved.strip()


def _windows_registry_pythons() -> list[str]:
    """Read PEP-514 Python installations from HKCU/HKLM Windows Registry."""
    if os.name != "nt":
        return []
    try:
        import winreg
    except ImportError:
        return []

    found: list[str] = []
    subkeys = (r"Software\Python", r"Software\WOW6432Node\Python")
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        for root_subkey in subkeys:
            try:
                root_key = winreg.OpenKey(hive, root_subkey)
            except OSError:
                continue
            with root_key:
                vendor_count = winreg.QueryInfoKey(root_key)[0]
                for vi in range(vendor_count):
                    vendor = winreg.EnumKey(root_key, vi)
                    try:
                        vendor_key = winreg.OpenKey(root_key, vendor)
                    except OSError:
                        continue
                    with vendor_key:
                        tag_count = winreg.QueryInfoKey(vendor_key)[0]
                        for ti in range(tag_count):
                            tag = winreg.EnumKey(vendor_key, ti)
                            try:
                                install_key = winreg.OpenKey(vendor_key, f"{tag}\\InstallPath")
                            except OSError:
                                continue
                            with install_key:
                                exe_val = ""
                                for val_name in ("ExecutablePath", ""):
                                    try:
                                        val, _ = winreg.QueryValueEx(install_key, val_name)
                                        if isinstance(val, str) and val.strip():
                                            exe_val = val.strip()
                                            break
                                    except OSError:
                                        continue
                                if exe_val:
                                    p = Path(exe_val)
                                    found.append(str(p if p.suffix.lower() == ".exe" else p / "python.exe"))
    return found


def _windows_py_launcher_cmds() -> list[list[str]]:
    """Discover Python executables and version selectors via Windows `py.exe`."""
    if os.name != "nt":
        return []
    py_exe = shutil.which("py")
    if not py_exe:
        win_py = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "py.exe"
        if win_py.is_file():
            py_exe = str(win_py)
    if not py_exe:
        return []

    cmds: list[list[str]] = []
    creationflags = subprocess.CREATE_NO_WINDOW
    env = os.environ.copy()
    env["PYLAUNCHER_ALLOW_INSTALL"] = "0"
    try:
        out = subprocess.check_output(
            [py_exe, "-0p"],
            stdin=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
            env=env,
            creationflags=creationflags,
        )
        for line in out.splitlines():
            m = _PY_LIST_PATH_RE.search(line)
            if m:
                cmds.append([m.group(1)])
    except Exception:
        pass

    for minor in range(15, 10, -1):
        cmds.append([py_exe, f"-3.{minor}"])
    cmds.append([py_exe, "-3"])
    return cmds


def _standard_python_candidates() -> tuple[list[str], list[str]]:
    """Return `(standard_paths, windows_apps_paths)` outside PATH."""
    direct: list[str] = []
    winapps: list[str] = []
    if os.name == "nt":
        local_app = os.environ.get("LocalAppData", "")
        prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        prog_files_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
        user_prof = os.environ.get("UserProfile", "")
        patterns = [
            f"{local_app}\\Programs\\Python\\Python3*\\python.exe" if local_app else "",
            f"{local_app}\\Python\\pythoncore-*\\python.exe" if local_app else "",
            f"{local_app}\\Python\\bin\\python*.exe" if local_app else "",
            "C:\\Python3*\\python.exe",
            f"{prog_files}\\Python3*\\python.exe",
            f"{prog_files_x86}\\Python3*\\python.exe",
            f"{user_prof}\\miniconda3\\python.exe" if user_prof else "",
            f"{user_prof}\\anaconda3\\python.exe" if user_prof else "",
            f"{user_prof}\\mambaforge\\python.exe" if user_prof else "",
        ]
        for pat in patterns:
            if pat:
                direct.extend(sorted(glob.glob(pat), reverse=True))
        if local_app:
            winapps.extend(sorted(glob.glob(f"{local_app}\\Microsoft\\WindowsApps\\python3.1*.exe"), reverse=True))
            winapps.extend([
                f"{local_app}\\Microsoft\\WindowsApps\\python.exe",
                f"{local_app}\\Microsoft\\WindowsApps\\python3.exe",
            ])
    else:
        for pat in ("/usr/bin/python3*", "/usr/local/bin/python3*", "/opt/homebrew/bin/python3*"):
            direct.extend(sorted(glob.glob(pat), reverse=True))
        pyenv_py = Path.home() / ".pyenv" / "shims" / "python3"
        if pyenv_py.exists():
            direct.append(str(pyenv_py))
    return direct, winapps


def _find_system_python() -> tuple[str, str]:
    """Find the best working Python 3.11+ interpreter across PATH, py launcher, Registry, and standard dirs."""
    path_names = ["python", "python3", *(f"python3.{m}" for m in range(15, 10, -1))]
    direct_candidates: list[str] = []
    winapps_candidates: list[str] = []

    if not getattr(sys, "frozen", False):
        direct_candidates.append(sys.executable)

    for name in path_names:
        found = shutil.which(name)
        if not found:
            continue
        if os.name == "nt" and "windowsapps" in found.lower():
            winapps_candidates.append(found)
        else:
            direct_candidates.append(found)

    direct_candidates.extend(_windows_registry_pythons())
    std_direct, std_winapps = _standard_python_candidates()
    direct_candidates.extend(std_direct)
    winapps_candidates.extend(std_winapps)

    cmds: list[list[str]] = []
    seen_keys: set[tuple[str, ...]] = set()

    def _add_cmd(cmd: list[str]) -> None:
        if len(cmd) == 1 and not os.path.exists(cmd[0]):
            return
        key = tuple(os.path.normcase(p) if i == 0 else p for i, p in enumerate(cmd))
        if key not in seen_keys:
            seen_keys.add(key)
            cmds.append(cmd)

    for exe in direct_candidates:
        _add_cmd([exe])
    for cmd in _windows_py_launcher_cmds():
        _add_cmd(cmd)

    matches: list[tuple[tuple[int, int, int], int, str]] = []
    for cmd in cmds:
        probed = _probe_python_cmd(cmd)
        if probed:
            ver, resolved = probed
            non_winapps = 0 if (os.name == "nt" and "windowsapps" in resolved.lower()) else 1
            matches.append((ver, non_winapps, resolved))

    # Only probe Microsoft Store WindowsApps aliases if no standard Python 3.11+ was found.
    if not matches:
        seen_wa: set[str] = set()
        for exe in winapps_candidates:
            norm = os.path.normcase(exe)
            if norm in seen_wa or not os.path.exists(exe):
                continue
            seen_wa.add(norm)
            probed = _probe_python_cmd([exe])
            if probed:
                ver, resolved = probed
                matches.append((ver, 0, resolved))

    if not matches:
        return "", ""

    matches.sort(key=lambda item: (item[0], item[1]), reverse=True)
    best_ver, _, best_exe = matches[0]
    return best_exe, f"Python {best_ver[0]}.{best_ver[1]}.{best_ver[2]}"


def check_python_status() -> dict[str, Any]:
    """Check Python runtime, frozen EXE bundle status, and local .venv presence."""
    frozen = bool(getattr(sys, "frozen", False))
    venv_python = (
        Path(".venv/Scripts/python.exe") if os.name == "nt" else Path(".venv/bin/python")
    )
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    sys_python, sys_ver_str = _find_system_python()

    return {
        "frozen": frozen,
        "bundled_version": py_ver,
        "system_python": sys_python,
        "system_python_version": sys_ver_str,
        "venv_exists": venv_python.exists(),
        "venv_python": str(venv_python) if venv_python.exists() else "",
        "ok": frozen or bool(sys_python),
    }


def _check_venv_packages(venv_python: Path) -> tuple[bool, list[str]]:
    if not venv_python.exists():
        return False, list(_REQUIRED_PKGS)
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    probe = (
        "import importlib, json; "
        f"pkgs = {_REQUIRED_PKGS!r}; "
        "missing = []; "
        "\nfor p in pkgs:\n"
        "  try:\n    importlib.import_module(p)\n"
        "  except Exception:\n    missing.append(p)\n"
        "print(json.dumps(missing))"
    )
    try:
        out = subprocess.check_output(
            [str(venv_python), "-c", probe],
            stdin=subprocess.DEVNULL,
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=15,
            creationflags=creationflags,
        ).strip()
        missing = json.loads(out)
        return len(missing) == 0, list(missing)
    except Exception:
        return False, list(_REQUIRED_PKGS)


def check_dependencies_status() -> dict[str, Any]:
    """Check runtime packages in current process (and `.venv` if present)."""
    frozen = bool(getattr(sys, "frozen", False))
    missing: list[str] = []
    versions: dict[str, str] = {}

    for pkg in _REQUIRED_PKGS:
        try:
            mod = importlib.import_module(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "ok"))
        except Exception:
            missing.append(pkg)

    venv_python = (
        Path(".venv/Scripts/python.exe") if os.name == "nt" else Path(".venv/bin/python")
    )
    venv_ok, venv_missing = _check_venv_packages(venv_python)

    req_exists = Path("requirements.txt").exists()
    if not req_exists and getattr(sys, "_MEIPASS", None):
        req_exists = (Path(sys._MEIPASS) / "requirements.txt").exists()  # type: ignore[attr-defined]

    return {
        "ok": len(missing) == 0,
        "frozen": frozen,
        "missing": missing,
        "versions": versions,
        "venv_ok": venv_ok,
        "venv_missing": venv_missing,
        "requirements_exists": req_exists,
    }


def parse_tailscale_status_json(raw_json: str) -> dict[str, Any]:
    """Parse `tailscale status --json` output into UI-friendly status fields."""
    data = json.loads(raw_json)
    backend_state = str(data.get("BackendState", "Unknown"))
    self_node = data.get("Self") or {}
    dns_name = str(self_node.get("DNSName", "")).rstrip(".")
    ips = self_node.get("TailscaleIPs") or []
    return {
        "backend_state": backend_state,
        "logged_in": backend_state == "Running",
        "dns_name": dns_name,
        "ip": str(ips[0]) if ips else "",
    }


def check_tailscale_status() -> dict[str, Any]:
    """Inspect Tailscale installation, login state, MagicDNS hostname, and Funnel."""
    exe = _find_tailscale_exe()
    if not exe:
        return {
            "installed": False,
            "logged_in": False,
            "backend_state": "NotInstalled",
            "dns_name": "",
            "ip": "",
            "funnel_active": False,
            "funnel_detail": "",
        }

    info: dict[str, Any] = {
        "installed": True,
        "exe": exe,
        "logged_in": False,
        "backend_state": "Unknown",
        "dns_name": "",
        "ip": "",
        "funnel_active": False,
        "funnel_detail": "",
    }
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0

    try:
        out = subprocess.check_output(
            [exe, "status", "--json"],
            stdin=subprocess.DEVNULL,
            text=True,
            stderr=subprocess.STDOUT,
            timeout=6,
            creationflags=creationflags,
        )
        info.update(parse_tailscale_status_json(out))
    except Exception as exc:
        info["backend_state"] = f"Error: {exc}"

    if info["logged_in"]:
        try:
            fout = subprocess.check_output(
                [exe, "funnel", "status"],
                stdin=subprocess.DEVNULL,
                text=True,
                stderr=subprocess.STDOUT,
                timeout=6,
                creationflags=creationflags,
            ).strip()
            info["funnel_detail"] = fout
            info["funnel_active"] = (
                "Funnel on" in fout
                or "https://" in fout
                or "proxy" in fout.lower()
            )
        except Exception:
            info["funnel_active"] = False

    return info


def list_local_models() -> list[str]:
    """Return paths to downloaded Hugging Face folders and `.gguf` files under `models/`."""
    models_dir = Path("models")
    if not models_dir.exists():
        return []
    found: list[str] = []
    for child in sorted(models_dir.iterdir()):
        if child.is_dir() and (child / "config.json").exists():
            found.append(f"models/{child.name}")
        elif child.is_file() and child.suffix.lower() == ".gguf":
            found.append(f"models/{child.name}")
    return found


def check_gpu_status() -> dict[str, Any]:
    """Inspect local NVIDIA CUDA and AMD/generic Vulkan GPU availability."""
    cuda_devices: list[str] = []
    vulkan_devices: list[dict[str, Any]] = []
    vulkan_installed = False

    try:
        import torch

        if torch.cuda.is_available():
            cuda_devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        pass

    try:
        from src.model.vulkan_backend import list_vulkan_devices

        vulkan_installed = True
        for d in list_vulkan_devices():
            vulkan_devices.append(
                {
                    "selector": f"vulkan:{d.index}",
                    "name": d.description,
                    "discrete": d.is_discrete,
                    "free_mem": f"{d.free_bytes / (1024**3):.2f} GiB",
                }
            )
    except Exception:
        pass

    return {
        "cuda_available": len(cuda_devices) > 0,
        "cuda_devices": cuda_devices,
        "vulkan_installed": vulkan_installed,
        "vulkan_available": len(vulkan_devices) > 0,
        "vulkan_devices": vulkan_devices,
    }


def is_setup_complete() -> bool:
    return Path("config/.setup_done").exists()


def mark_setup_complete() -> None:
    cfg_dir = Path("config")
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / ".setup_done").write_text("completed\n", encoding="utf-8")


def check_environment() -> dict[str, Any]:
    """Collect full first-run setup status across Python, deps, GPUs, Tailscale, and models."""
    return {
        "setup_complete": is_setup_complete(),
        "os": os.name,
        "python": check_python_status(),
        "dependencies": check_dependencies_status(),
        "gpu": check_gpu_status(),
        "tailscale": check_tailscale_status(),
        "models": list_local_models(),
        "suggested_token": secrets.token_urlsafe(12),
    }


def install_python(on_output: Callable[[str], None]) -> None:
    """Install Python 3.12 using winget on Windows."""
    if os.name != "nt":
        raise RuntimeError(
            "On Linux/macOS, install Python 3.11+ via your package manager: "
            "sudo apt install python3 python3-venv python3-pip"
        )
    winget = shutil.which("winget")
    if not winget:
        webbrowser.open("https://www.python.org/downloads/")
        raise RuntimeError("winget not found. Opened python.org download page in your browser.")
    on_output("Installing Python 3.12 via winget...")
    rc = _run_cmd_stream(
        [
            winget,
            "install",
            "--id",
            "Python.Python.3.12",
            "-e",
            "--accept-package-agreements",
            "--accept-source-agreements",
        ],
        on_output=on_output,
    )
    if rc != 0:
        raise RuntimeError(f"winget Python install exited with code {rc}")


def install_requirements(on_output: Callable[[str], None]) -> None:
    """Create `.venv` if needed and install `requirements.txt`."""
    req_file = Path("requirements.txt")
    if not req_file.exists() and getattr(sys, "_MEIPASS", None):
        bundled_req = Path(sys._MEIPASS) / "requirements.txt"  # type: ignore[attr-defined]
        if bundled_req.exists():
            req_file = bundled_req
    if not req_file.exists():
        raise FileNotFoundError("requirements.txt not found in current workspace.")

    py_status = check_python_status()
    py_cmd = py_status["system_python"]
    if not py_cmd:
        if not getattr(sys, "frozen", False):
            py_cmd = sys.executable
        else:
            raise RuntimeError("No system Python 3.11+ found. Install Python in Step 1 first.")

    venv_dir = Path(".venv")
    venv_py = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not venv_py.exists():
        on_output(f"Creating virtual environment (.venv) using {py_cmd}...")
        rc = _run_cmd_stream([py_cmd, "-m", "venv", ".venv"], on_output=on_output)
        if rc != 0:
            raise RuntimeError(f"Failed creating .venv (exit code {rc})")

    on_output("Upgrading pip in .venv...")
    _run_cmd_stream([str(venv_py), "-m", "pip", "install", "--upgrade", "pip"], on_output=on_output)

    on_output(f"Installing packages from {req_file}...")
    rc = _run_cmd_stream(
        [str(venv_py), "-m", "pip", "install", "-r", str(req_file)],
        on_output=on_output,
        timeout=1800,
    )
    if rc != 0:
        raise RuntimeError(f"pip install -r requirements.txt failed (exit code {rc})")

    if Path("pyproject.toml").exists():
        on_output("Registering llmrun & llmrun-gui entry points...")
        _run_cmd_stream([str(venv_py), "-m", "pip", "install", "-e", ".", "--no-deps"], on_output=on_output)


def install_vulkan_support(on_output: Callable[[str], None]) -> None:
    """Install `gguf` and Vulkan-enabled `llama-cpp-python` into `.venv` (for AMD/generic GPUs)."""
    venv_py = Path(".venv") / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    py_exe = str(venv_py) if venv_py.exists() else (check_python_status()["system_python"] or "")
    if not py_exe:
        if not getattr(sys, "frozen", False):
            py_exe = sys.executable
        else:
            raise RuntimeError("No Python/`.venv` found. Complete Step 1 & Step 2 first.")

    on_output("Installing gguf into Python environment...")
    rc_gguf = _run_cmd_stream([py_exe, "-m", "pip", "install", "gguf>=0.14.0"], on_output=on_output)
    if rc_gguf != 0:
        raise RuntimeError(f"Failed installing gguf (exit code {rc_gguf})")

    on_output("Installing Vulkan-enabled llama-cpp-python...")
    rc = _run_cmd_stream(
        [
            py_exe,
            "-m",
            "pip",
            "install",
            "--upgrade",
            "llama-cpp-python",
            "--extra-index-url",
            "https://abetlen.github.io/llama-cpp-python/whl/vulkan",
        ],
        on_output=on_output,
        timeout=1800,
    )
    if rc != 0:
        raise RuntimeError(
            f"Vulkan llama-cpp-python install exited with code {rc}. "
            "On Linux without prebuilt wheel, run: CMAKE_ARGS='-DGGML_VULKAN=on' pip install llama-cpp-python --no-binary llama-cpp-python"
        )


def install_tailscale(on_output: Callable[[str], None]) -> None:
    """Install Tailscale via winget (Windows) or official install script (Linux)."""
    if os.name == "nt":
        winget = shutil.which("winget")
        if not winget:
            webbrowser.open("https://tailscale.com/download/windows")
            raise RuntimeError("winget not found. Opened Tailscale Windows download page.")
        on_output("Installing Tailscale via winget...")
        rc = _run_cmd_stream(
            [
                winget,
                "install",
                "--id",
                "Tailscale.Tailscale",
                "-e",
                "--accept-package-agreements",
                "--accept-source-agreements",
            ],
            on_output=on_output,
        )
        if rc != 0:
            raise RuntimeError(f"winget Tailscale install exited with code {rc}")
        return

    on_output("Installing Tailscale on Linux...")
    rc = _run_cmd_stream(
        ["sh", "-c", "curl -fsSL https://tailscale.com/install.sh | sh"],
        on_output=on_output,
    )
    if rc != 0:
        raise RuntimeError(f"Tailscale install script failed (exit code {rc})")


def tailscale_login(
    on_output: Callable[[str], None],
    on_url: Callable[[str], None] | None = None,
) -> None:
    """Run `tailscale up` (and open Windows Tailscale GUI if needed)."""
    exe = _find_tailscale_exe()
    if not exe:
        raise RuntimeError("Tailscale is not installed yet.")

    if os.name == "nt":
        gui_exe = Path(exe).parent / "tailscale-ipn.exe"
        if gui_exe.exists():
            try:
                subprocess.Popen(
                    [str(gui_exe)],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                pass

    on_output("Running `tailscale up` (if a login link appears, your browser will open)...")
    rc = _run_cmd_stream([exe, "up"], on_output=on_output, on_url=on_url, timeout=180)
    if rc != 0:
        raise RuntimeError(f"`tailscale up` exited with code {rc}")


def tailscale_enable_funnel(
    port: int,
    on_output: Callable[[str], None],
    on_url: Callable[[str], None] | None = None,
) -> None:
    """Expose `localhost:<port>` via `tailscale funnel --bg <port>` on port 443."""
    exe = _find_tailscale_exe()
    if not exe:
        raise RuntimeError("Tailscale is not installed yet.")
    on_output(f"Enabling Tailscale Funnel for http://127.0.0.1:{port} on port 443...")
    rc = _run_cmd_stream(
        [exe, "funnel", "--bg", str(port)],
        on_output=on_output,
        on_url=on_url,
        timeout=300,
    )
    if rc != 0:
        raise RuntimeError(
            f"`tailscale funnel --bg {port}` exited with code {rc}. "
            "Check that MagicDNS & HTTPS are enabled at https://login.tailscale.com/admin/dns"
        )


def tailscale_disable_funnel(on_output: Callable[[str], None]) -> None:
    """Turn off Tailscale Funnel on port 443."""
    exe = _find_tailscale_exe()
    if not exe:
        raise RuntimeError("Tailscale is not installed.")
    on_output("Disabling Tailscale Funnel (--https=443 off)...")
    rc = _run_cmd_stream([exe, "funnel", "--https=443", "off"], on_output=on_output, timeout=30)
    if rc != 0:
        raise RuntimeError(f"`tailscale funnel --https=443 off` exited with code {rc}")
