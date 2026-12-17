"""Tests for first-run setup wizard environment checks and Tailscale parsing."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from src.gui import setup_wizard
from src.gui.api import DesktopAPI
from src.gui.setup_wizard import (
    _find_system_python,
    _probe_python_cmd,
    check_dependencies_status,
    check_python_status,
    parse_tailscale_status_json,
)


def test_python_and_dependencies_checks_pass_in_venv() -> None:
    py = check_python_status()
    assert py["ok"] is True
    assert py["bundled_version"]

    deps = check_dependencies_status()
    assert deps["ok"] is True
    assert deps["missing"] == []


def test_parse_tailscale_status_json_extracts_dns_and_state() -> None:
    sample = json.dumps(
        {
            "BackendState": "Running",
            "Self": {
                "DNSName": "my-pc.tail1234.ts.net.",
                "TailscaleIPs": ["100.64.0.10", "fd7a::1"],
            },
        }
    )
    parsed = parse_tailscale_status_json(sample)
    assert parsed["logged_in"] is True
    assert parsed["dns_name"] == "my-pc.tail1234.ts.net"
    assert parsed["ip"] == "100.64.0.10"


def test_desktop_api_setup_status_and_complete(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "host.example.yaml").write_text(
        'model: "models/dummy"\nlisten_port: 5000\npeers:\n  - name: "k1"\n    mode: "inbound"\n',
        encoding="utf-8",
    )
    (tmp_path / "config" / "peer.example.yaml").write_text(
        'name: "p1"\nlisten_port: 5001\nmodel: "models/dummy"\n',
        encoding="utf-8",
    )

    api = DesktopAPI()
    st = api.get_setup_status()
    assert st["setup_complete"] is False

    res = api.complete_setup(
        {
            "role": "host",
            "model": "models/Qwen2.5-0.5B-Instruct",
            "auth_token": "tok-xyz",
            "host_address": "my-pc.tail1234.ts.net",
        }
    )
    assert res["ok"] is True
    assert (tmp_path / "config" / ".setup_done").exists()
    assert (tmp_path / "config" / "host.yaml").exists()
    assert (tmp_path / "config" / "peer.yaml").exists()


def test_find_system_python_detects_non_path_313_and_ignores_old_and_stubs(
    tmp_path: Path, monkeypatch
) -> None:
    """Frozen EXE finds Python 3.13 via Registry/standard dirs while rejecting <3.11 and Store stubs."""
    stub_winapps = tmp_path / "Microsoft" / "WindowsApps" / "python.exe"
    stub_winapps.parent.mkdir(parents=True)
    stub_winapps.write_text("", encoding="utf-8")

    old_py = tmp_path / "Python39" / "python.exe"
    old_py.parent.mkdir(parents=True)
    old_py.write_text("", encoding="utf-8")

    py313 = tmp_path / "Programs" / "Python" / "Python313" / "python.exe"
    py313.parent.mkdir(parents=True)
    py313.write_text("", encoding="utf-8")

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(setup_wizard.shutil, "which", lambda name: str(stub_winapps) if name == "python" else None)
    monkeypatch.setattr(setup_wizard, "_windows_registry_pythons", lambda: [str(old_py), str(py313)])
    monkeypatch.setattr(setup_wizard, "_standard_python_candidates", lambda: ([], [str(stub_winapps)]))
    monkeypatch.setattr(setup_wizard, "_windows_py_launcher_cmds", lambda: [])

    def fake_check_output(cmd, **kwargs):
        exe = cmd[0]
        if exe == str(old_py):
            return f"3.9.18|{old_py}\n"
        if exe == str(py313):
            return f"3.13.2|{py313}\n"
        raise OSError("WindowsApps Store alias stub not installed")

    monkeypatch.setattr(setup_wizard.subprocess, "check_output", fake_check_output)

    exe, ver = _find_system_python()
    assert exe == str(py313)
    assert ver == "Python 3.13.2"
    assert _probe_python_cmd([str(old_py)]) is None


def test_find_system_python_allows_working_windowsapps_fallback_when_needed(
    tmp_path: Path, monkeypatch
) -> None:
    """Real Microsoft Store Python 3.13 in WindowsApps works when no standard install exists."""
    store_alias = tmp_path / "WindowsApps" / "python3.13.exe"
    store_alias.parent.mkdir(parents=True)
    store_alias.write_text("", encoding="utf-8")
    real_store_exe = tmp_path / "StorePkg" / "python3.13.exe"

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(setup_wizard.shutil, "which", lambda name: None)
    monkeypatch.setattr(setup_wizard, "_windows_registry_pythons", lambda: [])
    monkeypatch.setattr(setup_wizard, "_standard_python_candidates", lambda: ([], [str(store_alias)]))
    monkeypatch.setattr(setup_wizard, "_windows_py_launcher_cmds", lambda: [])
    monkeypatch.setattr(
        setup_wizard.subprocess,
        "check_output",
        lambda cmd, **kwargs: f"3.13.1|{real_store_exe}\n" if cmd[0] == str(store_alias) else "",
    )

    exe, ver = _find_system_python()
    assert exe == str(real_store_exe)
    assert ver == "Python 3.13.1"
