// Frontend controller for Local LLM Runner V2 Desktop App (pywebview bridge)

const DEFAULT_SYSTEM_PROMPT =
  "You are a helpful, direct, and realistic AI assistant. " +
  "Answer accurately and match the length of your reply to the question: " +
  "for simple or factual questions, answer in 1-2 clear sentences without filler; " +
  "only write longer explanations when the user asks for detail.";

let state = {
  mode: "host",
  hostPeers: [],
  hostRunning: false,
  peerRunning: false,
  generating: false,
  downloadTarget: "host",
  activeAssistantBubble: null,
  activeAssistantRaw: "",
  network: {},
  devices: [],
};

const $ = (id) => document.getElementById(id);

function showToast(message, kind = "info") {
  const container = $("toastContainer");
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = message;
  container.appendChild(el);
  setTimeout(() => el.remove(), 3800);
}

function escapeHtml(str) {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function renderMarkdownSimple(text) {
  const parts = text.split(/```([\s\S]*?)```/g);
  return parts
    .map((part, idx) => {
      if (idx % 2 === 1) {
        const lines = part.replace(/^\w*\n/, "");
        return `<pre><code>${escapeHtml(lines)}</code></pre>`;
      }
      return escapeHtml(part)
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\n/g, "<br>");
    })
    .join("");
}

function syncGlobalPill() {
  const pill = $("globalStatusPill");
  const text = $("globalStatusText");
  if (state.mode === "host") {
    pill.dataset.state = $("hostStatePill").dataset.state;
    text.textContent = `HOST: ${$("hostStateBadge").textContent}`;
  } else {
    pill.dataset.state = $("peerStatePill").dataset.state;
    text.textContent = `PEER: ${$("peerStateBadge").textContent}`;
  }
}

// Mode switching (Host <-> Peer)
document.querySelectorAll(".mode-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const mode = btn.dataset.mode;
    state.mode = mode;
    document.querySelectorAll(".mode-btn").forEach((b) => b.classList.toggle("active", b === btn));
    $("hostSection").classList.toggle("active", mode === "host");
    $("peerSection").classList.toggle("active", mode === "peer");
    syncGlobalPill();
  });
});

// Host Subtabs
document.querySelectorAll(".subtab").forEach((tab) => {
  tab.addEventListener("click", () => {
    const target = tab.dataset.subtab;
    document.querySelectorAll(".subtab").forEach((t) => t.classList.toggle("active", t === tab));
    document.querySelectorAll(".subview").forEach((v) => v.classList.toggle("active", v.id === `subview-${target}`));
  });
});

// ------------------------------------------------------------------
// Host Config & Peers
// ------------------------------------------------------------------

function populateDeviceSelect(selectId, devices, selectedValue) {
  const sel = $(selectId);
  if (!sel || !Array.isArray(devices) || devices.length === 0) return;
  const current = selectedValue || sel.value || "auto";
  sel.innerHTML = "";
  const seen = new Set();
  devices.forEach((d) => {
    const opt = document.createElement("option");
    opt.value = d.value;
    opt.textContent = d.label;
    sel.appendChild(opt);
    seen.add(d.value);
  });
  [
    ["vulkan", "vulkan (AMD/GPU — Discrete Preferred)"],
    ["cuda", "cuda (NVIDIA GPU)"],
  ].forEach(([val, lbl]) => {
    if (!seen.has(val)) {
      const opt = document.createElement("option");
      opt.value = val;
      opt.textContent = lbl;
      sel.appendChild(opt);
      seen.add(val);
    }
  });
  if (!seen.has(current)) {
    const opt = document.createElement("option");
    opt.value = current;
    opt.textContent = current;
    sel.appendChild(opt);
  }
  sel.value = current;
}

function updateHostQuickConnect() {
  const box = $("hostQuickConnectBox");
  if (!box) return;
  const net = state.network || {};
  const port = Number($("hostListenPort").value || 5000);
  const model = ($("hostModel").value || "models/Qwen2.5-0.5B-Instruct").trim();
  const tok = ($("hostAuthToken").value || "").trim();
  const tokFlag = tok ? ` --token ${tok}` : "";
  const inbound = (state.hostPeers || []).find((p) => p.mode === "inbound");
  const sampleName = inbound ? inbound.name : "peer-1";
  const lines = [];
  if ((net.lan_ips || []).length > 0) {
    lines.push(`# Local LAN Peer (AMD Vulkan / NVIDIA CUDA / CPU):\npython -m src.cli peer -n ${sampleName} -m ${model} --connect tcp://${net.lan_ips[0]}:${port}${tokFlag} -d auto`);
  }
  if (net.tailscale_ip) {
    lines.push(`# Global WAN Peer (Tailscale TCP):\npython -m src.cli peer -n ${sampleName} -m ${model} --connect tcp://${net.tailscale_ip}:${port}${tokFlag} -d auto`);
    lines.push(`# Kaggle Notebook (Tailscale SOCKS5 TCP):\npython -m src.cli peer -n kaggle-1 -m ${model} --connect tcp://${net.tailscale_ip}:${port} --socks5 127.0.0.1:1055${tokFlag} -d cuda`);
  }
  if (net.tailscale_dns) {
    lines.push(`# Kaggle / NAT Peer (Tailscale Funnel WSS port 443):\npython -m src.cli peer -n kaggle-1 -m ${model} --connect wss://${net.tailscale_dns}:443${tokFlag} -d cuda`);
  }
  if (lines.length === 0) {
    lines.push(`python -m src.cli peer -n ${sampleName} -m ${model} --connect tcp://<HOST_IP>:${port}${tokFlag} -d auto`);
  }
  box.textContent = lines.join("\n\n");
}

function applyHostConfig(cfg) {
  $("hostModel").value = cfg.model || "";
  if ($("hostDevice")) populateDeviceSelect("hostDevice", state.devices, cfg.device || "auto");
  $("hostListenPort").value = cfg.listen_port ?? 5000;
  $("hostAuthToken").value = cfg.auth_token || "";
  $("hostRouting").value = cfg.routing || "auto";
  $("hostWaitTimeout").value = cfg.peer_wait_timeout ?? 300;
  if ($("hostExtraPeers")) $("hostExtraPeers").value = cfg.accept_extra_peers ?? 0;
  state.hostPeers = (cfg.peers || []).map((p) => ({ ...p }));
  renderPeersList();
  updateHostQuickConnect();

  const g = cfg.generation || {};
  $("genMaxTokens").value = g.max_tokens ?? 512;
  $("genTemp").value = g.temperature ?? 0.5;
  $("genTopP").value = g.top_p ?? 0.9;
  $("genTopK").value = g.top_k ?? 40;
  $("genRepPen").value = g.repetition_penalty ?? 1.1;
  $("genHistory").value = g.history_turns ?? 6;
  $("genSystemPrompt").value = (g.system_prompt || "").trim() || DEFAULT_SYSTEM_PROMPT;
}

function collectHostConfig() {
  return {
    model: $("hostModel").value.trim(),
    device: $("hostDevice") ? $("hostDevice").value : "auto",
    listen_port: Number($("hostListenPort").value || 5000),
    auth_token: $("hostAuthToken").value.trim(),
    routing: $("hostRouting").value,
    peer_wait_timeout: Number($("hostWaitTimeout").value || 300),
    accept_extra_peers: Number($("hostExtraPeers") ? $("hostExtraPeers").value || 0 : 0),
    peers: state.hostPeers,
    generation: {
      max_tokens: Number($("genMaxTokens").value || 512),
      temperature: Number($("genTemp").value || 0.5),
      top_p: Number($("genTopP").value || 0.9),
      top_k: Number($("genTopK").value || 40),
      repetition_penalty: Number($("genRepPen").value || 1.1),
      history_turns: Number($("genHistory").value || 6),
      system_prompt: $("genSystemPrompt").value,
    },
  };
}

function renderPeersList() {
  const container = $("hostPeersList");
  container.innerHTML = "";
  if (state.hostPeers.length === 0) {
    container.innerHTML = `<div class="muted" style="font-size:12px;">No peers added yet.</div>`;
    return;
  }
  state.hostPeers.forEach((p, idx) => {
    const item = document.createElement("div");
    item.className = "peer-item";
    const sub = p.mode === "outbound" ? `${p.address}:${p.port}` : "connects inbound to host";
    item.innerHTML = `
      <div>
        <div class="peer-item-title">${escapeHtml(p.name)} <span class="peer-tag">${p.mode}</span></div>
        <div class="peer-item-sub">${escapeHtml(sub)}</div>
      </div>
      <button class="btn-xs btn-danger" data-idx="${idx}">Remove</button>
    `;
    item.querySelector("button").addEventListener("click", () => {
      state.hostPeers.splice(idx, 1);
      renderPeersList();
    });
    container.appendChild(item);
  });
}

// ------------------------------------------------------------------
// Peer Config
// ------------------------------------------------------------------

function setPeerConnMode(mode) {
  $("peerConnWanBtn").classList.toggle("active", mode === "wan");
  $("peerConnLanBtn").classList.toggle("active", mode === "lan");
  $("peerWanFields").classList.toggle("hidden", mode !== "wan");
  $("peerLanFields").classList.toggle("hidden", mode === "wan");
  if ($("peerHybridHint")) {
    $("peerHybridHint").textContent = mode === "lan"
      ? "LAN mode: No download needed — Host sends your layers automatically."
      : "WAN mode: Auto-downloads from cloud if not cached yet.";
  }
  if ($("peerModelCardTitle")) {
    $("peerModelCardTitle").textContent = mode === "lan"
      ? "Choose Model (Optional)"
      : "Choose Model";
  }
}

$("peerConnWanBtn").addEventListener("click", () => setPeerConnMode("wan"));
$("peerConnLanBtn").addEventListener("click", () => setPeerConnMode("lan"));

function applyPeerConfig(cfg) {
  $("peerName").value = cfg.name || "peer-1";
  $("peerModel").value = cfg.model || "";
  populateDeviceSelect("peerDevice", state.devices, cfg.device || "auto");
  $("peerLayerStart").value = cfg.layer_start ?? "";
  $("peerLayerEnd").value = cfg.layer_end ?? "";
  $("peerListenPort").value = cfg.listen_port ?? 5001;
  $("peerHostAddr").value = cfg.host_address || "";
  $("peerHostPort").value = cfg.host_port ?? 443;
  $("peerTransport").value = cfg.host_transport || "wss";
  $("peerSocks5").value = cfg.socks5_proxy || "";
  $("peerAuthToken").value = cfg.auth_token || "";
  setPeerConnMode(cfg.conn_mode === "lan" ? "lan" : "wan");
}

function collectPeerConfig() {
  const isWan = $("peerConnWanBtn").classList.contains("active");
  return {
    name: $("peerName").value.trim(),
    model: $("peerModel").value.trim(),
    device: $("peerDevice").value,
    layer_start: $("peerLayerStart").value.trim(),
    layer_end: $("peerLayerEnd").value.trim(),
    listen_port: Number($("peerListenPort").value || 5001),
    conn_mode: isWan ? "wan" : "lan",
    host_address: $("peerHostAddr").value.trim(),
    host_port: Number($("peerHostPort").value || 443),
    host_transport: $("peerTransport").value,
    socks5_proxy: $("peerSocks5").value.trim(),
    auth_token: $("peerAuthToken").value.trim(),
  };
}

// ------------------------------------------------------------------
// Backend Event Handler
// ------------------------------------------------------------------

window.__onBackendEvent = function ({ event, data }) {
  if (event === "host_status") {
    $("hostStatePill").dataset.state = data.state;
    $("hostStateBadge").textContent = data.state;
    $("hostStateDetail").textContent = data.detail || "";
    const running = data.state === "STARTING" || data.state === "READY";
    state.hostRunning = running;
    $("startHostBtn").classList.toggle("hidden", running);
    $("stopHostBtn").classList.toggle("hidden", !running);
    $("sendPromptBtn").disabled = data.state !== "READY";
    if (data.state === "ERROR") showToast(data.detail, "error");
    syncGlobalPill();
  } else if (event === "pipeline_update") {
    renderPipelineTopology(data);
  } else if (event === "probe_results") {
    renderProbeResults(data.rows || []);
    document.querySelector('.subtab[data-subtab="pipeline"]').click();
  } else if (event === "chat_chunk") {
    if (state.activeAssistantBubble) {
      state.activeAssistantRaw += data.text;
      state.activeAssistantBubble.innerHTML = renderMarkdownSimple(state.activeAssistantRaw);
      const scroller = $("chatMessages");
      scroller.scrollTop = scroller.scrollHeight;
    }
  } else if (event === "chat_done") {
    if (state.activeAssistantBubble) {
      state.activeAssistantBubble.classList.remove("streaming-cursor");
      const meta = document.createElement("div");
      meta.className = "msg-meta";
      const peerStr = data.peer_ms !== null ? ` • peer ${data.peer_ms}ms` : "";
      meta.textContent = `${data.steps} steps in ${data.elapsed_s}s • ${data.tok_s} tok/s • TTFT ${data.ttft_s}s • host ${data.host_ms}ms${peerStr} • tunnel ${data.tunnel_ms}ms • ${data.rx_mode} ${data.rx_bytes}B`;
      state.activeAssistantBubble.parentElement.appendChild(meta);
    }
    finishGenerationUI();
  } else if (event === "chat_error") {
    if (state.activeAssistantBubble) {
      state.activeAssistantBubble.classList.remove("streaming-cursor");
      state.activeAssistantBubble.innerHTML += `<br><span style="color:#dc2626">[Error: ${escapeHtml(data.error)}]</span>`;
    }
    showToast(data.error, "error");
    finishGenerationUI();
  } else if (event === "peer_status") {
    $("peerStatePill").dataset.state = data.state;
    $("peerStateBadge").textContent = data.state;
    $("peerStateDetail").textContent = data.detail || "";
    const active = !["IDLE", "STOPPED", "ERROR"].includes(data.state);
    state.peerRunning = active;
    $("startPeerBtn").classList.toggle("hidden", active);
    $("stopPeerBtn").classList.toggle("hidden", !active);
    if (["LOADING_SHARD", "READY", "STOPPED"].includes(data.state)) {
      $("peerShardRange").textContent = data.state === "STOPPED" ? "Waiting" : data.detail;
      $("peerShardSub").textContent = data.state;
    }
    appendLog($("peerLogConsole"), `[${data.state}] ${data.detail}`);
    syncGlobalPill();
  } else if (event === "log_line") {
    appendLog($("hostLogConsole"), data.line);
  } else if (event === "setup_log") {
    appendLog($("wizConsole"), data.line);
  } else if (event === "setup_url") {
    state.lastTsUrl = data.url;
    $("wizTsUrlRow").classList.remove("hidden");
    $("wizTsUrlText").textContent = `Approval required: ${data.url}`;
  } else if (event === "setup_action_done") {
    setWizardBusy(false);
    if (data.setup) renderSetupStatus(data.setup);
    if (data.ok) {
      if (data.action === "tailscale_funnel" || data.action === "tailscale_login") {
        $("wizTsUrlRow").classList.add("hidden");
      }
      showToast("Setup step completed", "success");
    } else {
      showToast(data.error || "Setup step failed", "error");
    }
  } else if (event === "download_state") {
    if (data.status === "downloading") {
      $("dlProgressRow").classList.remove("hidden");
      $("confirmDlBtn").disabled = true;
      $("wizDownloadModelBtn").disabled = true;
      $("wizDownloadModelBtn").textContent = "Downloading...";
      $("dlStatusText").textContent = `Downloading ${data.repo_id} into models/...`;
      appendLog($("wizConsole"), `Downloading ${data.repo_id} into models/...`);
    } else if (data.status === "done") {
      $("dlProgressRow").classList.add("hidden");
      $("confirmDlBtn").disabled = false;
      $("wizDownloadModelBtn").disabled = false;
      $("wizDownloadModelBtn").textContent = "Download Selected Model";
      $("downloadModal").classList.add("hidden");
      if (data.target_role === "peer") $("peerModel").value = data.path;
      else $("hostModel").value = data.path;
      appendLog($("wizConsole"), `Model saved to ${data.path}`);
      window.pywebview.api.get_setup_status().then((st) => {
        renderSetupStatus(st);
        if (data.path) $("wizLocalModels").value = data.path;
      }).catch(() => {});
      showToast(`Model saved to ${data.path}`, "success");
    } else if (data.status === "error") {
      $("dlProgressRow").classList.add("hidden");
      $("confirmDlBtn").disabled = false;
      $("wizDownloadModelBtn").disabled = false;
      $("wizDownloadModelBtn").textContent = "Download Selected Model";
      appendLog($("wizConsole"), `Download error: ${data.error}`);
      showToast(`Download failed: ${data.error}`, "error");
    }
  } else if (event === "cloud_state") {
    renderCloudState(data);
  } else if (event === "cloud_progress") {
    updateCloudProgress(data);
  }
};

function appendLog(el, line) {
  el.textContent += line + "\n";
  el.scrollTop = el.scrollHeight;
}

function renderPipelineTopology(pipeline) {
  $("pipelineSummaryMeta").textContent = `— ${pipeline.total_layers} layers • ${pipeline.routing}`;
  const flow = $("topologyFlow");
  flow.innerHTML = "";
  (pipeline.nodes || []).forEach((n, idx) => {
    if (idx > 0) {
      const arrow = document.createElement("div");
      arrow.className = "flow-arrow";
      arrow.textContent = "→";
      flow.appendChild(arrow);
    }
    const card = document.createElement("div");
    card.className = `node-card ${n.is_host ? "host-node" : ""}`;
    card.innerHTML = `
      <div class="node-top">
        <span class="node-name">${escapeHtml(n.name)}</span>
        <span class="layer-pill">Layers ${escapeHtml(n.layers)}</span>
      </div>
      <div class="node-row"><span>Role</span><span>${escapeHtml(n.role)}</span></div>
      <div class="node-row"><span>Device</span><span>${escapeHtml(n.device)} (${escapeHtml(n.free_mem)})</span></div>
      <div class="node-row"><span>Link / RTT</span><span>${escapeHtml(n.connection)} • ${escapeHtml(n.rtt)}</span></div>
    `;
    flow.appendChild(card);
  });
}

function renderProbeResults(rows) {
  const grid = $("probeResults");
  grid.innerHTML = "";
  rows.forEach((r) => {
    const card = document.createElement("div");
    card.className = "node-card";
    const badgeColor = r.reachable ? "#15803d" : "#dc2626";
    card.innerHTML = `
      <div class="node-top">
        <span class="node-name">${escapeHtml(r.name)}</span>
        <span style="color:${badgeColor}; font-weight:700; font-size:11.5px;">${r.reachable ? "REACHABLE" : "OFFLINE"}</span>
      </div>
      <div class="node-row"><span>Endpoint</span><span>${escapeHtml(r.address)}</span></div>
      <div class="node-row"><span>Device / Mem</span><span>${escapeHtml(r.device)} (${escapeHtml(r.free_mem)})</span></div>
      <div class="node-row"><span>Detail</span><span>${escapeHtml(r.detail)}</span></div>
    `;
    grid.appendChild(card);
  });
}

// ------------------------------------------------------------------
// Chat Actions
// ------------------------------------------------------------------

function finishGenerationUI() {
  state.generating = false;
  state.activeAssistantBubble = null;
  state.activeAssistantRaw = "";
  $("stopGenBtn").classList.add("hidden");
  $("sendPromptBtn").disabled = !state.hostRunning;
}

async function sendPrompt(textOverride = null) {
  const input = $("promptInput");
  const prompt = (textOverride ?? input.value).trim();
  if (!prompt || state.generating) return;

  if (!state.hostRunning) {
    showToast("Start the Host pipeline first.", "error");
    return;
  }

  if (textOverride === null) input.value = "";
  $("chatEmptyState")?.classList.add("hidden");

  const scroller = $("chatMessages");
  const userMsg = document.createElement("div");
  userMsg.className = "msg user";
  userMsg.innerHTML = `<div class="msg-role">You</div><div class="msg-bubble">${escapeHtml(prompt).replace(/\n/g, "<br>")}</div>`;
  scroller.appendChild(userMsg);

  const asstMsg = document.createElement("div");
  asstMsg.className = "msg assistant";
  asstMsg.innerHTML = `<div class="msg-role">Assistant</div><div class="msg-bubble streaming-cursor"></div>`;
  scroller.appendChild(asstMsg);

  state.activeAssistantBubble = asstMsg.querySelector(".msg-bubble");
  state.activeAssistantRaw = "";
  state.generating = true;
  $("sendPromptBtn").disabled = true;
  $("stopGenBtn").classList.remove("hidden");
  scroller.scrollTop = scroller.scrollHeight;

  const res = await window.pywebview.api.send_prompt(prompt);
  if (!res.ok) {
    showToast(res.error || "Failed to send prompt", "error");
    finishGenerationUI();
  }
}

// ------------------------------------------------------------------
// Wire UI Buttons & Startup
// ------------------------------------------------------------------

function setupBindings() {
  // Host YAML & Model
  $("hostBrowseYamlBtn").onclick = async () => {
    const p = await window.pywebview.api.browse_yaml();
    if (p) {
      $("hostCfgPath").value = p;
      $("hostLoadYamlBtn").click();
    }
  };
  $("hostLoadYamlBtn").onclick = async () => {
    try {
      const res = await window.pywebview.api.load_host_yaml($("hostCfgPath").value);
      applyHostConfig(res.config);
      showToast("Host config loaded", "success");
    } catch (e) {
      showToast(String(e), "error");
    }
  };
  $("hostSaveYamlBtn").onclick = async () => {
    try {
      await window.pywebview.api.save_host_yaml($("hostCfgPath").value, collectHostConfig());
      showToast("Host config saved", "success");
    } catch (e) {
      showToast(String(e), "error");
    }
  };
  $("hostBrowseModelBtn").onclick = async () => {
    const p = await window.pywebview.api.browse_folder();
    if (p) {
      $("hostModel").value = p;
      updateHostQuickConnect();
    }
  };
  if ($("hostBrowseGgufBtn")) {
    $("hostBrowseGgufBtn").onclick = async () => {
      const p = await window.pywebview.api.browse_gguf();
      if (p) {
        $("hostModel").value = p;
        updateHostQuickConnect();
      }
    };
  }
  if ($("hostDevice")) {
    $("hostDevice").onchange = async () => {
      const hw = await window.pywebview.api.detect_hardware($("hostDevice").value);
      if ($("hostHwInfo")) {
        $("hostHwInfo").textContent = hw.ok
          ? `Host GPU/Mem: ${hw.name} (${hw.type.toUpperCase()} • ${hw.free_mem} free)`
          : `Device unavailable: ${hw.name}`;
      }
    };
  }
  ["hostListenPort", "hostAuthToken", "hostModel"].forEach((id) => {
    $(id)?.addEventListener("input", updateHostQuickConnect);
  });
  if ($("copyQuickConnectBtn")) {
    $("copyQuickConnectBtn").onclick = async () => {
      const txt = $("hostQuickConnectBox")?.textContent || "";
      if (!txt) return;
      try {
        await navigator.clipboard.writeText(txt);
        showToast("Peer CLI commands copied!", "success");
      } catch {
        showToast("Copy from box below", "info");
      }
    };
  }

  // Host Controls
  $("probePeersBtn").onclick = async () => {
    try {
      await window.pywebview.api.probe_peers(collectHostConfig());
    } catch (e) {
      showToast(String(e), "error");
    }
  };
  $("startHostBtn").onclick = async () => {
    try {
      await window.pywebview.api.start_host(collectHostConfig());
    } catch (e) {
      showToast(String(e), "error");
    }
  };
  $("stopHostBtn").onclick = () => window.pywebview.api.stop_host();

  // Chat
  $("sendPromptBtn").onclick = () => sendPrompt();
  $("stopGenBtn").onclick = () => window.pywebview.api.stop_generation();
  $("clearChatBtn").onclick = async () => {
    await window.pywebview.api.clear_chat();
    $("chatMessages").innerHTML = "";
    showToast("Chat history cleared", "info");
  };
  $("promptInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendPrompt();
    }
  });
  document.querySelectorAll(".chip").forEach((chip) => {
    chip.onclick = () => sendPrompt(chip.dataset.prompt);
  });

  // Logs
  $("clearLogsBtn").onclick = () => ($("hostLogConsole").textContent = "");
  $("clearPeerLogsBtn").onclick = () => ($("peerLogConsole").textContent = "");

  // Peer YAML & Model
  $("peerBrowseYamlBtn").onclick = async () => {
    const p = await window.pywebview.api.browse_yaml();
    if (p) {
      $("peerCfgPath").value = p;
      $("peerLoadYamlBtn").click();
    }
  };
  $("peerLoadYamlBtn").onclick = async () => {
    try {
      const res = await window.pywebview.api.load_peer_yaml($("peerCfgPath").value);
      applyPeerConfig(res.config);
      showToast("Peer config loaded", "success");
    } catch (e) {
      showToast(String(e), "error");
    }
  };
  $("peerSaveYamlBtn").onclick = async () => {
    try {
      await window.pywebview.api.save_peer_yaml($("peerCfgPath").value, collectPeerConfig());
      showToast("Peer config saved", "success");
    } catch (e) {
      showToast(String(e), "error");
    }
  };
  $("peerBrowseModelBtn").onclick = async () => {
    const p = await window.pywebview.api.browse_folder();
    if (p) $("peerModel").value = p;
  };
  if ($("peerBrowseGgufBtn")) {
    $("peerBrowseGgufBtn").onclick = async () => {
      const p = await window.pywebview.api.browse_gguf();
      if (p) $("peerModel").value = p;
    };
  }
  if ($("peerConnectUrl")) {
    $("peerConnectUrl").addEventListener("input", () => {
      const raw = $("peerConnectUrl").value.trim();
      const m = raw.match(/^(wss|ws|tcp):\/\/([^:/]+)(?::(\d+))?/i);
      if (m) {
        const scheme = m[1].toLowerCase();
        $("peerTransport").value = scheme;
        $("peerHostAddr").value = m[2];
        $("peerHostPort").value = m[3] ? Number(m[3]) : (scheme === "wss" ? 443 : 5000);
      }
    });
  }
  $("peerDevice").onchange = async () => {
    const hw = await window.pywebview.api.detect_hardware($("peerDevice").value);
    $("peerHwName").textContent = hw.name;
    $("peerHwType").textContent = hw.type.toUpperCase();
    $("peerHwMem").textContent = hw.free_mem;
  };
  $("startPeerBtn").onclick = async () => {
    try {
      await window.pywebview.api.start_peer(collectPeerConfig());
    } catch (e) {
      showToast(String(e), "error");
    }
  };
  $("stopPeerBtn").onclick = () => window.pywebview.api.stop_peer();

  // Modals: Add Peer
  $("openAddPeerBtn").onclick = () => $("addPeerModal").classList.remove("hidden");
  $("cancelAddPeerBtn").onclick = () => $("addPeerModal").classList.add("hidden");
  $("newPeerMode").onchange = () => {
    $("newPeerOutboundFields").classList.toggle("hidden", $("newPeerMode").value !== "outbound");
  };
  $("confirmAddPeerBtn").onclick = () => {
    const name = $("newPeerName").value.trim();
    if (!name) return showToast("Peer name is required", "error");
    state.hostPeers.push({
      name,
      mode: $("newPeerMode").value,
      address: $("newPeerAddr").value.trim(),
      port: Number($("newPeerPort").value || 5001),
    });
    renderPeersList();
    $("newPeerName").value = "";
    $("addPeerModal").classList.add("hidden");
  };

  // Modals: Download Model
  $("hostDownloadBtn").onclick = () => {
    state.downloadTarget = "host";
    $("downloadModal").classList.remove("hidden");
  };
  $("peerDownloadBtn").onclick = () => {
    state.downloadTarget = "peer";
    $("downloadModal").classList.remove("hidden");
  };
  $("cancelDlBtn").onclick = () => $("downloadModal").classList.add("hidden");
  $("confirmDlBtn").onclick = async () => {
    try {
      await window.pywebview.api.download_model($("dlRepoId").value, state.downloadTarget);
    } catch (e) {
      showToast(String(e), "error");
    }
  };

  // Setup Wizard Bindings
  $("openWizardBtn").onclick = async () => {
    $("setupWizard").classList.remove("hidden");
    const st = await window.pywebview.api.get_setup_status();
    renderSetupStatus(st);
  };
  $("wizRefreshBtn").onclick = async () => {
    const st = await window.pywebview.api.get_setup_status();
    renderSetupStatus(st);
    showToast("Environment checks refreshed", "info");
  };
  $("wizSkipBtn").onclick = async () => {
    await window.pywebview.api.complete_setup({});
    $("setupWizard").classList.add("hidden");
  };
  document.querySelectorAll(".wiz-step-btn").forEach((btn) => {
    btn.onclick = () => setWizardStep(Number(btn.dataset.step));
  });
  $("wizClearLogBtn").onclick = () => ($("wizConsole").textContent = "");

  $("wizInstallPythonBtn").onclick = () => runWizardAction("install_python");
  $("wizInstallDepsBtn").onclick = () => runWizardAction("install_requirements");
  if ($("wizInstallVulkanBtn")) {
    $("wizInstallVulkanBtn").onclick = () => runWizardAction("install_vulkan");
  }
  $("wizInstallTsBtn").onclick = () => runWizardAction("install_tailscale");
  $("wizLoginTsBtn").onclick = () => runWizardAction("tailscale_login");
  $("wizFunnelTsBtn").onclick = () =>
    runWizardAction("tailscale_funnel", { port: Number($("hostListenPort").value || 5000) });
  $("wizFunnelOffBtn").onclick = () => runWizardAction("tailscale_funnel_off");
  $("wizOpenTsUrlBtn").onclick = () => {
    if (state.lastTsUrl) window.pywebview.api.run_setup_action("open_url", { url: state.lastTsUrl });
  };
  $("wizOpenDnsBtn").onclick = () =>
    window.pywebview.api.run_setup_action("open_url", { url: "https://login.tailscale.com/admin/dns" });
  $("wizCopyTsHostBtn").onclick = async () => {
    if (!state.lastTailscaleDns) return showToast("No *.ts.net hostname detected yet.", "error");
    try {
      await navigator.clipboard.writeText(state.lastTailscaleDns);
      showToast(`Copied: ${state.lastTailscaleDns}`, "success");
    } catch {
      showToast(state.lastTailscaleDns, "info");
    }
  };

  // Inline Cloud Model Refresh & Loading Overlay Cancel
  ["hostRefreshModelsBtn", "peerRefreshModelsBtn"].forEach((id) => {
    $(id)?.addEventListener("click", async () => {
      const res = await window.pywebview.api.refresh_cloud_manifest();
      if (res?.cloud) renderCloudState(res.cloud);
      if (res?.ok) showToast("Model list refreshed", "success");
      else showToast(res?.error || "Unable to reach model catalogue", "error");
    });
  });
  $("modelLoadCancelBtn")?.addEventListener("click", async () => {
    if (pendingCloudLoad?.modelId) {
      await window.pywebview.api.cancel_cloud_download(pendingCloudLoad.modelId);
    }
    hideModelLoader();
  });

  $("wizDownloadModelBtn").onclick = async () => {
    try {
      await window.pywebview.api.download_model($("wizModelRepo").value, "host");
    } catch (e) {
      showToast(String(e), "error");
    }
  };
  $("wizGenTokenBtn").onclick = () => {
    $("wizAuthToken").value = Math.random().toString(36).slice(2) + Math.random().toString(36).slice(2, 8);
  };
  $("wizFinishBtn").onclick = async () => {
    const selectedModel = $("wizLocalModels").value || "";
    const tsHost = state.lastTailscaleDns || "";
    const res = await window.pywebview.api.complete_setup({
      role: $("wizRole").value,
      model: selectedModel,
      auth_token: $("wizAuthToken").value.trim(),
      host_address: tsHost,
    });
    if (res.state) {
      applyHostConfig(res.state.host_config);
      applyPeerConfig(res.state.peer_config);
    }
    $("setupWizard").classList.add("hidden");
    const targetBtn = res.role === "peer" ? $("modeBtnPeer") : $("modeBtnHost");
    targetBtn.click();
    showToast("Setup complete! Ready to run.", "success");
  };
}

window.setWizardStep = function (step) {
  document.querySelectorAll(".wiz-step-btn").forEach((b) => {
    b.classList.toggle("active", Number(b.dataset.step) === step);
  });
  document.querySelectorAll(".wiz-pane").forEach((p, idx) => {
    p.classList.toggle("active", idx + 1 === step);
  });
};

function setWizardBusy(busy) {
  [
    "wizInstallPythonBtn",
    "wizInstallDepsBtn",
    "wizInstallVulkanBtn",
    "wizInstallTsBtn",
    "wizLoginTsBtn",
    "wizFunnelTsBtn",
    "wizFunnelOffBtn",
  ].forEach((id) => {
    if ($(id)) $(id).disabled = busy;
  });
}

async function runWizardAction(action, payload = {}) {
  setWizardBusy(true);
  appendLog($("wizConsole"), `> Running ${action}...`);
  await window.pywebview.api.run_setup_action(action, payload);
}

function renderSetupStatus(setup) {
  const py = setup.python || {};
  $("wizBadgePython").textContent = py.ok ? "Ready" : "Missing";
  $("wizPythonDetails").textContent = [
    `Bundled EXE Runtime : ${py.frozen ? `Yes (Python ${py.bundled_version})` : `Running from source (${py.bundled_version})`}`,
    `System Python       : ${py.system_python ? `${py.system_python_version} (${py.system_python})` : "Not found (Python 3.11+ required)"}`,
    `Local .venv         : ${py.venv_exists ? `Found (${py.venv_python})` : "Not created yet"}`,
  ].join("\n");

  const deps = setup.dependencies || {};
  const readyForApp = deps.ok;
  $("wizBadgeDeps").textContent = readyForApp
    ? (deps.venv_ok ? "All Ready (.venv + App)" : "App Ready")
    : `Missing ${deps.missing.length}`;
  const verPairs = Object.entries(deps.versions || {}).map(([k, v]) => `${k}==${v}`).join(", ");
  const venvSummary = deps.venv_ok
    ? "All packages installed in .venv"
    : `Missing in .venv: ${(deps.venv_missing || []).join(", ")}`;
  const gpu = setup.gpu || {};
  const cudaSummary = gpu.cuda_available ? `Yes (${(gpu.cuda_devices || []).join(", ")})` : "No";
  const vkSummary = gpu.vulkan_available
    ? (gpu.vulkan_devices || []).map((d) => `${d.selector} ${d.name} (${d.free_mem})`).join(", ")
    : (gpu.vulkan_installed ? "llama_cpp installed, 0 Vulkan devices" : "Not installed (click Install AMD Vulkan Support)");
  $("wizDepsDetails").textContent = [
    `App / EXE Runtime   : ${deps.ok ? "All 9 core packages ready" : `Missing: ${deps.missing.join(", ")}`}`,
    `Loaded Versions     : ${verPairs || "-"}`,
    `Local .venv Status  : ${venvSummary}`,
    `NVIDIA CUDA         : ${cudaSummary}`,
    `AMD / Vulkan GPU    : ${vkSummary}`,
    `requirements.txt    : ${deps.requirements_exists ? "Found" : "Not found"}`,
  ].join("\n");

  const ts = setup.tailscale || {};
  state.lastTailscaleDns = ts.dns_name || "";
  if (!ts.installed) {
    $("wizBadgeTailscale").textContent = "Not Installed";
  } else if (!ts.logged_in) {
    $("wizBadgeTailscale").textContent = "Sign-In Needed";
  } else if (ts.funnel_active) {
    $("wizBadgeTailscale").textContent = "Funnel Active";
  } else {
    $("wizBadgeTailscale").textContent = "Connected";
  }
  $("wizTailscaleDetails").textContent = [
    `Installed    : ${ts.installed ? `Yes (${ts.exe})` : "No"}`,
    `Status       : ${ts.backend_state || "Unknown"}`,
    `MagicDNS Host: ${ts.dns_name || "-"}`,
    `Tailscale IP : ${ts.ip || "-"}`,
    `Funnel :5000 : ${ts.funnel_active ? "ACTIVE on port 443" : "Off"}`,
    ts.funnel_detail ? `Funnel Info  :\n${ts.funnel_detail}` : "",
  ].filter(Boolean).join("\n");

  const models = setup.models || [];
  $("wizBadgeModel").textContent = models.length > 0 ? `${models.length} model(s)` : "No model yet";
  const sel = $("wizLocalModels");
  sel.innerHTML = "";
  if (models.length === 0) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "(None downloaded yet — click Download)";
    sel.appendChild(opt);
  } else {
    models.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m;
      opt.textContent = m;
      sel.appendChild(opt);
    });
  }
  if (!$("wizAuthToken").value && setup.suggested_token) {
    $("wizAuthToken").value = $("hostAuthToken").value || setup.suggested_token;
  }
}

function _escHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function _fmtBytes(bytes) {
  const n = Number(bytes || 0);
  if (n <= 0) return "Unknown";
  if (n >= 1024 ** 3) return `${(n / (1024 ** 3)).toFixed(2)} GiB`;
  if (n >= 1024 ** 2) return `${(n / (1024 ** 2)).toFixed(1)} MiB`;
  return `${(n / 1024).toFixed(0)} KiB`;
}

function _fmtSpeed(bps) {
  const n = Number(bps || 0);
  if (n <= 0) return "";
  return `${(n / (1024 ** 2)).toFixed(1)} MiB/s`;
}

const LOADER_CAPTIONS = [
  "Waking up the neural layers...",
  "Warming up attention heads...",
  "Arranging transformer blocks...",
  "Tuning tensor pipelines...",
  "Almost ready for your first prompt...",
  "Verifying model integrity...",
];
let pendingCloudLoad = null; // { modelId, modelName, role }
let loaderCaptionTimer = null;
let loaderCaptionIdx = 0;

function showModelLoader(modelId, modelName, role) {
  pendingCloudLoad = { modelId, modelName, role };
  loaderCaptionIdx = 0;
  $("modelLoadingOverlay")?.classList.remove("hidden");
  if ($("modelLoadTitle")) $("modelLoadTitle").textContent = `Loading ${modelName}`;
  if ($("modelLoadCaption")) $("modelLoadCaption").textContent = LOADER_CAPTIONS[0];
  if ($("modelLoadFill")) $("modelLoadFill").style.width = "6%";
  if ($("modelLoadPct")) $("modelLoadPct").textContent = "0%";
  if ($("modelLoadMeta")) $("modelLoadMeta").textContent = "Preparing...";
  clearInterval(loaderCaptionTimer);
  loaderCaptionTimer = setInterval(() => {
    loaderCaptionIdx = (loaderCaptionIdx + 1) % LOADER_CAPTIONS.length;
    if ($("modelLoadCaption")) {
      $("modelLoadCaption").textContent = LOADER_CAPTIONS[loaderCaptionIdx];
    }
  }, 2400);
}

function hideModelLoader() {
  clearInterval(loaderCaptionTimer);
  loaderCaptionTimer = null;
  pendingCloudLoad = null;
  $("modelLoadingOverlay")?.classList.add("hidden");
}

function updateCloudProgress(prog) {
  if (!prog || !prog.model_id) return;
  if (!pendingCloudLoad || pendingCloudLoad.modelId !== prog.model_id) return;
  const pct = Math.max(4, Math.min(100, Number(prog.percent || 0)));
  if ($("modelLoadFill")) $("modelLoadFill").style.width = `${pct}%`;
  if ($("modelLoadPct")) $("modelLoadPct").textContent = `${Number(prog.percent || 0).toFixed(0)}%`;
  if (prog.status === "verifying") {
    if ($("modelLoadCaption")) $("modelLoadCaption").textContent = "Double-checking model integrity...";
    if ($("modelLoadMeta")) $("modelLoadMeta").textContent = "Verifying SHA-256...";
  } else if (prog.status === "downloading") {
    const spd = _fmtSpeed(prog.speed_bps);
    if ($("modelLoadMeta")) {
      $("modelLoadMeta").textContent = spd ? `${spd}` : "Connecting...";
    }
  } else if (prog.status === "downloaded") {
    if ($("modelLoadFill")) $("modelLoadFill").style.width = "100%";
    if ($("modelLoadPct")) $("modelLoadPct").textContent = "100%";
    if ($("modelLoadCaption")) $("modelLoadCaption").textContent = "Ready to roll!";
    const finished = { ...pendingCloudLoad };
    setTimeout(async () => {
      const res = await window.pywebview.api.load_cloud_model(finished.modelId, finished.role);
      if (res?.ok) {
        if (finished.role === "peer") $("peerModel").value = res.path;
        else $("hostModel").value = res.path;
        updateHostQuickConnect();
        showToast(`${finished.modelName} is ready!`, "success");
      }
      hideModelLoader();
    }, 350);
  } else if (prog.status === "error") {
    hideModelLoader();
    showToast(prog.error || "Could not load model", "error");
  } else if (prog.status === "cancelled") {
    hideModelLoader();
    showToast("Model loading cancelled", "info");
  }
}

function _renderInlinePicker(containerId, models, role) {
  const el = $(containerId);
  if (!el) return;
  if (!models || models.length === 0) {
    el.innerHTML = `<div class="inline-model-empty">No models available yet. Click <strong>Refresh</strong>.</div>`;
    return;
  }
  const currentPath = role === "peer" ? ($("peerModel")?.value || "") : ($("hostModel")?.value || "");
  el.innerHTML = models.map((m) => {
    const id = _escHtml(m.id);
    const isSelected = (m.loaded_roles && m.loaded_roles.includes(role)) || (m.local_path && currentPath === m.local_path);
    const isActive = m.state === "Downloading" || m.state === "Verifying";
    const statusText = isActive ? "Loading..." : isSelected ? "Selected" : m.downloaded ? "Ready" : m.category;
    const statusCls = isActive ? "active" : (m.downloaded || isSelected) ? "ready" : "";
    const meta = [m.quantization, _fmtBytes(m.size_bytes)].filter(Boolean).join(" • ");
    const delBtn = (m.downloaded && (!m.loaded_roles || m.loaded_roles.length === 0))
      ? `<button class="inline-del-btn" data-inline-del="${id}" title="Remove local copy">×</button>`
      : "";
    return `
      <div class="inline-model-item ${isSelected ? "selected" : ""}" data-inline-model="${id}" data-name="${_escHtml(m.name)}" data-downloaded="${m.downloaded ? "1" : "0"}" role="button" tabindex="0">
        <div class="inline-model-main">
          <div class="inline-model-name">${_escHtml(m.name)}</div>
          <div class="inline-model-meta">${_escHtml(meta)}</div>
        </div>
        <div class="inline-model-right">
          <span class="inline-status-pill ${statusCls}">${_escHtml(statusText)}</span>
          ${delBtn}
        </div>
      </div>
    `;
  }).join("");

  el.querySelectorAll("[data-inline-del]").forEach((btn) => {
    btn.onclick = async (ev) => {
      ev.stopPropagation();
      const modelId = btn.dataset.inlineDel;
      const res = await window.pywebview.api.delete_cloud_model(modelId);
      if (res?.ok) showToast("Removed local cached model", "info");
      else showToast(res?.error || "Could not remove model", "error");
    };
  });

  el.querySelectorAll("[data-inline-model]").forEach((card) => {
    card.onclick = async () => {
      const modelId = card.dataset.inlineModel;
      const modelName = card.dataset.name;
      const downloaded = card.dataset.downloaded === "1";
      if (downloaded) {
        const res = await window.pywebview.api.load_cloud_model(modelId, role);
        if (res?.ok) {
          if (role === "peer") $("peerModel").value = res.path;
          else $("hostModel").value = res.path;
          updateHostQuickConnect();
          showToast(`${modelName} selected for ${role.toUpperCase()}`, "success");
        } else {
          showToast(res?.error || "Could not select model", "error");
        }
        return;
      }
      showModelLoader(modelId, modelName, role);
      const res = await window.pywebview.api.download_cloud_model(modelId);
      if (!res?.ok) {
        hideModelLoader();
        showToast(res?.error || "Could not start loading model", "error");
      }
    };
  });
}

function renderCloudState(cloud) {
  if (!cloud) return;
  const models = cloud.models || [];
  _renderInlinePicker("hostCloudPicker", models, "host");
  _renderInlinePicker("peerCloudPicker", models, "peer");

  const storage = cloud.storage || {};
  const hint = storage.free_bytes ? `Free space: ${_fmtBytes(storage.free_bytes)}` : "";
  if ($("hostStorageHint")) $("hostStorageHint").textContent = hint;
  if ($("peerStorageHint")) $("peerStorageHint").textContent = hint;
}

window.addEventListener("pywebviewready", async () => {
  setupBindings();
  try {
    const init = await window.pywebview.api.get_initial_state();
    state.devices = init.devices || [];
    state.network = init.network || {};
    $("hostCfgPath").value = init.host_path;
    applyHostConfig(init.host_config);
    $("peerCfgPath").value = init.peer_path;
    applyPeerConfig(init.peer_config);
    if (init.hardware) {
      if ($("hostHwInfo")) {
        $("hostHwInfo").textContent = init.hardware.ok
          ? `Host GPU/Mem: ${init.hardware.name} (${(init.hardware.type || "cpu").toUpperCase()} • ${init.hardware.free_mem} free)`
          : `Device unavailable: ${init.hardware.name}`;
      }
    }
    const peerHw = init.peer_hardware || init.hardware;
    if (peerHw) {
      $("peerHwName").textContent = peerHw.name;
      $("peerHwType").textContent = (peerHw.type || "cpu").toUpperCase();
      $("peerHwMem").textContent = peerHw.free_mem;
    }
    if (init.setup) {
      renderSetupStatus(init.setup);
      if (!init.setup.setup_complete) {
        $("setupWizard").classList.remove("hidden");
      }
    }
    if (window.pywebview.api.get_cloud_state) {
      window.pywebview.api.get_cloud_state().then(async (res) => {
        if (res?.cloud) {
          renderCloudState(res.cloud);
          if (res.cloud.manifest_configured && res.cloud.manifest_source !== "live") {
            const refreshed = await window.pywebview.api.refresh_cloud_manifest();
            if (refreshed?.cloud) renderCloudState(refreshed.cloud);
          }
        }
      }).catch(() => {});
    }
  } catch (e) {
    showToast(`Failed loading initial state: ${e}`, "error");
  }
});
