#!/usr/bin/env bash
# Setup Local LLM Runner CLI peer on Android (Termux) using phone GPU (Vulkan) + CPU + RAM.
set -euo pipefail

echo "=== Local LLM Runner — Android / Termux Setup ==="
pkg update -y
pkg install -y python clang cmake ninja git pkg-config vulkan-headers vulkan-loader-android

python -m pip install --upgrade pip
python -m pip install -r requirements-mobile.txt
python -m pip install -e . --no-deps

echo "Building llama-cpp-python with Android Vulkan GPU + ARM64 CPU support..."
if CMAKE_ARGS="-DGGML_VULKAN=on" python -m pip install --no-binary llama-cpp-python llama-cpp-python; then
  echo "Vulkan GPU + CPU build succeeded."
else
  echo "Vulkan build failed on this device; falling back to CPU NEON/dotprod build..."
  python -m pip install --no-binary llama-cpp-python llama-cpp-python
fi

echo ""
echo "Setup complete! Check detected phone GPU/CPU/RAM with:"
echo "  python -m src.cli devices"
echo ""
echo "Join a host on LAN or Tailscale using phone GPU+CPU+RAM:"
echo "  python -m src.cli peer -n phone-1 -m models/Qwen2.5-0.5B-Instruct --connect tcp://<HOST_IP>:5000 -d phone --token <SECRET>"
