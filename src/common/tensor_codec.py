"""Tensor serialization and deserialization using float16 on the wire.

Half precision (float16) halves LAN/WAN traffic versus float32 with negligible
quality change for activations and logits. Accepts both PyTorch tensors and
NumPy arrays so lightweight mobile/Termux peers can run without PyTorch.
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    import torch
except ImportError:  # Mobile/Termux peers can run without PyTorch using NumPy + llama.cpp.
    torch = None  # type: ignore[assignment]


def encode_tensor(tensor: Any) -> tuple[bytes, list[int], str]:
    """Convert a PyTorch tensor or NumPy array to contiguous float16 raw bytes.

    Returns:
        (raw_bytes, shape_list, dtype_str)
    """
    if isinstance(tensor, np.ndarray):
        arr_f16 = np.ascontiguousarray(tensor, dtype=np.float16)
        return arr_f16.tobytes(), list(arr_f16.shape), "float16"

    if torch is not None and isinstance(tensor, torch.Tensor):
        t_f16 = tensor.detach().to(device="cpu", dtype=torch.float16).contiguous()
        arr = t_f16.numpy()
        return arr.tobytes(), list(t_f16.shape), "float16"

    arr_f16 = np.ascontiguousarray(np.asarray(tensor), dtype=np.float16)
    return arr_f16.tobytes(), list(arr_f16.shape), "float16"


def decode_tensor(
    data: bytes | bytearray | memoryview,
    shape: list[int] | tuple[int, ...],
    dtype: str = "float16",
    device: Any = "cpu",
    as_numpy: bool = False,
) -> Any:
    """Reconstruct a PyTorch tensor (or NumPy array when `as_numpy=True` / no torch) from wire bytes."""
    if dtype != "float16":
        raise ValueError(f"Unsupported wire dtype '{dtype}'; V1 expects 'float16'.")
    if isinstance(data, bytearray):
        # bytearray is already writable, avoiding an extra CPU memcpy.
        np_arr = np.frombuffer(data, dtype=np.float16)
    else:
        np_arr = np.frombuffer(data, dtype=np.float16).copy()
    reshaped = np_arr.reshape(tuple(shape))

    if as_numpy or torch is None:
        return reshaped

    tensor = torch.from_numpy(reshaped)
    target_device = device if isinstance(device, torch.device) else torch.device(str(device))
    if target_device.type != "cpu":
        tensor = tensor.to(device=target_device)
    return tensor
