"""Next-token sampling from logits using repetition penalty, top-k, temperature, and top-p.

Supports both PyTorch tensors (CUDA/CPU) and NumPy arrays (lightweight mobile peers).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


def _sample_numpy(
    logits: np.ndarray,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
    generated_ids: Sequence[int] | None,
) -> int:
    work = np.asarray(logits, dtype=np.float32)
    if work.ndim == 2:
        work = work[0]
    work = work.copy()

    if repetition_penalty > 1.0 and generated_ids:
        seen = np.array(sorted(set(int(x) for x in generated_ids)), dtype=np.int64)
        valid = seen[(seen >= 0) & (seen < work.shape[0])]
        if valid.size > 0:
            scores = work[valid]
            work[valid] = np.where(
                scores < 0,
                scores * repetition_penalty,
                scores / repetition_penalty,
            )

    if temperature <= 0.0:
        return int(np.argmax(work))

    scaled = work / float(temperature)
    vocab = scaled.shape[0]

    if 0 < top_k < vocab:
        top_idx = np.argpartition(scaled, -top_k)[-top_k:]
        order = np.argsort(scaled[top_idx])[::-1]
        cand_idx = top_idx[order]
        cand_vals = scaled[cand_idx]
    else:
        cand_idx = np.argsort(scaled)[::-1]
        cand_vals = scaled[cand_idx]

    if 0.0 < top_p < 1.0 and cand_vals.size > 1:
        shifted = cand_vals - cand_vals[0]
        exp_v = np.exp(shifted)
        probs = exp_v / np.sum(exp_v)
        cum = np.cumsum(probs)
        remove = cum > top_p
        remove[1:] = remove[:-1].copy()
        remove[0] = False
        cand_vals = np.where(remove, -np.inf, cand_vals)

    max_v = float(np.max(cand_vals))
    probs = np.exp(cand_vals - max_v)
    probs /= np.sum(probs)
    pos = int(np.random.choice(cand_vals.shape[0], p=probs))
    return int(cand_idx[pos])


def sample_next_token(
    logits: Any,
    temperature: float = 0.5,
    top_p: float = 0.9,
    top_k: int = 40,
    repetition_penalty: float = 1.1,
    generated_ids: Sequence[int] | None = None,
) -> int:
    """Select the next token ID from `[1, vocab_size]` or `[vocab_size]` logits on GPU, CPU, or NumPy."""
    if isinstance(logits, np.ndarray) or torch is None:
        return _sample_numpy(
            np.asarray(logits),
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            generated_ids=generated_ids,
        )

    if logits.dim() == 2:
        logits = logits[0]

    has_rep = repetition_penalty > 1.0 and bool(generated_ids)
    work = logits.to(dtype=torch.float32)
    if has_rep:
        work = work.clone()
        seen = torch.tensor(list(set(generated_ids)), dtype=torch.long, device=work.device)
        scores = work[seen]
        work[seen] = torch.where(
            scores < 0,
            scores * repetition_penalty,
            scores / repetition_penalty,
        )

    if temperature <= 0.0:
        return int(torch.argmax(work).item())

    scaled = work / temperature

    if top_k > 0 and top_k < scaled.numel():
        top_vals, top_idx = torch.topk(scaled, top_k)
        if 0.0 < top_p < 1.0:
            probs = torch.softmax(top_vals, dim=-1)
            cumulative_probs = torch.cumsum(probs, dim=-1)
            to_remove = cumulative_probs > top_p
            to_remove[1:] = to_remove[:-1].clone()
            to_remove[0] = False
            top_vals = top_vals.masked_fill(to_remove, float("-inf"))
        probs = torch.softmax(top_vals, dim=-1)
        choice = torch.multinomial(probs, num_samples=1)
        return int(top_idx[choice].item())

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(probs, dim=-1)
        to_remove = cumulative_probs > top_p
        to_remove[1:] = to_remove[:-1].clone()
        to_remove[0] = False
        sorted_logits = sorted_logits.masked_fill(to_remove, float("-inf"))
        probs = torch.softmax(sorted_logits, dim=-1)
        choice = torch.multinomial(probs, num_samples=1)
        return int(sorted_indices[choice].item())

    probs = torch.softmax(scaled, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1)
    return int(next_token.item())
