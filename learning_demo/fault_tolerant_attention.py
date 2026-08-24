"""Small PyTorch teaching model for the official CUDA design.

This is intentionally not a replacement for the fused CUDA kernel. It mirrors
the dataflow and protection ideas on small tensors so they can be inspected
without compiling CUTLASS/CUTE code.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class AttentionTrace:
    q: Tensor
    k: Tensor
    v: Tensor
    scores: Tensor
    probabilities: Tensor
    output: Tensor


def inject_single_error(x: Tensor, index: tuple[int, ...], delta: float = 10.0) -> Tensor:
    """Return a copy with one additive transient fault."""
    corrupted = x.clone()
    corrupted[index] += delta
    return corrupted


def strided_checksum(x: Tensor, stride: int = 2) -> Tensor:
    """Checksum rows by summing values in each strided lane.

    The CUDA implementation performs this inside Tensor Core-aware fragments.
    Here the same invariant is represented as a readable tensor operation.
    """
    if x.shape[-1] % stride != 0:
        raise ValueError("last dimension must be divisible by stride")
    lanes = x.reshape(*x.shape[:-1], stride, x.shape[-1] // stride)
    return lanes.sum(dim=(-1, -2))


def checksum_error_detected(reference: Tensor, current: Tensor, stride: int = 2,
                            atol: float = 1e-5) -> tuple[Tensor, Tensor]:
    """Compare checksum invariants and return (detected_mask, difference)."""
    expected = strided_checksum(reference, stride)
    observed = strided_checksum(current, stride)
    difference = (observed - expected).abs()
    return difference > atol, difference


def selective_neuron_value_restriction(x: Tensor, limit: float = 1.0) -> Tensor:
    """Bound nonlinear intermediate values, mirroring the SNVR idea."""
    return x.clamp(min=-limit, max=limit)


def attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    causal: bool = False,
    use_snvr: bool = False,
    snvr_limit: float = 1.0,
) -> tuple[Tensor, AttentionTrace]:
    """Reference attention: softmax(QK^T / sqrt(D)) V."""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, v must have shape [B, S, H, D]")
    b, sq, h, d = q.shape
    if k.shape[:2] != (b, k.shape[1]) or v.shape != k.shape:
        raise ValueError("incompatible K/V shapes")

    # Official kernel uses [B, S, H, D] tensors and computes attention per head.
    qh = q.permute(0, 2, 1, 3)  # [B, H, Sq, D]
    kh = k.permute(0, 2, 3, 1)  # [B, H, D, Sk]
    vh = v.permute(0, 2, 1, 3)  # [B, H, Sk, D]
    scores = torch.matmul(qh, kh) / d**0.5  # [B, H, Sq, Sk]
    if causal:
        mask = torch.triu(torch.ones_like(scores, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    probabilities = torch.softmax(scores, dim=-1)  # nonlinear stage
    if use_snvr:
        probabilities = selective_neuron_value_restriction(probabilities, snvr_limit)
    output = torch.matmul(probabilities, vh).permute(0, 2, 1, 3).contiguous()
    trace = AttentionTrace(q, k, v, scores, probabilities, output)
    return output, trace


def optimized_demo(q: Tensor, k: Tensor, v: Tensor) -> dict[str, Tensor | bool]:
    """Run baseline and protected paths, returning inspectable diagnostics."""
    clean_output, clean = attention(q, k, v)
    corrupted_v = inject_single_error(v, (0, 0, 0, 0), delta=10.0)
    faulty_output, faulty = attention(q, k, corrupted_v)
    detected, checksum_delta = checksum_error_detected(
        clean_output, faulty_output, stride=2
    )
    _, protected = attention(q, k, corrupted_v, use_snvr=True)
    return {
        "clean_output": clean_output,
        "faulty_output": faulty_output,
        "checksum_delta": checksum_delta,
        "fault_detected": bool(detected.any()),
        "protected_output": protected.output,
        "scores": clean.scores,
        "probabilities": clean.probabilities,
    }

