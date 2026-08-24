# 30-minute reading path for the correct paper implementation

This repository follows the official CUDA artifact, not the unrelated tabular FT-Transformer.

## 0-5 minutes: establish the actual problem

Read `README.md` and `src/main.cu`.

The implementation is fused FlashAttention inference. Its logical operation is:

```text
Q [B, Sq, Hq, D]
K [B, Sk, Hk, D]
V [B, Sk, Hk, D]
    |
    +-- S = Q K^T                 [B, Hq, Sq, Sk]
    +-- P = softmax(S)            [B, Hq, Sq, Sk]
    +-- O = P V                   [B, Sq, Hq, D]
```

`src/main.cu` exposes `-b`, `-sq`, `-sk`, `-hq`, `-hk`, `-d`, causal mode, and correctness checking.

## 5-12 minutes: Basic path

Read `src/flash_attn_v2/Basic/flash_fwd_kernel.h`.

Follow the main loop:

1. Load Q/K/V tiles.
2. Compute the QK^T tile.
3. Apply causal/non-causal mask.
4. Online softmax update in `Basic/softmax.h`.
5. Compute P @ V into `acc_o`.
6. Epilogue writes O.

The Basic path has no fault protection. It is the control implementation.

## 12-20 minutes: Strided-ABFT

Compare `Basic/flash_fwd_kernel.h` with `ABFT/flash_fwd_kernel.h` and read `ABFT/utils.h`.

The ABFT path creates `checksum_o` and `checksum_o2`, passes them into the register-level GEMM, and verifies them after the accumulation. The invariant is a checksum of the computed output fragments. A transient error changes the invariant and can be detected/corrected in-kernel without a separate global memory round trip.

This is why the paper emphasizes Tensor Core-aware strided checksums: the checksum work follows the existing MMA/thread data mapping.

## 20-25 minutes: SNVR

Read `SNVR/softmax.h` and compare it with `Basic/softmax.h`.

The paper treats nonlinear operations differently from linear GEMM. SNVR selectively restricts neuron/intermediate values around the exponential softmax operation, avoiding the same checksum assumption for nonlinear computation.

The SNVR variant disables the ABFT output checksum path and focuses on the softmax-side protection. The exact implementation is visible in the versioned source.

## 25-30 minutes: Optimized path

Read `Optimized/flash_fwd_kernel.h` and `Optimized/utils.h`.

This combines:

```text
linear GEMM protection:     Strided-ABFT
nonlinear protection:       SNVR
overhead reduction:         checksum reuse / fused verification
```

The learning demo in `learning_demo/minimal_fault_demo.py` mirrors this flow with small PyTorch tensors. It is a pedagogical reference, not a replacement for the CUDA kernel.

