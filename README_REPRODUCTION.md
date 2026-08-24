# FT-Transformer: End-to-End Fault Tolerant Attention

This is the corrected project for:

> FT-Transformer: Resilient and Reliable Transformer with End-to-End Fault Tolerant Attention

Official repository used:

```text
https://github.com/HuangliangDai/FT-Transformer
commit: fda8a7cbd6b417f5c687b561de216c690aa432fc
```

The previous tabular-data project has been removed. This project contains the official CUDA artifact plus a small PyTorch reading demo.

## What the paper actually protects

The artifact is a fused FlashAttention-style CUDA implementation. It does not use `NumericalFeatureTokenizer`, `CategoricalFeatureTokenizer`, or a tabular `CLS Token` as its core algorithm.

The official README describes three protection ideas:

- Strided-ABFT for linear operations.
- Selective Neuron Value Restriction for nonlinear operations.
- Checksum reuse and Tensor Core-aware mapping for lower overhead.

The four source variants are selected at build time:

```text
Basic      baseline FlashAttention
ABFT       Strided-ABFT protection
SNVR       selective nonlinear-value protection
Optimized  combined optimized protection
```

## Run the no-CUDA learning example

The current machine already has PyTorch with CUDA, but this example only needs PyTorch and runs on CPU or GPU:

```bash
cd /home/zzt_gra/home/ft-transformer-learning
python3 learning_demo/minimal_fault_demo.py
python3 -m unittest discover -s tests -v
```

It shows the correct attention shapes:

```text
Q/K/V:        [B, S, H, D]
scores QK^T:  [B, H, S_q, S_k]
softmax P:    [B, H, S_q, S_k]
output P @ V: [B, S_q, H, D]
```

It also injects a single additive transient fault and checks the output checksum invariant.

## Build the official CUDA artifact

The upstream README requires CUDA >= 12.4, CMake >= 3.12, GCC >= 5, and PyTorch >= 2.3. The build additionally expects gflags and OpenMP.

The official build script supports:

```bash
bash build.sh -v Basic
bash build.sh -v ABFT
bash build.sh -v SNVR
bash build.sh -v Optimized
```

The upstream script defaults to CUDA architecture 80 for A100. For an RTX 5060, change `CUDA_ARCHITECTURE` in `build.sh` to the architecture supported by your installed nvcc before building. Do not assume the driver version alone tells you the compiler architecture support.

After building, use the official executable flags, for example:

```bash
./output/bin/etoe_ft_attention \
  --b=1 --sq=128 --sk=128 --hq=8 --hk=8 --d=64 \
  --is_causal=false --enable_check=true
```

The exact binary path can be confirmed with `find output -type f -executable`.

