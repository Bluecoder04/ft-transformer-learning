"""Run the paper-aligned attention fault-tolerance learning example."""

import torch

from fault_tolerant_attention import attention, optimized_demo


def main() -> None:
    torch.manual_seed(0)
    # Official test layout: [batch, sequence, heads, head_dim].
    q = torch.randn(1, 4, 2, 4)
    k = torch.randn(1, 4, 2, 4)
    v = torch.randn(1, 4, 2, 4)

    output, trace = attention(q, k, v)
    print("Baseline attention shapes")
    print(f"Q/K/V:          {list(q.shape)}")
    print(f"scores QK^T:    {list(trace.scores.shape)}")
    print(f"softmax P:      {list(trace.probabilities.shape)}")
    print(f"output P @ V:   {list(output.shape)}")

    result = optimized_demo(q, k, v)
    print("\nFault experiment")
    print(f"fault detected: {result['fault_detected']}")
    print(f"checksum delta: {result['checksum_delta'].flatten().tolist()}")
    print(f"faulty output max difference: "
          f"{(result['faulty_output'] - result['clean_output']).abs().max().item():.4f}")


if __name__ == "__main__":
    main()

