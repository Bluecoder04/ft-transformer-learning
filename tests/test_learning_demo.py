import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "learning_demo"))
from fault_tolerant_attention import (  # noqa: E402
    attention,
    checksum_error_detected,
    inject_single_error,
    strided_checksum,
)


class FaultTolerantAttentionTests(unittest.TestCase):
    def test_attention_shapes(self) -> None:
        q = torch.randn(2, 5, 4, 8)
        output, trace = attention(q, q, q)
        self.assertEqual(trace.scores.shape, (2, 4, 5, 5))
        self.assertEqual(trace.probabilities.shape, (2, 4, 5, 5))
        self.assertEqual(output.shape, (2, 5, 4, 8))

    def test_checksum_detects_single_error(self) -> None:
        clean = torch.zeros(1, 2, 2, 4)
        faulty = inject_single_error(clean, (0, 0, 0, 0), 2.0)
        detected, delta = checksum_error_detected(clean, faulty, stride=2)
        self.assertTrue(bool(detected.any()))
        self.assertGreater(float(delta.max()), 0.0)

    def test_clean_checksum_is_zero_difference(self) -> None:
        x = torch.randn(2, 3, 2, 4)
        detected, delta = checksum_error_detected(x, x, stride=2)
        self.assertFalse(bool(detected.any()))
        self.assertTrue(torch.equal(strided_checksum(x, 2), strided_checksum(x, 2)))
        self.assertEqual(float(delta.max()), 0.0)


if __name__ == "__main__":
    unittest.main()

