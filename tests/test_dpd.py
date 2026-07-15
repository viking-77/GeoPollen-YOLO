import unittest

import torch

from ultralytics.nn.modules import DPD


class DPDTest(unittest.TestCase):
    def test_downsamples_and_preserves_requested_channels(self) -> None:
        module = DPD(16, 32)
        x = torch.randn(2, 16, 48, 64, requires_grad=True)
        y = module(x)
        self.assertEqual(tuple(y.shape), (2, 32, 24, 32))
        y.mean().backward()
        self.assertIsNotNone(x.grad)

    def test_gate_starts_as_equal_blend(self) -> None:
        module = DPD(8, 16).eval()
        x = torch.randn(1, 8, 20, 20)
        with torch.no_grad():
            expected = 0.5 * module.detail(x) + 0.5 * module.context(x)
            actual = module(x)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))

    def test_rejects_odd_spatial_dimensions(self) -> None:
        module = DPD(8, 16)
        with self.assertRaisesRegex(ValueError, "even spatial dimensions"):
            module(torch.randn(1, 8, 21, 20))


if __name__ == "__main__":
    unittest.main()
