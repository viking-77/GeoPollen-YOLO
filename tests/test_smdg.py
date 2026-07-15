import unittest

import torch

from ultralytics.nn.modules import SMDG


class SMDGTest(unittest.TestCase):
    def test_shape_and_gradient_are_preserved(self) -> None:
        module = SMDG(32)
        x = torch.randn(2, 32, 24, 24, requires_grad=True)
        y = module(x)
        self.assertEqual(tuple(y.shape), tuple(x.shape))
        self.assertTrue(torch.isfinite(y).all())
        y.mean().backward()
        self.assertIsNotNone(x.grad)

    def test_channel_statistics_match_population_values(self) -> None:
        x = torch.tensor([[[[1.0, 3.0], [5.0, 7.0]]]])
        mean, std = SMDG.channel_mean_std(x, eps=0.0)
        self.assertAlmostEqual(float(mean), 4.0, places=6)
        self.assertAlmostEqual(float(std), 5.0**0.5, places=6)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for half-precision average pooling")
    def test_constant_half_precision_input_is_finite(self) -> None:
        module = SMDG(8).cuda().half()
        x = torch.ones(1, 8, 12, 12, dtype=torch.float16, device="cuda")
        y = module(x)
        self.assertTrue(torch.isfinite(y).all())


if __name__ == "__main__":
    unittest.main()
