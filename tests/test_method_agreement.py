import unittest

import numpy as np

from scripts.analyze_method_agreement import icc_2_1, regression_metrics


class MethodAgreementTests(unittest.TestCase):
    def test_perfect_rater_agreement_has_icc_one(self) -> None:
        matrix = np.asarray([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [4.0, 4.0, 4.0]])
        self.assertAlmostEqual(icc_2_1(matrix), 1.0)

    def test_bland_altman_bias_uses_estimate_minus_reference(self) -> None:
        metrics = regression_metrics(np.asarray([10.0, 20.0]), np.asarray([12.0, 22.0]))
        self.assertAlmostEqual(metrics["mae"], 2.0)
        self.assertAlmostEqual(metrics["bland_altman_bias"], 2.0)


if __name__ == "__main__":
    unittest.main()
