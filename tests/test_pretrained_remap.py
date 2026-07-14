#!/usr/bin/env python3

import unittest

import torch

from scripts.train import remap_state_dict


class PretrainedRemapTests(unittest.TestCase):
    def test_maps_only_compatible_shapes(self) -> None:
        source = {
            "old.branch.weight": torch.ones(2, 3),
            "old.branch.bias": torch.ones(2),
            "unrelated": torch.ones(1),
        }
        target = {
            "new.branch.weight": torch.zeros(2, 3),
            "new.branch.bias": torch.zeros(4),
        }
        mapped = remap_state_dict(source, target, [{"source": "old.", "target": "new."}])
        self.assertEqual(set(mapped), {"new.branch.weight"})
        self.assertTrue(torch.equal(mapped["new.branch.weight"], source["old.branch.weight"]))


if __name__ == "__main__":
    unittest.main()
