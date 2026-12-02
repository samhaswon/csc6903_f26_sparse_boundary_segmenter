"""Check diagnostic attribution and production pair-group accounting."""
import math
import unittest

import torch
import torch.nn.functional as F

from analysis.p256_router_diagnostic import confidence, group_diagnostics
from routing_supervision import utility_ranking_loss


class DiagnosticAccountingTests(unittest.TestCase):
    def test_extreme_logits_have_finite_disjoint_bce_attribution(self) -> None:
        logits = torch.tensor([[[[-1000., 1000., -20., 20., 0., 1.]]]])
        target = torch.tensor([[[[1., 0., .2, .8, .5, 1.]]]])
        result = confidence(logits, target)
        self.assertTrue(all(math.isfinite(value) for value in result.values()))
        attributed = sum(result[name + '_bce'] for name in (
            'hard_confident_wrong', 'soft', 'hard_other'))
        self.assertAlmostEqual(attributed, result['bce'], places=4)
        hard_bce = F.binary_cross_entropy_with_logits(logits, (target >= .5).float())
        self.assertAlmostEqual(result['bce'] - float(hard_bce),
                               result['soft_minus_hard_bce'], places=4)
        self.assertAlmostEqual(result['hard_confident_wrong_fraction'], 2 / 6, places=7)

    def test_pair_group_means_reconstruct_production_loss(self) -> None:
        scores = torch.tensor([[10., 3., 0., -7., -12., 1.]])
        utility = torch.tensor([[.8, .3, 0., -.1, -.9, 0.]])
        groups = group_diagnostics(scores, utility)
        penalties = [row['penalty'] for row in groups if row['mass'] > 0]
        self.assertEqual(len(penalties), 5)
        self.assertAlmostEqual(sum(penalties) / len(penalties),
                               float(utility_ranking_loss(scores, utility)), places=6)
        shifted = utility_ranking_loss(scores + 100., utility)
        self.assertEqual(float(shifted), float(utility_ranking_loss(scores, utility)))


if __name__ == '__main__':
    unittest.main()
