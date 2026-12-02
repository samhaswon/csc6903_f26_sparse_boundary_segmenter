"""Check score controls and exact application of selected real corrections."""
import unittest

import torch
import torch.nn.functional as F

from analysis.router_score_ablation import assemble, score_terms, variants
from routing_supervision import utility_ranking_loss


class ScoreAblationTests(unittest.TestCase):
    def test_confidence_scores_depend_only_on_predictions(self) -> None:
        raw = torch.tensor([0., 1., -1., 2.])
        confidence = torch.tensor([0., 2., 10., 1000.])
        score, penalty = score_terms(raw, confidence, 'tanh8')
        self.assertTrue(bool((penalty >= 0).all() and (penalty <= 8).all()))
        torch.testing.assert_close(score, raw - penalty)
        _, robust = score_terms(raw, confidence, 'robust')
        _, shifted = score_terms(raw, confidence + 100., 'robust')
        torch.testing.assert_close(robust, shifted)
        score_terms(raw, torch.ones_like(raw), 'robust')
        final = variants('final')
        self.assertTrue(all(coefficient == 1. for _, coefficient, _ in final))
        self.assertGreater(len(variants('development')), len(final))

    def test_positive_temperature_preserves_tiles_but_changes_pair_loss(self) -> None:
        score = torch.tensor([[1., 8., 4., -5.]])
        utility = torch.tensor([[.2, 0., -.1, .8]])
        for temperature in (2., 4.):
            torch.testing.assert_close(score.topk(2).indices, (score / temperature).topk(2).indices)
            self.assertLess(float(utility_ranking_loss(score / temperature, utility)),
                            float(utility_ranking_loss(score, utility)))

    def test_assembled_output_uses_corrected_pixels_and_preserves_others(self) -> None:
        base = torch.full((1024, 1024), 2.)
        corrections = torch.arange(1024).float()[None, None].expand(1, 1024, 1024)
        canvas = F.fold(corrections, (1024, 1024), 32, stride=32).squeeze()
        selected = torch.tensor([0, 37, 1023])
        output = assemble(base, base + canvas, selected)
        self.assertTrue(torch.equal(output[:32, :32], (base + canvas)[:32, :32]))
        self.assertTrue(torch.equal(output[-32:, -32:], (base + canvas)[-32:, -32:]))
        self.assertTrue(torch.equal(output[:32, 32:64], base[:32, 32:64]))


if __name__ == '__main__':
    unittest.main()
