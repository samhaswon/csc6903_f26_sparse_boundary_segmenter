"""Validate confidence diagnostics against independent losses and paired changes."""
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from analysis.confidence_diagnostic import statistics
from analysis.summarize_confidence_diagnostic import paired_statistics


class ConfidenceDiagnosticTests(unittest.TestCase):
    def test_extreme_soft_target_bce_and_calibration(self) -> None:
        logits = np.array([[-1000., -5., 0., 5., 1000.]], dtype=np.float32)
        soft = np.array([[1., .2, .5, .8, 0.]], dtype=np.float64)
        result = statistics(logits, soft)
        expected = F.binary_cross_entropy_with_logits(
            torch.from_numpy(logits).double(), torch.from_numpy(soft), reduction='sum')
        self.assertAlmostEqual(result['bce_sum'], expected.item())
        self.assertEqual(result['errors'], 3)
        self.assertEqual(result['incorrect_wrong_0.99'], 2)
        for temperature in (1., 1.25, 1.5, 2., 3.):
            expected = F.binary_cross_entropy_with_logits(
                torch.from_numpy(logits).double() / temperature,
                torch.from_numpy(soft), reduction='sum')
            self.assertAlmostEqual(result[f't{temperature}_bce_sum'], expected.item())
            self.assertEqual(sum(result[f't{temperature}_bin{i}_n'] for i in range(15)), 5)
        self.assertAlmostEqual(result['correct_bce_sum'] + result['incorrect_bce_sum'],
                               result['bce_sum'])

    def test_paired_error_attribution_accounts_for_entire_change(self) -> None:
        early = np.array([[-1., 1., -1., 1.]], dtype=np.float32)
        late = np.array([[-2., -2., 2., 2.]], dtype=np.float32)
        soft = np.ones((1, 4), dtype=np.float64)
        paired = paired_statistics(early, late, soft)
        groups = ('persistent_wrong', 'newly_wrong', 'corrected', 'persistent_correct')
        self.assertTrue(all(paired[f'{group}_pixels'] == 1 for group in groups))
        actual = sum(paired[f'{group}_bce_change_sum'] for group in groups)
        expected = statistics(late, soft)['bce_sum'] - statistics(early, soft)['bce_sum']
        self.assertAlmostEqual(actual, expected)
        empty = statistics(np.full((3, 3), -2., dtype=np.float32), np.zeros((3, 3)))
        self.assertEqual(empty['iou'], 1.)


if __name__ == '__main__':
    unittest.main()
