"""Verify read-only norm accounting against PyTorch's actual clipping."""
import json
from pathlib import Path
import tempfile
import unittest

import torch

from analysis.global_clip_audit import gradient_snapshot, observe_training_clips


class ClipAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = torch.nn.Module()
        self.model.decoder = torch.nn.Module()
        self.model.decoder.router = torch.nn.Linear(1, 1, bias=False)
        self.model.encoder = torch.nn.Linear(1, 1, bias=False)
        self.model.decoder.router.weight.grad = torch.tensor([[12.]])
        self.model.encoder.weight.grad = torch.tensor([[5.]])
        self.optimizer = torch.optim.SGD([
            dict(params=list(self.model.decoder.parameters()), name='decoder'),
            dict(params=list(self.model.encoder.parameters()), name='encoder')], lr=.1)

    def test_snapshot_reads_norms_without_modifying_gradients(self) -> None:
        record = gradient_snapshot(self.model, self.optimizer.param_groups, 1.)
        self.assertEqual(record['global_norm'], 13.)
        self.assertEqual(record['router_norm'], 12.)
        self.assertEqual(record['nonrouter_norm'], 5.)
        self.assertAlmostEqual(record['router_squared_fraction'], 144 / 169)
        self.assertAlmostEqual(record['segmentation_gradient_ratio'], 5 / 13, places=6)
        self.assertEqual(float(self.model.decoder.router.weight.grad), 12.)
        self.assertEqual(float(self.model.encoder.weight.grad), 5.)
        original_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.)
        self.assertEqual(float(original_norm), record['global_norm'])
        self.assertAlmostEqual(float(self.model.encoder.weight.grad),
                               5 * record['clip_coefficient'], places=6)
        self.assertEqual(record['groups']['decoder']['clip_coefficient'],
                         record['groups']['encoder']['clip_coefficient'])

    def test_context_preserves_original_clip_and_observes_callsite(self) -> None:
        original = torch.nn.utils.clip_grad_norm_
        source = '''def step(model, optimizer):
    epoch, batch_index, global_step = 50, 3, 12
    return torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
'''
        namespace = {'torch': torch}
        exec(compile(source, 'train.py', 'exec'), namespace)
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / 'observed.jsonl'
            with observe_training_clips(destination):
                result = namespace['step'](self.model, self.optimizer)
            self.assertIs(torch.nn.utils.clip_grad_norm_, original)
            self.assertEqual(float(result), 13.)
            record = json.loads(destination.with_name('observed_rank0.jsonl').read_text())
            self.assertEqual(record['actual_clip_returned_norm'], 13.)
            self.assertEqual(record['epoch'], 50)
            self.assertAlmostEqual(float(self.model.encoder.weight.grad), 5 / 13, places=6)

    def test_context_restores_function_on_exception(self) -> None:
        original = torch.nn.utils.clip_grad_norm_
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(RuntimeError, 'fixture'):
                with observe_training_clips(Path(temporary) / 'out.jsonl'):
                    raise RuntimeError('fixture')
        self.assertIs(torch.nn.utils.clip_grad_norm_, original)


if __name__ == '__main__':
    unittest.main()
