import unittest

import torch

from model import ModelConfig, SparseBoundarySegmenter


class SemanticGateTest(unittest.TestCase):
    def test_gates_match_cascade_resolutions_and_receive_gradients(self) -> None:
        config = ModelConfig(
            image_size=32,
            pretrained_encoder=False,
        )
        model = SparseBoundarySegmenter(config)
        outputs = model(torch.randn(1, 3, 32, 32))

        side_logits = outputs["side_logits"]
        gates = outputs["semantic_gates"]
        self.assertIsInstance(side_logits, list)
        self.assertIsInstance(gates, list)
        self.assertEqual(len(gates), 3)
        for gate, logits in zip(gates, side_logits[1:], strict=True):
            self.assertEqual(gate.shape, (1, 1, *logits.shape[-2:]))
            self.assertTrue(torch.allclose(gate, torch.full_like(gate, torch.sigmoid(torch.tensor(2.0)))))

        logits = outputs["logits"]
        self.assertIsInstance(logits, torch.Tensor)
        logits.mean().backward()
        for gate_head in model.decoder.semantic_gates:
            self.assertIsNotNone(gate_head.weight.grad)
            self.assertTrue(torch.isfinite(gate_head.weight.grad).all())


if __name__ == "__main__":
    unittest.main()
