"""Global context identity, gradients, chunk fallback and checkpoint contracts."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from detail_initialization import load_detail_initialization
from joint_refinement import JointRefinementConfig
from losses import FinalPredictionLoss, RefinementFocusedLoss
from routing_supervision import RoutingSupervisionConfig
import train
from model import ModelConfig, P256GlobalContext, SparseBoundarySegmenter
from tests.test_utility_routing import TinyEncoder


class GlobalContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls.previous_threads)

    def test_identity_gradient_warmup_and_math_chunks(self) -> None:
        torch.manual_seed(31)
        block = P256GlobalContext(8, dim=8, context_size=3, chunk_size=13)
        features = torch.randn(2, 8, 9, 11, requires_grad=True)
        context = torch.randn(2, 8, 5, 6, requires_grad=True)
        optimizer = torch.optim.SGD(block.parameters(), lr=0.1)
        with sdpa_kernel(SDPBackend.MATH):
            torch.testing.assert_close(block(features, context), features, rtol=0, atol=0)
            for warmed in (False, True):
                optimizer.zero_grad(set_to_none=True)
                context.grad = None
                block(features, context).square().mean().backward()
                for name, parameter in block.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                    if warmed or name.startswith('project.'):
                        self.assertGreater(parameter.grad.abs().sum().item(), 0, name)
                    else:
                        self.assertEqual(parameter.grad.abs().sum().item(), 0, name)
                self.assertEqual(context.grad.abs().sum().item() > 0, warmed)
                optimizer.step()
            block.eval()
            chunked = block(features, context)
            block.chunk_size = 1000
            torch.testing.assert_close(block(features, context), chunked)
            indices = torch.tensor([0, 25, 98])
            diagnostic = block.attention_diagnostic(features, context, indices)
            self.assertEqual(diagnostic.shape, (2, 2, 3, 3, 3))
            torch.testing.assert_close(diagnostic.flatten(-2).sum(-1), torch.ones(2, 2, 3))
            changed = block(features, context + torch.randn_like(context))
            self.assertGreater((changed - chunked).abs().max().item(), 0)

    def test_upgrade_identity_full_backward_and_roundtrip(self) -> None:
        config = ModelConfig(image_size=128, encoder_dims=(8, 8, 8, 8), decoder_dim=8,
                             semantic_refine_dim=2, context_refine_dim=2, refine_dim=4,
                             refine_blocks=2, pretrained_encoder=False)
        with patch('model.SwinV2TinyEncoder', TinyEncoder), TemporaryDirectory() as root:
            baseline = SparseBoundarySegmenter(config).eval()
            path = Path(root) / 'model.pt'
            torch.save({'config': config, 'model': baseline.state_dict()}, path)
            upgraded = load_detail_initialization(path, p256_cross_attention=True).eval()
            for name, value in baseline.state_dict().items():
                torch.testing.assert_close(upgraded.state_dict()[name], value, rtol=0, atol=0)
            disabled = load_detail_initialization(path, p256_cross_attention=False).eval()
            image = torch.randn(2, 3, 128, 128)
            with torch.no_grad():
                expected = baseline(image, primary_tiles=4)
                for model in (upgraded, disabled):
                    actual = model(image, primary_tiles=4)
                    for key in ('logits', 'coarse_logits', 'router_logits',
                                'selected_tile_indices'):
                        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
            captured: dict[str, torch.Tensor] = {}

            def remember(module, inputs, result):
                captured['context'] = result

            def check_context(module, inputs):
                self.assertIs(inputs[1], captured['context'])
                captured['corrected'] = inputs[0]

            def remember_output(module, inputs, result):
                captured['output'] = result

            def check_head(module, inputs):
                self.assertIs(inputs[0], captured['output'])

            hooks = [upgraded.decoder.p128_mixer.register_forward_hook(remember),
                     upgraded.decoder.p256_context.register_forward_pre_hook(check_context),
                     upgraded.decoder.p256_context.register_forward_hook(remember_output),
                     upgraded.decoder.semantic_gates[2].register_forward_pre_hook(check_head),
                     upgraded.decoder.delta_heads[2].register_forward_pre_hook(check_head)]
            with torch.no_grad():
                upgraded.decoder(upgraded.encoder(image), 8)
            for hook in hooks:
                hook.remove()
            upgraded.train()
            optimizer = torch.optim.SGD(upgraded.parameters(), lr=0.01)
            for _ in range(2):
                optimizer.zero_grad(set_to_none=True)
                outputs = upgraded(image, primary_tiles=4, auxiliary_tiles=4,
                                   auxiliary_chunk_size=2)
                loss, _ = train.compute_loss(
                    outputs, (image[:, :1] > 0).float(), 32,
                    FinalPredictionLoss(1.0, 0.5, 0.25),
                    RefinementFocusedLoss(1.0, 0.5, 4, 8), 25,
                    RoutingSupervisionConfig(),
                    JointRefinementConfig(4, 4, auxiliary_chunk_size=2))
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                optimizer.step()
            self.assertGreater(upgraded.decoder.p256_context.key_value.weight.grad.abs().sum(), 0)
            torch.save({'config': upgraded.config, 'model': upgraded.state_dict()}, path)
            restored = load_detail_initialization(path)
            restored.load_state_dict(upgraded.state_dict(), strict=True)
            for name, value in restored.state_dict().items():
                torch.testing.assert_close(value, upgraded.state_dict()[name], rtol=0, atol=0)
            self.assertIsNone(load_detail_initialization(
                path, p256_cross_attention=False).decoder.p256_context)
            state = upgraded.state_dict()
            state.pop('decoder.p256_context.key_value.bias')
            torch.save({'config': upgraded.config, 'model': state}, path)
            with self.assertRaisesRegex(ValueError, 'incomplete P256'):
                load_detail_initialization(path)


if __name__ == '__main__':
    unittest.main()
