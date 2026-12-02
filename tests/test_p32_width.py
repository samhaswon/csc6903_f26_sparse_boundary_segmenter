"""Matched P32 width, global connectivity, and strict checkpoint migration."""

from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from detail_initialization import load_detail_initialization
from model import HierarchicalDecoder, ModelConfig, SparseBoundarySegmenter


class P32WidthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls.previous_threads)

    def test_full_resolution_decoder_and_gradients(self) -> None:
        for width in (112, 256):
            decoder = HierarchicalDecoder(ModelConfig(p32_attention_dim=width))
            self.assertEqual(len(decoder.bottleneck_attention), 1)
            attention = decoder.bottleneck_attention[0].attn
            self.assertEqual((attention.channels, attention.heads, attention.window_size),
                             (width, 4, 0))
            self.assertIsNone(decoder.p256_context)
            self.assertFalse(any('p256_context' in key for key in decoder.state_dict()))
            if width == 112:
                self.assertIsInstance(decoder.p32_output_proj, nn.Identity)
            features = [torch.randn(1, channels, size, size) for channels, size in
                        zip((96, 192, 384, 768), (256, 128, 64, 32))]
            captured: dict[str, tuple[int, ...]] = {}

            def capture(module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
                captured['tokens'] = tuple(inputs[0].shape)

            hook = attention.qkv.register_forward_pre_hook(capture)
            head_inputs: list[tuple[int, ...]] = []
            head_hook = decoder.head32.register_forward_pre_hook(
                lambda module, inputs: head_inputs.append(tuple(inputs[0].shape)))
            side, coarse, router, finest, gates = decoder(features, 8)
            hook.remove()
            head_hook.remove()
            self.assertEqual(captured['tokens'], (1, 1024, width))
            self.assertEqual(head_inputs, [(1, 112, 32, 32)])
            self.assertEqual([tuple(item.shape) for item in side],
                             [(1, 1, size, size) for size in (32, 64, 128, 256)])
            self.assertEqual(tuple(finest.shape), (1, 112, 256, 256))
            self.assertEqual(tuple(router.shape), (1, 1, 32, 32))
            self.assertEqual(len(gates), 3)
            (sum(item.square().mean() for item in side) + router.square().mean()).backward()
            for name, parameter in decoder.named_parameters():
                if name.startswith(('seed_proj.', 'bottleneck_attention.', 'p32_output_proj.')):
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                    self.assertGreater(parameter.grad.abs().sum().item(), 0, name)

    def test_checkpoint_migration_and_unrelated_errors(self) -> None:
        config = ModelConfig(image_size=32, pretrained_encoder=False,
                             p32_attention_dim=112, p256_cross_attention=True)
        source = SparseBoundarySegmenter(config)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'weights.pt'
            state = source.state_dict()
            torch.save({'config': config, 'model': state}, path)
            for width in (112, 256):
                target = load_detail_initialization(path, p32_attention_dim=width,
                                                    p256_cross_attention=False)
                for key, value in target.state_dict().items():
                    if key.startswith(('decoder.seed_proj.', 'decoder.bottleneck_attention.',
                                       'decoder.p32_output_proj.')) and width == 256:
                        continue
                    torch.testing.assert_close(value, state[key], rtol=0, atol=0)
                self.assertTrue(target.initialization_report)
            broken = dict(state)
            del broken['decoder.head32.weight']
            torch.save({'config': config, 'model': broken}, path)
            with self.assertRaises(ValueError):
                load_detail_initialization(path, p32_attention_dim=256,
                                           p256_cross_attention=False)

            broken = {key: value for key, value in state.items()
                      if not key.startswith('decoder.p128_mixer.')}
            torch.save({'config': config, 'model': broken}, path)
            with self.assertRaises(ValueError):
                load_detail_initialization(path, p32_attention_dim=256,
                                           p256_cross_attention=False)

            broken = dict(state)
            broken['decoder.seed_proj.0.weight'] = torch.empty(1)
            torch.save({'config': config, 'model': broken}, path)
            with self.assertRaises(ValueError):
                load_detail_initialization(path, p32_attention_dim=256,
                                           p256_cross_attention=False)

    def test_dense_only_skips_refinement_and_round_trips(self) -> None:
        config = ModelConfig(image_size=32, pretrained_encoder=False)
        model = SparseBoundarySegmenter(config).eval()
        called: list[bool] = []
        hook = model.refiner.register_forward_pre_hook(lambda module, inputs: called.append(True))
        with torch.no_grad():
            output = model(torch.randn(1, 3, 32, 32), primary_tiles=0)
        hook.remove()
        self.assertFalse(called)
        self.assertEqual(output['selected_tile_indices'].shape, (1, 0))
        self.assertFalse(output['refined_mask'].any())
        expected = torch.nn.functional.interpolate(output['coarse_logits'], (32, 32),
                                                    mode='bilinear', align_corners=False)
        torch.testing.assert_close(output['logits'], expected, rtol=0, atol=0)
        restored = SparseBoundarySegmenter(config)
        restored.load_state_dict(model.state_dict(), strict=True)

    def test_legacy_config_retains_narrow_width(self) -> None:
        config = ModelConfig(image_size=32, pretrained_encoder=False,
                             p32_attention_dim=112, p256_cross_attention=True)
        original = SparseBoundarySegmenter(config)
        object.__delattr__(config, 'p32_attention_dim')
        object.__delattr__(config, 'p32_attention_checkpoint')
        restored = SparseBoundarySegmenter(config)
        self.assertEqual(restored.config.p32_attention_dim, 112)
        self.assertTrue(restored.config.p256_cross_attention)
        restored.load_state_dict(original.state_dict(), strict=True)


if __name__ == '__main__':
    unittest.main()
