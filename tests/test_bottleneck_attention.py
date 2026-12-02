from __future__ import annotations

import unittest

import torch

from model import AttentionBlock, ModelConfig, SparseBoundarySegmenter, SpatialAttention


class BottleneckAttentionTest(unittest.TestCase):
    def test_full_attention_connects_distant_positions(self) -> None:
        attention = SpatialAttention(4, 1, window_size=0)
        with torch.no_grad():
            attention.qkv.weight.zero_()
            attention.qkv.bias.zero_()
            attention.qkv.weight[8:].copy_(torch.eye(4))
            attention.proj.weight.copy_(torch.eye(4))
            attention.proj.bias.zero_()
        image = torch.zeros(1, 4, 32, 32)
        image[:, :, -1, -1] = 1
        result = attention(image)
        self.assertTrue(torch.allclose(result[:, :, 0, 0], torch.full((1, 4), 1 / 1024)))

    def test_restored_block_receives_gradients(self) -> None:
        block = AttentionBlock(8, 4)
        image = torch.randn(1, 8, 4, 4, requires_grad=True)
        block(image).square().mean().backward()
        for parameter in block.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertGreater(float(block.attn.qkv.weight.grad.abs().sum()), 0)
        self.assertGreater(float(block.mlp[0].weight.grad.abs().sum()), 0)

    def test_legacy_config_keeps_strict_checkpoint_compatibility(self) -> None:
        legacy_config = ModelConfig(image_size=32, pretrained_encoder=False)
        object.__delattr__(legacy_config, "bottleneck_attention_blocks")
        legacy_model = SparseBoundarySegmenter(legacy_config)
        self.assertEqual(legacy_model.config.bottleneck_attention_blocks, 0)
        self.assertEqual(len(legacy_model.decoder.bottleneck_attention), 0)
        restored = SparseBoundarySegmenter(legacy_config)
        restored.load_state_dict(legacy_model.state_dict(), strict=True)

    def test_new_config_enables_attention_before_head32(self) -> None:
        model = SparseBoundarySegmenter(ModelConfig(
            image_size=32, pretrained_encoder=False, p32_attention_dim=112))
        self.assertEqual(len(model.decoder.bottleneck_attention), 1)
        captured: dict[str, torch.Tensor] = {}

        def capture_attention(
            module: torch.nn.Module,
            inputs: tuple[torch.Tensor, ...],
            output: torch.Tensor,
        ) -> None:
            captured["attention"] = output.detach()

        def capture_head(module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            captured["head_input"] = inputs[0].detach()

        attention_hook = model.decoder.bottleneck_attention.register_forward_hook(capture_attention)
        head_hook = model.decoder.head32.register_forward_pre_hook(capture_head)
        model(torch.randn(1, 3, 32, 32))
        attention_hook.remove()
        head_hook.remove()
        self.assertTrue(torch.equal(captured["attention"], captured["head_input"]))


if __name__ == "__main__":
    unittest.main()
