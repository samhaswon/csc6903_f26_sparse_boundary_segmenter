import gc
import tempfile
import unittest
from pathlib import Path

import torch

from efficientvit_encoder import EfficientViTB2Encoder, unwrap_state_dict
from model import EncoderArchitecture, ModelConfig, SparseBoundarySegmenter


class EfficientViTEncoderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(4)

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls.previous_threads)

    def config(self, size: int = 64) -> ModelConfig:
        return ModelConfig(
            image_size=size, encoder_architecture=EncoderArchitecture.EFFICIENTVIT_B2
        )

    def test_native_shapes_and_full_resolution_backward(self) -> None:
        model = SparseBoundarySegmenter(self.config(1024)).eval()
        self.assertEqual(model.encoder.load_report["loaded_parameters"], 14977008)
        self.assertEqual(len(model.encoder.load_report["ignored_head_keys"]), 74)
        image = torch.randn(1, 3, 1024, 1024)
        with torch.no_grad():
            native = model.encoder.backbone(image)
            for index, channels in enumerate((48, 96, 192, 384), 1):
                side = 1024 // (2 ** (index + 1))
                self.assertEqual(native[f"stage{index}"].shape, (1, channels, side, side))
            adapted = model.encoder(image)
            for feature, channels, side in zip(
                adapted, (96, 192, 384, 768), (256, 128, 64, 32), strict=True
            ):
                self.assertEqual(feature.shape, (1, channels, side, side))
        del native, adapted
        outputs = model(image)
        self.assertEqual(outputs["logits"].shape, (1, 1, 1024, 1024))
        self.assertEqual(outputs["coarse_logits"].shape, (1, 1, 256, 256))
        self.assertEqual(outputs["router_logits"].shape, (1, 1, 32, 32))
        self.assertEqual(outputs["selected_tile_indices"].numel(), 192)
        for value in outputs.values():
            tensors = value if isinstance(value, list) else [value]
            for tensor in tensors:
                if isinstance(tensor, torch.Tensor):
                    self.assertTrue(torch.isfinite(tensor).all())
        self.assertEqual([tuple(item.shape[-2:]) for item in outputs["side_logits"]],
                         [(32, 32), (64, 64), (128, 128), (256, 256)])
        self.assertEqual([tuple(item.shape[-2:]) for item in outputs["semantic_gates"]],
                         [(64, 64), (128, 128), (256, 256)])
        loss = outputs["logits"].square().mean()
        loss += sum(item.square().mean() for item in outputs["side_logits"])
        loss.backward()
        for name, parameter in model.encoder.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        for adapter in model.encoder.adapters:
            self.assertGreater(adapter.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.encoder.backbone.input_stem.op_list[0].conv.weight.grad
                           .abs().sum().item(), 0)
        del model, outputs, loss
        gc.collect()

    def test_checkpoint_round_trip_and_architecture_guard(self) -> None:
        model = SparseBoundarySegmenter(self.config()).eval()
        image = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            expected = model(image)["logits"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save({"config": model.config, "model": model.state_dict()}, path)
            checkpoint = torch.load(path, weights_only=False)
            restored = SparseBoundarySegmenter(checkpoint["config"], load_pretrained_encoder=False)
            restored.load_state_dict(checkpoint["model"], strict=True)
            restored.eval()
            with torch.no_grad():
                torch.testing.assert_close(restored(image)["logits"], expected, rtol=0, atol=0)
            self.assertEqual(restored.config.pretrained_weights_sha256,
                             model.encoder.pretrained_sha256)
            wrong = SparseBoundarySegmenter(ModelConfig(pretrained_encoder=False))
            with self.assertRaises(RuntimeError):
                wrong.load_state_dict(checkpoint["model"], strict=True)

    def test_nested_prefixes_strict_failures_and_stage_freezing(self) -> None:
        encoder = EfficientViTB2Encoder(self.config())
        state = encoder.backbone.state_dict()
        wrapped = {"model": {"state_dict": {f"module.encoder.backbone.{key}": value
                                          for key, value in state.items()}}}
        self.assertEqual(len(unwrap_state_dict(wrapped)), len(state))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.pt"
            torch.save(wrapped, path)
            encoder._load_pretrained(path)
            broken = dict(state)
            key = next(iter(broken))
            broken[key] = broken[key][:1]
            broken.pop("input_stem.op_list.0.norm.bias")
            broken["unknown.weight"] = torch.ones(1)
            torch.save(broken, path)
            with self.assertRaisesRegex(RuntimeError, "shape_mismatched"):
                encoder._load_pretrained(path)
            self.assertTrue(encoder.load_report["missing"])
            self.assertTrue(encoder.load_report["unexpected"])
        encoder.set_trainable_stages((3,))
        encoder.train()
        self.assertFalse(encoder.backbone.input_stem.training)
        self.assertFalse(encoder.backbone.stages[0].training)
        self.assertTrue(encoder.backbone.stages[3].training)
        self.assertTrue(all(parameter.requires_grad for parameter in encoder.adapters.parameters()))

    def test_training_schedule_backward(self) -> None:
        model = SparseBoundarySegmenter(self.config())
        model.encoder.set_trainable_stages((2, 3))
        model.train()
        outputs = model(torch.randn(2, 3, 64, 64))
        outputs["logits"].square().mean().backward()
        self.assertTrue(all(parameter.grad is None
                            for parameter in model.encoder.backbone.input_stem.parameters()))
        for index in (2, 3):
            gradients = [parameter.grad for parameter in
                         model.encoder.backbone.stages[index].parameters()]
            self.assertTrue(all(gradient is not None for gradient in gradients))
            self.assertGreater(sum(gradient.abs().sum().item() for gradient in gradients), 0)
        self.assertTrue(all(parameter.grad is not None
                            for parameter in model.encoder.adapters.parameters()))

    def test_legacy_swin_config_and_pretrained_forward(self) -> None:
        config = ModelConfig(image_size=64)
        fields = ("encoder_architecture", "pretrained_weights_source", "pretrained_weights_sha256")
        for field in fields:
            config.__dict__.pop(field)
        model = SparseBoundarySegmenter(config).eval()
        self.assertGreater(model.encoder.load_diagnostics[0], 0)
        image = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            expected = model(image)["logits"]
            self.assertEqual(expected.shape, (1, 1, 64, 64))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.pt"
            torch.save({"config": config, "model": model.state_dict()}, path)
            from evaluate import load_checkpoint_model

            restored = load_checkpoint_model(path).eval()
            with torch.no_grad():
                torch.testing.assert_close(restored(image)["logits"], expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
