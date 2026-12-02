"""Encoder unfreezing and compiled autograd transition regressions."""

from contextlib import nullcontext
import unittest
from unittest.mock import patch

import torch
from torch import nn

from model import ModelConfig, SwinV2TinyEncoder
import train


class TinyEncoder(SwinV2TinyEncoder):
    """Keep Swin's eight feature groups and production trainability setter."""

    def __init__(self) -> None:
        nn.Module.__init__(self)
        self.features = nn.Sequential(*(nn.Linear(4, 4) for _ in range(8)))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.features(inputs)


class TinySegmenter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = TinyEncoder()
        self.decoder = nn.Linear(4, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(inputs))


class EncoderScheduleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls.previous_threads)

    def test_schedule_boundaries_and_resume_epochs(self) -> None:
        expected = {0: (), 4: (), 5: (3,), 14: (3,), 15: (2, 3),
                    29: (2, 3), 30: (0, 1, 2, 3), 99: (0, 1, 2, 3)}
        for epoch, stages in expected.items():
            self.assertEqual(train.encoder_stages_for_epoch(epoch), stages)
            encoder = TinyEncoder()
            encoder.set_trainable_stages(train.encoder_stages_for_epoch(epoch))
            enabled = set(range(8)) if len(stages) == 4 else {2 * index + 1 for index in stages}
            for index, group in enumerate(encoder.features):
                self.assertTrue(all(parameter.requires_grad == (index in enabled)
                                    for parameter in group.parameters()))
        with patch.object(train, 'UNFREEZE_ALL', 40):
            self.assertEqual(train.encoder_stages_for_epoch(39), (2, 3))
            self.assertEqual(train.encoder_stages_for_epoch(40), (0, 1, 2, 3))

    def test_real_swin_full_unfreeze_includes_embedding_and_mergers(self) -> None:
        encoder = SwinV2TinyEncoder(ModelConfig(pretrained_encoder=False), False)
        for stages in ((), (3,), (2, 3), (0, 1, 2, 3), ()):
            encoder.set_trainable_stages(stages)
            enabled = set(range(8)) if len(stages) == 4 else {2 * index + 1 for index in stages}
            for index, group in enumerate(encoder.features):
                self.assertTrue(all(parameter.requires_grad == (index in enabled)
                                    for parameter in group.parameters()))
        with self.assertRaises(ValueError):
            encoder.set_trainable_stages((4,))

    def test_eager_helper_preserves_model_without_reset(self) -> None:
        model = TinySegmenter()
        with patch('train.torch.compiler.reset') as reset:
            self.assertIs(train.compile_training_model(model, False), model)
            reset.assert_not_called()

    def check_gradient_transitions(self, device: str, compiled: bool) -> None:
        """Check gradients and real optimizer updates at every schedule transition.

        :param device: CPU or CUDA execution device.
        :param compiled: Whether to use the production compilation helper.
        """
        torch.manual_seed(17)
        model = TinySegmenter().to(device).train()
        model.encoder.set_trainable_stages(())
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
        optimizer_identity = id(optimizer)
        image = torch.randn(4, 4, device=device, dtype=torch.float32)
        original_compile = torch.compile
        compile_context = (
            patch('train.torch.compile',
                  side_effect=lambda module: original_compile(module, backend='aot_eager'))
            if compiled and device == 'cpu' else nullcontext())
        with compile_context:
            for step, epoch in enumerate((0, 5, 15, 30), start=1):
                stages = train.encoder_stages_for_epoch(epoch)
                model.encoder.set_trainable_stages(stages)
                runner = train.compile_training_model(model, compiled)
                optimizer.zero_grad(set_to_none=True)
                before = {name: parameter.detach().clone()
                          for name, parameter in model.named_parameters()}
                with torch.autocast(device, enabled=False):
                    output = runner(image)
                    self.assertEqual(output.dtype, torch.float32)
                    output.square().mean().backward()
                optimizer.step()
                if device == 'cuda':
                    torch.cuda.synchronize()
                for name, parameter in model.named_parameters():
                    changed = not torch.equal(parameter.detach(), before[name])
                    self.assertEqual(changed, parameter.requires_grad, name)
                    if parameter.requires_grad:
                        self.assertIsNotNone(parameter.grad, name)
                        self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                        self.assertGreater(parameter.grad.abs().sum().item(), 0, name)
                    else:
                        self.assertIsNone(parameter.grad, name)
                self.assertEqual(id(optimizer), optimizer_identity)
                self.assertEqual(int(optimizer.state[model.decoder.weight]['step']), step)
        if compiled:
            torch.compiler.reset()

    def test_eager_updates_at_all_transitions(self) -> None:
        self.check_gradient_transitions('cpu', False)

    def test_compiled_cpu_updates_at_all_transitions(self) -> None:
        self.check_gradient_transitions('cpu', True)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is unavailable')
    def test_compiled_cuda_inductor_updates_without_amp(self) -> None:
        previous_matmul = torch.backends.cuda.matmul.allow_tf32
        previous_cudnn = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            self.check_gradient_transitions('cuda', True)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous_matmul
            torch.backends.cudnn.allow_tf32 = previous_cudnn


if __name__ == '__main__':
    unittest.main()
