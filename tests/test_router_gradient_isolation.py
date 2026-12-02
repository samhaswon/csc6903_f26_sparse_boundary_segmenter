"""Verify component-specific router isolation without changing training predictions."""
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

import train
from evaluate import load_checkpoint_model
from losses import FinalPredictionLoss, RefinementFocusedLoss, make_route_target
from model import ModelConfig, SparseBoundarySegmenter
from routing_supervision import candidate_supervision
from tests.test_utility_routing import TinyEncoder, predictions


class RouterGradientIsolationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls.previous_threads)

    def setUp(self) -> None:
        torch.manual_seed(87)
        config = ModelConfig(image_size=128, encoder_dims=(8, 8, 8, 8), decoder_dim=8,
                             detail_dim=2, semantic_refine_dim=2, context_refine_dim=2,
                             refine_dim=4, refine_blocks=2, pretrained_encoder=False)
        with patch('model.SwinV2TinyEncoder', TinyEncoder):
            self.model = SparseBoundarySegmenter(config).train()
        self.image = torch.randn(1, 3, 128, 128)
        self.mask = (torch.rand(1, 1, 128, 128) > .5).float()
        self.final_loss = FinalPredictionLoss(1., .5, .25)
        self.local_loss = RefinementFocusedLoss(1., .5, 4, 8)

    def test_modes_preserve_forward_head_and_segmentation_gradients(self) -> None:
        reference = None
        baseline_gradients = {}
        for mode in ('full', 'utility_detached', 'all_detached'):
            with self.subTest(mode=mode):
                taps = []
                handle = self.model.decoder.stages[2].register_forward_hook(
                    lambda module, args, output: taps.append(output))
                torch.manual_seed(137)
                outputs = self.model(self.image, primary_tiles=4, auxiliary_tiles=4,
                                     router_gradient_mode=mode)
                rng_after = torch.get_rng_state().clone()
                handle.remove()
                self.assertEqual(len(taps), 1)
                if reference is None:
                    reference = (outputs, rng_after)
                else:
                    torch.testing.assert_close(
                        {key: outputs[key] for key in reference[0]}, reference[0], rtol=0, atol=0)
                    self.assertTrue(torch.equal(rng_after, reference[1]))
                for key in ('utility_router_logits', 'boundary_router_logits'):
                    if key in outputs:
                        torch.testing.assert_close(outputs[key], outputs['router_logits'],
                                                   rtol=0, atol=0)

                # Known fixed/broken/neutral labels keep utility gradients nonzero.
                fixture, target = predictions()
                fixture['router_logits'] = outputs['router_logits']
                for key in ('utility_router_logits', 'boundary_router_logits'):
                    if key in outputs:
                        fixture[key] = outputs[key]
                boundary = F.binary_cross_entropy_with_logits(
                    fixture.get('boundary_router_logits', fixture['router_logits']),
                    make_route_target(target, 4).float(), pos_weight=torch.tensor(4.))
                utility, _ = candidate_supervision(fixture, target, 4, enabled=True)
                total, metrics = train.compute_loss(
                    fixture, target, 4, self.final_loss, self.local_loss, epoch=53)
                self.assertEqual(metrics['routing_utility_weight'], .8)
                shared_parameter = self.model.decoder.stages[2].fuse[0].weight
                head_parameters = tuple(self.model.decoder.router.parameters())
                targets = (taps[0], shared_parameter, *head_parameters)
                for name, loss in (('boundary', boundary), ('utility', utility), ('total', total)):
                    gradients = torch.autograd.grad(loss, targets, retain_graph=True,
                                                    allow_unused=True)
                    isolated = (mode == 'all_detached'
                                or (mode == 'utility_detached' and name == 'utility'))
                    if name == 'total':
                        isolated = mode == 'all_detached'
                    for gradient in gradients[:2]:
                        if isolated:
                            self.assertTrue(gradient is None or not gradient.any())
                        else:
                            self.assertIsNotNone(gradient)
                            self.assertGreater(float(gradient.abs().sum()), 0)
                    self.assertGreater(sum(float(g.abs().sum()) for g in gradients[2:]), 0)
                    if mode == 'full':
                        baseline_gradients[name] = gradients
                    else:
                        for actual, expected in zip(gradients[2:], baseline_gradients[name][2:]):
                            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
                        if not isolated and name == 'boundary':
                            for actual, expected in zip(gradients[:2],
                                                        baseline_gradients[name][:2]):
                                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    if name == 'total' and mode == 'utility_detached':
                        for actual, expected in zip(gradients[:2],
                                                    baseline_gradients['boundary'][:2]):
                            torch.testing.assert_close(actual, .25 * .2 * expected,
                                                       rtol=1e-5, atol=1e-7)
                    if name == 'total' and mode == 'full':
                        for actual, first, second in zip(gradients,
                                baseline_gradients['boundary'], baseline_gradients['utility']):
                            torch.testing.assert_close(actual, .25 * (.2 * first + .8 * second),
                                                       rtol=1e-5, atol=1e-7)
                segmentation = self.final_loss(outputs['logits'], self.mask)[0]
                segmentation = segmentation + .5 * self.local_loss(
                    outputs['logits'], self.mask, outputs['coarse_logits'],
                    outputs['refined_mask'])[0]
                segmentation_gradients = torch.autograd.grad(
                    segmentation, (taps[0], shared_parameter), retain_graph=True)
                if mode == 'full':
                    baseline_gradients['segmentation'] = segmentation_gradients
                else:
                    for actual, expected in zip(segmentation_gradients,
                                                baseline_gradients['segmentation']):
                        self.assertGreater(float(actual.abs().sum()), 0)
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertTrue(all(parameter.grad is None for parameter in self.model.parameters()))

    def test_default_full_inference_and_invalid_modes(self) -> None:
        with torch.no_grad():
            reference = self.model(self.image)
            for mode in ('full', 'utility_detached', 'all_detached'):
                actual = self.model(self.image, router_gradient_mode=mode)
                self.assertEqual(set(reference), set(actual))
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, 'router gradient mode'):
            self.model(self.image, router_gradient_mode='typo')

    def test_compiled_isolation_preserves_parameter_schema(self) -> None:
        schema = tuple(self.model.state_dict())
        compiled = torch.compile(self.model, backend='eager', fullgraph=True)
        try:
            for mode in ('full', 'utility_detached', 'all_detached'):
                expected = self.model(self.image, primary_tiles=4, router_gradient_mode=mode)
                actual = compiled(self.image, primary_tiles=4, router_gradient_mode=mode)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertEqual(tuple(self.model.state_dict()), schema)
        finally:
            torch.compiler.reset()

    def test_checkpoint_metadata_does_not_change_inference_or_weights(self) -> None:
        self.model.eval()
        saved = dict(config=self.model.config, model=self.model.state_dict(), epoch=53,
                     router_gradient_mode='utility_detached')
        with patch('model.SwinV2TinyEncoder', TinyEncoder), \
                patch('evaluate.torch.load', return_value=saved):
            loaded = load_checkpoint_model(Path('unused.pt')).eval()
        torch.testing.assert_close(loaded.state_dict(), self.model.state_dict(), rtol=0, atol=0)
        with torch.no_grad():
            torch.testing.assert_close(loaded(self.image), self.model(self.image), rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
