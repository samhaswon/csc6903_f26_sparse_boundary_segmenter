"""Regression checks for clipping ownership and production optimizer boundaries."""

from __future__ import annotations

import ast
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from analysis.global_clip_audit import gradient_snapshot, observe_training_clips
from gradient_clipping import clip_model_gradients, clipping_parameter_groups
import train
import train_ddp
from tests import test_router_gradient_isolation as isolation


class ClipFixture(nn.Module):
    """Linear fixture with explicit router ownership and a misleading non-router name."""

    def __init__(self) -> None:
        super().__init__()
        self.decoder = nn.Module()
        self.decoder.router = nn.Linear(1, 1, bias=False)
        self.encoder_router_name = nn.Linear(1, 1, bias=False)

    def forward(self, image: torch.Tensor, **kwargs: object) -> torch.Tensor:
        return self.encoder_router_name(image) + 10 * self.decoder.router(image)


def production_batch_loop(distributed: bool) -> object:
    """Extract the actual batch loop through its optimizer step, omitting progress UI.

    :param distributed: Select the DDP entry point.
    :return: Executable production loop for CPU fixtures without data or CUDA setup.
    """
    path = Path(train_ddp.__file__ if distributed else train.__file__)
    tree = ast.parse(path.read_text())
    loop = next(node for node in ast.walk(tree) if isinstance(node, ast.For)
                and isinstance(node.target, ast.Tuple)
                and isinstance(node.target.elts[0], ast.Name)
                and node.target.elts[0].id == 'batch_index')
    step_index = next(index for index, node in enumerate(loop.body)
                      if isinstance(node, ast.If) and isinstance(node.test, ast.Name)
                      and node.test.id == 'should_step')
    loop.body = loop.body[:step_index + 1]
    return compile(ast.Module(body=[loop], type_ignores=[]), str(path), 'exec')


def run_fixture_loop(model: nn.Module, mode: str, distributed: bool,
                     rank: int = 0) -> list[tuple]:
    """Exercise production accumulation, clipping, stepping, and zeroing on CPU.

    :param model: Plain, compiled, or DDP-wrapped linear fixture.
    :param mode: Clipping mode under test.
    :param distributed: Use the DDP loop with a final partial accumulation group.
    :param rank: Input offset for synchronization checks.
    :return: Ordered clipping/step/zeroing events and measured gradients.
    """
    underlying = model.module if distributed else train_ddp.unwrap_compiled(model)
    optimizer = torch.optim.SGD(underlying.parameters(), lr=.01)
    events: list[tuple] = []

    def clip(actual_model: nn.Module, max_norm: float, actual_mode: str) -> None:
        assert actual_model is underlying
        before = gradient_snapshot(actual_model, optimizer.param_groups, max_norm)
        clip_model_gradients(actual_model, max_norm, actual_mode)
        after = gradient_snapshot(actual_model, optimizer.param_groups, max_norm)
        events.append(('clip', before, after))

    def loss(outputs: torch.Tensor, *args: object) -> tuple[torch.Tensor, dict]:
        return outputs.sum(), {}

    batches = [(torch.full((1, 1), float(rank + 1)), torch.zeros(1, 1)) for _ in range(3)]
    namespace = dict(vars(train_ddp if distributed else train))
    namespace.update(
        model=underlying if distributed else model, training_model=model,
        optimizer=optimizer, progress=batches, train_loader=batches,
        device=torch.device('cpu'), config=SimpleNamespace(output_tile_size=1),
        joint_settings=SimpleNamespace(forward_kwargs=lambda: {}),
        final_prediction_loss=None, refinement_focused_loss=None,
        final_loss=None, refinement_loss=None, routing_settings=None,
        epoch=0, global_step=0, epoch_batches=0, epoch_metric_sums={}, rank=rank,
        USE_AMP=False, GRAD_ACCUM_STEPS=2, GRAD_CLIP_MODE=mode,
        compute_loss=loss, clip_model_gradients=clip,
    )
    original_step, original_zero = optimizer.step, optimizer.zero_grad

    def step() -> None:
        events.append(('step',))
        original_step()

    def zero_grad(**kwargs: object) -> None:
        events.append(('zero',))
        original_zero(**kwargs)

    with patch.object(train, 'GRAD_ACCUM_STEPS', 2), \
            patch.object(train, 'GRAD_CLIP_MODE', mode), \
            patch.object(train, 'compute_loss', loss), \
            patch.object(train, 'clip_model_gradients', clip), \
            patch.object(optimizer, 'step', step), \
            patch.object(optimizer, 'zero_grad', zero_grad):
        exec(production_batch_loop(distributed), namespace)
    return events


def ddp_worker(rank: int, init_file: str) -> None:
    """Check both clipping modes on two real synchronized Gloo ranks.

    :param rank: Worker rank.
    :param init_file: Rendezvous path.
    """
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=f'file://{init_file}', rank=rank,
                            world_size=2, timeout=timedelta(seconds=45))
    try:
        for mode in ('global', 'separate_router'):
            model = DDP(ClipFixture())
            with patch.object(model, 'no_sync', wraps=model.no_sync) as no_sync:
                events = run_fixture_loop(model, mode, True, rank)
                assert no_sync.call_count == 1
            assert [event[0] for event in events] == ['clip', 'step', 'zero'] * 2
            for event, expected_norm in zip(events[::3], (1.5, .75)):
                before, after = event[1:]
                assert abs(before['nonrouter_norm'] - expected_norm) < 1e-6
                assert abs(before['router_norm'] - 10 * expected_norm) < 1e-6
                if mode == 'separate_router':
                    assert abs(after['router_norm'] - 1.) < 1e-5
                    assert abs(after['nonrouter_norm'] - min(expected_norm, 1.)) < 1e-5
                else:
                    assert abs(after['global_norm'] - 1.) < 1e-5
            for parameter in model.parameters():
                gathered = [torch.empty_like(parameter) for _ in range(2)]
                dist.all_gather(gathered, parameter.detach())
                torch.testing.assert_close(gathered[0], gathered[1], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


class GradientClippingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls.previous_threads)

    def test_partition_uses_ownership_and_covers_real_model(self) -> None:
        fixture = isolation.RouterGradientIsolationTests()
        fixture.setUp()
        model = fixture.model
        for frozen in (True, False):
            model.encoder.requires_grad_(not frozen)
            router, nonrouter = clipping_parameter_groups(model)
            router_ids, other_ids = set(map(id, router)), set(map(id, nonrouter))
            self.assertFalse(router_ids & other_ids)
            self.assertEqual(len(router) + len(nonrouter), len(router_ids | other_ids))
            self.assertEqual(router_ids | other_ids,
                             {id(p) for p in model.parameters() if p.requires_grad})
            self.assertEqual(router_ids, {id(p) for p in model.decoder.router.parameters()})
        misleading = ClipFixture()
        router, nonrouter = clipping_parameter_groups(misleading)
        self.assertEqual(list(map(id, router)), [id(misleading.decoder.router.weight)])
        self.assertEqual(list(map(id, nonrouter)), [id(misleading.encoder_router_name.weight)])

    def test_global_is_bitwise_identical_to_original(self) -> None:
        model = ClipFixture()
        model.decoder.router.weight.grad = torch.tensor([[12.]])
        model.encoder_router_name.weight.grad = torch.tensor([[5.]])
        model.encoder_router_name.requires_grad_(False)
        reference = deepcopy(model)
        for actual, expected in zip(model.parameters(), reference.parameters()):
            expected.grad = actual.grad.clone()
        torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.)
        clip_model_gradients(model, 1., 'global')
        for actual, expected in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(actual.grad, expected.grad, rtol=0, atol=0)

    def test_separate_caps_and_router_cannot_suppress_other_gradients(self) -> None:
        model = ClipFixture()
        for threshold in (1., .25):
            reference = None
            for router_norm in (12., 1e8):
                model.decoder.router.weight.grad = torch.tensor([[router_norm]])
                model.encoder_router_name.weight.grad = torch.tensor([[5.]])
                before = gradient_snapshot(model, [], threshold)
                clip_model_gradients(model, threshold, 'separate_router')
                after = gradient_snapshot(model, [], threshold)
                self.assertLessEqual(after['router_norm'], threshold)
                self.assertLessEqual(after['nonrouter_norm'], threshold)
                self.assertAlmostEqual(after['router_norm'], threshold, places=6)
                self.assertAlmostEqual(after['nonrouter_norm'], threshold, places=6)
                self.assertAlmostEqual(after['nonrouter_norm'] / before['nonrouter_norm'],
                                       before['nonrouter_clip_coefficient'], places=7)
                if reference is not None:
                    torch.testing.assert_close(model.encoder_router_name.weight.grad,
                                               reference, rtol=0, atol=0)
                reference = model.encoder_router_name.weight.grad.clone()

    def test_frozen_missing_gradients_and_empty_groups(self) -> None:
        for mode in ('global', 'separate_router'):
            model = ClipFixture()
            clip_model_gradients(model, 1., mode)
            self.assertTrue(all(p.grad is None for p in model.parameters()))
        model.encoder_router_name.requires_grad_(False)
        model.encoder_router_name.weight.grad = torch.tensor([[100.]])
        model.decoder.router.weight.grad = torch.tensor([[12.]])
        clip_model_gradients(model, 1., 'separate_router')
        self.assertEqual(float(model.encoder_router_name.weight.grad), 100.)
        model.requires_grad_(False)
        self.assertEqual(clipping_parameter_groups(model), ([], []))
        clip_model_gradients(model, 1., 'separate_router')
        model.requires_grad_(True)
        clip_model_gradients(model, 1., 'separate_router')
        self.assertLessEqual(float(model.encoder_router_name.weight.grad), 1.)
        model.decoder.router.weight.grad = None
        model.encoder_router_name.weight.grad = torch.tensor([[100.]])
        clip_model_gradients(model, 1., 'separate_router')
        self.assertIsNone(model.decoder.router.weight.grad)
        self.assertLessEqual(float(model.encoder_router_name.weight.grad), 1.)
        with self.assertRaisesRegex(ValueError, 'clipping mode'):
            clip_model_gradients(model, 1., 'typo')

    def test_single_gpu_production_accumulation_boundary_and_compiled_ownership(self) -> None:
        for mode in ('global', 'separate_router'):
            for compiled in (False, True):
                model = ClipFixture()
                if compiled:
                    model = torch.compile(model, backend='eager')
                events = run_fixture_loop(model, mode, False)
                self.assertEqual([event[0] for event in events], ['clip', 'step', 'zero'])
                self.assertEqual(events[0][1]['nonrouter_norm'], 1.)
                self.assertEqual(events[0][1]['router_norm'], 10.)
                self.assertEqual(float(model.encoder_router_name.weight.grad), .5)
        torch.compiler.reset()

    def test_ddp_production_accumulation_and_synchronized_clipping(self) -> None:
        with TemporaryDirectory() as temporary:
            mp.spawn(ddp_worker, args=(str(Path(temporary) / 'rendezvous'),),
                     nprocs=2, join=True)

    def test_modes_preserve_real_forward_and_loss(self) -> None:
        fixture = isolation.RouterGradientIsolationTests()
        fixture.setUp()
        model = fixture.model
        torch.manual_seed(17)
        expected = model(fixture.image, primary_tiles=4, auxiliary_tiles=4,
                         router_gradient_mode=train.ROUTER_GRADIENT_MODE)
        tile_size = model.config.output_tile_size
        loss, metrics = train.compute_loss(expected, fixture.mask, tile_size,
                                           fixture.final_loss, fixture.local_loss, epoch=53)
        loss.backward()
        state = deepcopy(model.state_dict())
        for mode in ('global', 'separate_router'):
            clip_model_gradients(model, 1., mode)
            torch.testing.assert_close(model.state_dict(), state, rtol=0, atol=0)
            torch.manual_seed(17)
            with torch.no_grad():
                actual = model(fixture.image, primary_tiles=4, auxiliary_tiles=4,
                               router_gradient_mode=train.ROUTER_GRADIENT_MODE)
                actual_loss, actual_metrics = train.compute_loss(
                    actual, fixture.mask, tile_size,
                    fixture.final_loss, fixture.local_loss, epoch=53)
            torch.testing.assert_close(actual, {k: expected[k] for k in actual}, rtol=0, atol=0)
            torch.testing.assert_close(actual_loss, loss, rtol=0, atol=0)
            self.assertEqual(actual_metrics, metrics)

    def test_existing_observer_sees_helper_once_per_step(self) -> None:
        import json

        source = '''def step(model, optimizer, mode):
    epoch, batch_index, global_step = 0, 1, 0
    clip_model_gradients(model, 1., mode)
'''
        namespace = {'clip_model_gradients': clip_model_gradients}
        exec(compile(source, 'train.py', 'exec'), namespace)
        for mode in ('global', 'separate_router'):
            model = ClipFixture()
            model.decoder.router.weight.grad = torch.tensor([[12.]])
            model.encoder_router_name.weight.grad = torch.tensor([[5.]])
            optimizer = torch.optim.SGD(model.parameters(), lr=.1)
            with TemporaryDirectory() as temporary:
                path = Path(temporary) / 'audit.jsonl'
                with observe_training_clips(path):
                    namespace['step'](model, optimizer, mode)
                record = json.loads(path.with_name('audit_rank0.jsonl').read_text())
            self.assertEqual(record['clip_mode'], mode)
            self.assertEqual(record['global_norm'], 13.)
            expected_norm = 12 if mode == 'separate_router' else 13
            expected_coefficient = 1 / (expected_norm + 1e-6)
            self.assertAlmostEqual(record['router_clip_coefficient'], expected_coefficient)


if __name__ == '__main__':
    unittest.main()
