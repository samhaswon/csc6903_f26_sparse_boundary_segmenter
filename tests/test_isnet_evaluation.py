"""Check independent settings, direct file pairing, and IS-Net probability handling."""

from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

import evaluate
import evaluate_isnet


class ProbabilityModel(nn.Module):
    def __init__(self, constant: float | None = None) -> None:
        super().__init__()
        self.constant = constant
        self.last_input: torch.Tensor | None = None

    def forward(self, image: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        self.last_input = image.clone()
        if self.constant is None:
            probability = torch.linspace(0.2, 0.8, image.shape[-1], device=image.device)
            probability = probability.view(1, 1, 1, -1).expand(1, 1, image.shape[-2], -1)
        else:
            probability = image.new_full((1, 1, *image.shape[-2:]), self.constant)
        return [probability], []


class ISNetEvaluationTest(unittest.TestCase):
    def test_inference_has_independent_size_and_isnet_normalization(self) -> None:
        model = ProbabilityModel()
        image = Image.fromarray(np.full((9, 15, 3), 255, dtype=np.uint8))
        with patch.multiple(evaluate, IMAGE_SIZE=128, USE_AMP=True), patch.multiple(
            evaluate_isnet, IMAGE_SIZE=32, USE_AMP=False, BINARIZE_PREDICTION=False
        ):
            result = evaluate_isnet.inference(model, image, 'cpu')
        self.assertEqual(model.last_input.shape, (1, 3, 32, 32))
        torch.testing.assert_close(model.last_input, torch.full_like(model.last_input, 0.5))
        self.assertEqual(result.shape, (9, 15))
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(int(result.min()), 0)
        self.assertEqual(int(result.max()), 255)
        self.assertGreater(len(np.unique(result)), 2)

    def test_numpy_rgb_and_optional_binary_output(self) -> None:
        model = ProbabilityModel()
        with patch.multiple(evaluate_isnet, IMAGE_SIZE=32, USE_AMP=False,
                            BINARIZE_PREDICTION=True):
            result = evaluate_isnet.inference(model, np.zeros((9, 15, 3), dtype=np.uint8), 'cpu')
        torch.testing.assert_close(model.last_input, torch.full_like(model.last_input, -0.5))
        self.assertEqual(result.shape, (9, 15))
        self.assertEqual(set(np.unique(result)), {0, 255})

    def test_flat_probability_map_is_finite(self) -> None:
        with patch.multiple(evaluate_isnet, IMAGE_SIZE=32, USE_AMP=False):
            result = evaluate_isnet.inference(
                ProbabilityModel(0.7), Image.new('RGB', (12, 9)), 'cpu'
            )
        np.testing.assert_array_equal(result, np.zeros((9, 12), dtype=np.uint8))

    def test_dataset_selection_uses_own_settings_and_filename_stems(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for fold in range(1, 5):
                images = root / f'DIS-TE{fold}' / 'im'
                masks = root / f'DIS-TE{fold}' / 'gt'
                images.mkdir(parents=True)
                masks.mkdir()
                Image.new('RGB', (4, 3)).save(images / 'sample.jpg')
                Image.new('L', (4, 3)).save(masks / 'sample.png')
            before = set(root.rglob('*'))
            with patch.multiple(evaluate, SKIN_DS=True, DIS_FOLD=1), patch.multiple(
                evaluate_isnet, DIS_DATA_DIR=str(root), SKIN_DS=False, DIS_QUICK=True, DIS_FOLD=3
            ):
                pairs = evaluate_isnet.evaluation_pairs()
                self.assertEqual(pairs, [(root / 'DIS-TE3/im/sample.jpg',
                                          root / 'DIS-TE3/gt/sample.png')])
                with patch.object(evaluate_isnet, 'DIS_QUICK', False):
                    self.assertEqual(len(evaluate_isnet.evaluation_pairs()), 4)
            self.assertEqual(set(root.rglob('*')), before)

    def test_invalid_fold_is_rejected(self) -> None:
        with patch.multiple(evaluate_isnet, SKIN_DS=False, DIS_QUICK=True, DIS_FOLD=5):
            with self.assertRaises(ValueError):
                evaluate_isnet.evaluation_pairs()

    def test_binary_predictions_explain_adaptive_and_maximum_fmeasure(self) -> None:
        from metrics import FMeasure

        target = np.zeros((10, 10), dtype=np.uint8)
        target.flat[:20] = 255
        probability = torch.zeros(1, 1, 10, 10)
        probability.view(-1)[:16] = 1
        probability.view(-1)[20:24] = 1
        model = ProbabilityModel()
        with patch.object(model, 'forward', return_value=([probability], [])), patch.multiple(
            evaluate_isnet, IMAGE_SIZE=32, USE_AMP=False, BINARIZE_PREDICTION=True
        ):
            prediction = evaluate_isnet.inference(model, Image.new('RGB', (10, 10)), 'cpu')
        self.assertEqual(set(np.unique(prediction)), {0, 255})
        measure = FMeasure()
        measure.step(prediction, target)
        result = measure.get_results()['fm']
        expected_binary = 0.8
        expected_all_foreground = 1.3 * 0.2 / (0.3 * 0.2 + 1.0)
        self.assertAlmostEqual(result['adp'], expected_binary)
        np.testing.assert_allclose(result['curve'][:255], expected_binary)
        self.assertAlmostEqual(result['curve'][255], expected_all_foreground)
        self.assertAlmostEqual(result['curve'].max(), result['adp'])
        self.assertAlmostEqual(result['curve'].mean(),
                               (255 * expected_binary + expected_all_foreground) / 256)
        worker_tasks, worker_results = Queue(), Queue()
        worker_tasks.put((prediction, target))
        worker_tasks.put(None)
        evaluate.metric_worker('f_measure', worker_tasks, worker_results)
        name, reported, error = worker_results.get_nowait()
        self.assertEqual(name, 'f_measure')
        self.assertIsNone(error)
        self.assertEqual(reported['adp'], result['adp'])
        np.testing.assert_array_equal(reported['curve'], result['curve'])

    def test_continuous_predictions_preserve_distinct_fmeasures(self) -> None:
        from metrics import FMeasure

        target = np.zeros((10, 10), dtype=np.uint8)
        target.flat[:20] = 255
        probability = torch.zeros(1, 1, 10, 10)
        probability.view(-1)[:16] = 240 / 255
        probability.view(-1)[0] = 1
        probability.view(-1)[16:20] = 120 / 255
        probability.view(-1)[20:24] = 140 / 255
        model = ProbabilityModel()
        with patch.object(model, 'forward', return_value=([probability], [])), patch.multiple(
            evaluate_isnet, IMAGE_SIZE=32, USE_AMP=False, BINARIZE_PREDICTION=False
        ):
            prediction = evaluate_isnet.inference(model, Image.new('RGB', (10, 10)), 'cpu')
        self.assertGreater(len(np.unique(prediction)), 2)
        measure = FMeasure()
        measure.step(prediction, target)
        result = measure.get_results()['fm']
        self.assertNotAlmostEqual(result['adp'], result['curve'].mean())
        self.assertNotAlmostEqual(result['adp'], result['curve'].max())
        self.assertNotAlmostEqual(result['curve'].mean(), result['curve'].max())

    def test_main_reports_each_fmeasure_from_its_correct_field(self) -> None:
        image_path, mask_path = Path('image.png'), Path('mask.png')
        mask = np.zeros((9, 15), dtype=np.uint8)
        output = StringIO()
        f_curve = np.array([0.1, 0.3, 0.5])
        results = {
            'iou': 0.1, 'iou_at': 0.2, 's_measure': 0.3,
            'f_measure': {'adp': 0.2, 'curve': f_curve},
            'weighted_f_measure': 0.4,
            'e_measure': {'adp': 0.5, 'curve': np.array([0.4, 0.6])},
            'mae': 0.1, 'hce': 2.0,
        }
        pool = Mock()
        pool.finish.return_value = results
        with (
            patch.multiple(evaluate_isnet, COMPILE_MODEL=False, IMAGE_SIZE=32, USE_AMP=False,
                           BINARIZE_PREDICTION=False, IOU_AT=0.75, DO_HCE=True),
            patch.object(evaluate_isnet, 'evaluation_pairs',
                         return_value=[(image_path, mask_path)]),
            patch.object(evaluate_isnet, 'load_checkpoint_model', return_value=ProbabilityModel()),
            patch.object(evaluate_isnet.cv2, 'imread', return_value=mask),
            patch.object(evaluate_isnet.Image, 'open',
                         side_effect=lambda _: Image.new('RGB', (15, 9))),
            patch.object(evaluate_isnet.torch.cuda, 'is_available', return_value=False),
            patch.object(evaluate_isnet, 'MetricProcessPool', return_value=pool) as constructor,
            redirect_stdout(output),
        ):
            evaluate_isnet.main()
        constructor.assert_called_once_with(include_hce=True, iou_threshold=0.75)
        self.assertIn('mIoU@0.75:', output.getvalue())
        pool.submit.assert_called_once()
        pool.finish.assert_called_once()
        self.assertIn('F-measure (adaptive/mean/max): 0.20000000 / 0.30000000 / 0.50000000',
                      output.getvalue())

    def test_checkpoint_wrapper_and_prefixes(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'weights.pt'
            model = nn.Conv2d(3, 1, 1)
            torch.save({'state_dict': {
                f'module.{name}': value for name, value in model.state_dict().items()
            }}, path)
            with patch.object(evaluate_isnet, 'isnet_model_class', return_value=lambda: nn.Conv2d(
                3, 1, 1
            )):
                loaded = evaluate_isnet.load_checkpoint_model(path)
            self.assertFalse(loaded.training)
            for name, value in loaded.state_dict().items():
                torch.testing.assert_close(value, model.state_dict()[name])

    @unittest.skipUnless(evaluate_isnet.CHECKPOINT_PATH.is_file(), 'IS-Net checkpoint unavailable')
    def test_existing_submodule_checkpoint_runs_on_cpu(self) -> None:
        model = evaluate_isnet.load_checkpoint_model(evaluate_isnet.CHECKPOINT_PATH)
        with patch.multiple(evaluate_isnet, IMAGE_SIZE=64, USE_AMP=False):
            result = evaluate_isnet.inference(model, Image.new('RGB', (27, 19)), 'cpu')
        self.assertEqual(result.shape, (19, 27))
        self.assertEqual(result.dtype, np.uint8)
        self.assertFalse(model.training)


if __name__ == '__main__':
    unittest.main()
