"""Verify native-resolution CIELAB means and equally weighted DIS aggregation."""

from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from skimage.color import rgb2lab

import dis_color_distance as analysis


class ColorDistanceTest(unittest.TestCase):
    def test_black_white_separation_is_100(self) -> None:
        rgb = np.zeros((4, 4, 3), dtype=np.uint8)
        rgb[:2] = 255
        mask = np.zeros((4, 4), dtype=np.uint8)
        mask[:2] = 255
        result = analysis.color_distance(rgb, mask, chunk_rows=1)
        self.assertEqual(result.foreground_pixels, 8)
        self.assertEqual(result.background_pixels, 8)
        self.assertAlmostEqual(result.delta_e76, 100, places=3)
        self.assertAlmostEqual(result.foreground_lab[0], 100, places=3)
        self.assertAlmostEqual(result.background_lab[0], 0, places=3)

    def test_identical_colors_have_zero_distance(self) -> None:
        rgb = np.full((4, 4, 3), (80, 140, 220), dtype=np.uint8)
        mask = np.zeros((4, 4), dtype=np.uint8)
        mask[:2] = 255
        self.assertEqual(analysis.color_distance(rgb, mask).delta_e76, 0)

    def test_lab_conversion_precedes_region_averaging(self) -> None:
        rgb = np.array([[[0, 0, 0], [128, 128, 128]],
                        [[255, 255, 255], [128, 128, 128]]], dtype=np.uint8)
        mask = np.array([[255, 0], [255, 0]], dtype=np.uint8)
        result = analysis.color_distance(rgb, mask)
        self.assertAlmostEqual(result.foreground_lab[0], 50, places=3)
        self.assertGreater(result.delta_e76, 3)
        self.assertLess(result.delta_e76, 4)
        mean_rgb = rgb[mask > 128].mean(axis=0) / 255
        converted_mean_rgb = rgb2lab(mean_rgb.reshape(1, 1, 3))[0, 0]
        self.assertGreater(abs(converted_mean_rgb[0] - result.foreground_lab[0]), 3)

    def test_chunking_matches_full_conversion(self) -> None:
        generator = np.random.default_rng(17)
        rgb = generator.integers(0, 256, (19, 17, 3), dtype=np.uint8)
        mask = generator.integers(0, 2, (19, 17), dtype=np.uint8) * 255
        one_row = analysis.color_distance(rgb, mask, chunk_rows=1)
        whole = analysis.color_distance(rgb, mask, chunk_rows=100)
        self.assertAlmostEqual(one_row.delta_e76, whole.delta_e76, places=6)
        lab = rgb2lab(rgb)
        expected_foreground = lab[mask > 128].mean(axis=0)
        expected_background = lab[mask <= 128].mean(axis=0)
        np.testing.assert_allclose(whole.foreground_lab, expected_foreground, atol=3e-5)
        np.testing.assert_allclose(whole.background_lab, expected_background, atol=3e-5)

    def test_lookup_matches_direct_pixel_conversion(self) -> None:
        generator = np.random.default_rng(27)
        rgb = generator.integers(0, 256, (19, 17, 3), dtype=np.uint8)
        mask = generator.integers(0, 2, (19, 17), dtype=np.uint8) * 255
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'lab.dat'
            analysis.build_lab_lookup(path)
            lookup = np.memmap(path, dtype=np.float32, mode='r',
                               shape=(analysis.LAB_COLOR_COUNT, 3))
            accelerated = analysis.color_distance(rgb, mask, lab_lookup=lookup)
            direct = analysis.color_distance(rgb, mask)
            np.testing.assert_allclose(accelerated.foreground_lab, direct.foreground_lab, atol=1e-6)
            np.testing.assert_allclose(accelerated.background_lab, direct.background_lab, atol=1e-6)
            self.assertAlmostEqual(accelerated.delta_e76, direct.delta_e76, places=6)
            del lookup

    def test_missing_regions_are_explicit(self) -> None:
        rgb = np.zeros((2, 2, 3), dtype=np.uint8)
        empty = analysis.color_distance(rgb, np.zeros((2, 2), dtype=np.uint8))
        full = analysis.color_distance(rgb, np.full((2, 2), 255, dtype=np.uint8))
        summary = analysis.summarize([empty, full])
        self.assertEqual(empty.status, 'no_foreground')
        self.assertEqual(full.status, 'no_background')
        self.assertIsNone(summary['mean_delta_e76'])
        self.assertEqual(summary['no_foreground'], 1)
        self.assertEqual(summary['no_background'], 1)

    def test_mask_threshold_and_shape_validation(self) -> None:
        rgb = np.zeros((2, 2, 3), dtype=np.uint8)
        mask = np.array([[128, 129], [128, 129]], dtype=np.uint8)
        self.assertEqual(analysis.color_distance(rgb, mask).foreground_pixels, 2)
        with self.assertRaises(ValueError):
            analysis.color_distance(rgb, mask.T[:1])
        with self.assertRaises(ValueError):
            analysis.color_distance(rgb, mask, chunk_rows=0)

    def test_combined_evaluation_weights_images_equally(self) -> None:
        values = [analysis.ColorDistance(1, 1, None, None, value, 'ok')
                  for value in (10.0, 30.0, 30.0)]
        self.assertAlmostEqual(analysis.summarize(values)['mean_delta_e76'], 70 / 3)

    def test_pairing_ignores_metadata_and_rejects_missing_partners(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'im').mkdir()
            (root / 'gt').mkdir()
            Image.new('RGB', (2, 2)).save(root / 'im/sample.jpg')
            Image.new('L', (2, 2)).save(root / 'gt/sample.png')
            (root / 'gt/.DS_Store').write_text('metadata')
            self.assertEqual(analysis.paired_files(root), [(root / 'im/sample.jpg',
                                                           root / 'gt/sample.png')])
            Image.new('RGB', (2, 2)).save(root / 'im/unmatched.png')
            with self.assertRaises(ValueError):
                analysis.paired_files(root)

    def test_cli_writes_all_fold_and_combined_results(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for fold in analysis.FOLDS:
                (root / fold / 'im').mkdir(parents=True)
                (root / fold / 'gt').mkdir()
                Image.new('RGB', (4, 4), (50, 90, 120)).save(root / fold / 'im/sample.png')
                mask = np.zeros((4, 4), dtype=np.uint8)
                mask[:2] = 255
                Image.fromarray(mask).save(root / fold / 'gt/sample.png')
            output = root / 'output'
            arguments = ['dis_color_distance.py', '--dataset-root', str(root), '--output-dir',
                         str(output), '--workers', '1', '--chunk-rows', '1',
                         '--direct-conversion']
            with patch.object(sys, 'argv', arguments), redirect_stdout(StringIO()):
                analysis.main()
            report = json.loads((output / 'summary.json').read_text())
            self.assertEqual(set(report['folds']), set(analysis.FOLDS) | {'DIS-TE-all'})
            self.assertEqual(report['folds']['DIS-TE-all']['valid_images'], 4)
            self.assertEqual(report['folds']['DIS-TE-all']['mean_delta_e76'], 0)
            self.assertEqual(len((output / 'per_image.csv').read_text().splitlines()), 7)


if __name__ == '__main__':
    unittest.main()
