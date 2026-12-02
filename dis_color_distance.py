"""Measure foreground/background mean CIELAB separation across DIS splits."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import json
import multiprocessing as mp
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from skimage.color import rgb2lab
from tqdm import tqdm


DATASET_ROOT: Path = Path('/home/samuel/ai_data/DIS5K')
OUTPUT_DIR: Path = Path('analysis/dis_color_distance')
FOLDS: tuple[str, ...] = ('DIS-TR', 'DIS-VD', 'DIS-TE1', 'DIS-TE2', 'DIS-TE3', 'DIS-TE4')
IMAGE_EXTENSIONS: frozenset[str] = frozenset({'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff',
                                          '.webp'})
_LAB_LOOKUP: np.ndarray | None = None
LAB_COLOR_COUNT: int = 1 << 24


@dataclass(frozen=True)
class ColorDistance:
    foreground_pixels: int
    background_pixels: int
    foreground_lab: tuple[float, float, float] | None
    background_lab: tuple[float, float, float] | None
    delta_e76: float | None
    status: str


def build_lab_lookup(path: Path) -> None:
    """Precompute the same float32 Lab conversion for every possible uint8 RGB color.

    :param path: Temporary file to hold a shared read-only 192 MiB lookup table.
    """
    lookup = np.memmap(path, dtype=np.float32, mode='w+', shape=(LAB_COLOR_COUNT, 3))
    for first in range(0, LAB_COLOR_COUNT, 65536):
        last = min(first + 65536, LAB_COLOR_COUNT)
        indices = np.arange(first, last, dtype=np.uint32)
        rgb = np.stack((indices >> 16, (indices >> 8) & 255, indices & 255), axis=-1)
        lookup[first:last] = rgb2lab(rgb.astype(np.float32) / 255.0,
                                    illuminant='D65', observer='2')
    lookup.flush()
    del lookup


def initialize_worker(lookup_path: Path | None) -> None:
    """Map a shared conversion table into a worker when lookup acceleration is enabled.

    :param lookup_path: Temporary lookup file, or None for direct pixel conversion.
    """
    global _LAB_LOOKUP
    if lookup_path is not None:
        _LAB_LOOKUP = np.memmap(lookup_path, dtype=np.float32, mode='r',
                               shape=(LAB_COLOR_COUNT, 3))
    else:
        _LAB_LOOKUP = None


def paired_files(directory: Path) -> list[tuple[Path, Path]]:
    """Pair recognized image files by stem and reject missing or duplicate partners.

    :param directory: DIS split directory containing im and gt folders.
    :return: Sorted source-resolution image/mask pairs.
    """
    def index_files(folder: Path) -> dict[str, Path]:
        indexed: dict[str, Path] = {}
        for path in folder.iterdir():
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                if path.stem in indexed:
                    raise ValueError(f'duplicate basename {path.stem!r} in {folder}')
                indexed[path.stem] = path
        return indexed

    images = index_files(directory / 'im')
    masks = index_files(directory / 'gt')
    missing_masks = sorted(images.keys() - masks.keys())
    missing_images = sorted(masks.keys() - images.keys())
    if missing_masks or missing_images:
        raise ValueError(f'{directory}: missing masks={missing_masks[:5]}, '
                         f'missing images={missing_images[:5]}')
    if not images:
        raise ValueError(f'no image/mask pairs found in {directory}')
    return [(images[stem], masks[stem]) for stem in sorted(images)]


def color_distance(
    rgb: np.ndarray,
    mask: np.ndarray,
    chunk_rows: int = 256,
    mask_threshold: int = 128,
    lab_lookup: np.ndarray | None = None,
) -> ColorDistance:
    """Average pixel colors in CIELAB, then calculate their Euclidean distance.

    Inputs are treated as sRGB with D65 white and the 2-degree standard observer.
    Conversion happens before averaging; converting mean RGB is a different statistic.
    Row chunks bound Lab temporary memory without resizing or sampling pixels.

    :param rgb: Native-resolution uint8 RGB image.
    :param mask: Matching uint8 grayscale mask; foreground is greater than threshold.
    :param chunk_rows: Maximum image rows converted to Lab at a time.
    :param mask_threshold: Foreground cutoff in the range 0 to 254.
    :param lab_lookup: Optional precomputed conversion for all packed 24-bit RGB colors.
    :return: Region means, counts, distance, or an explicit missing-region status.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3 or mask.shape != rgb.shape[:2]:
        raise ValueError('expected matching RGB image and two-dimensional mask dimensions')
    if rgb.dtype != np.uint8 or mask.dtype != np.uint8:
        raise ValueError('RGB and mask arrays must be uint8')
    if chunk_rows < 1 or not 0 <= mask_threshold < 255:
        raise ValueError('chunk_rows must be positive and mask_threshold must be in [0, 254]')
    foreground_pixels = int(np.count_nonzero(mask > mask_threshold))
    background_pixels = int(mask.size - foreground_pixels)
    if not foreground_pixels or not background_pixels:
        status = 'no_foreground' if not foreground_pixels else 'no_background'
        return ColorDistance(foreground_pixels, background_pixels, None, None, None, status)
    foreground_sum = np.zeros(3, dtype=np.float64)
    background_sum = np.zeros(3, dtype=np.float64)
    for first in range(0, rgb.shape[0], chunk_rows):
        last = first + chunk_rows
        pixels = rgb[first:last]
        if lab_lookup is None:
            lab = rgb2lab(pixels.astype(np.float32) / 255.0, illuminant='D65', observer='2')
        else:
            indices = ((pixels[:, :, 0].astype(np.uint32) << 16)
                       | (pixels[:, :, 1].astype(np.uint32) << 8) | pixels[:, :, 2])
            lab = lab_lookup[indices]
        foreground = mask[first:last] > mask_threshold
        foreground_sum += np.einsum('ijk,ij->k', lab, foreground, dtype=np.float64)
        background_sum += np.einsum('ijk,ij->k', lab, ~foreground, dtype=np.float64)
    foreground_mean = foreground_sum / foreground_pixels
    background_mean = background_sum / background_pixels
    return ColorDistance(
        foreground_pixels, background_pixels, tuple(float(value) for value in foreground_mean),
        tuple(float(value) for value in background_mean),
        float(np.linalg.norm(foreground_mean - background_mean)), 'ok',
    )


def analyze_pair(task: tuple[Path, Path, int, int]) -> ColorDistance:
    """Read one paired image and mask directly from disk and measure its colors.

    :param task: Image path, mask path, row chunk size, and mask threshold.
    :return: Image's native-resolution color statistic.
    """
    image_path, mask_path, chunk_rows, mask_threshold = task
    with Image.open(image_path) as source:
        rgb = np.array(source.convert('RGB'))
    with Image.open(mask_path) as source:
        mask = np.array(source.convert('L'))
    try:
        return color_distance(rgb, mask, chunk_rows, mask_threshold, _LAB_LOOKUP)
    except ValueError as error:
        raise ValueError(f'{image_path} / {mask_path}: {error}') from error


def summarize(results: list[ColorDistance]) -> dict[str, int | float | None]:
    """Summarize distances with equal image weighting and explicit skipped counts.

    :param results: Per-image region statistics for a split or combined evaluation.
    :return: Counts, mean, population standard deviation, and median distance.
    """
    distances = np.array([result.delta_e76 for result in results if result.delta_e76 is not None],
                         dtype=np.float64)
    return {
        'images': len(results),
        'valid_images': int(distances.size),
        'no_foreground': sum(result.status == 'no_foreground' for result in results),
        'no_background': sum(result.status == 'no_background' for result in results),
        'mean_delta_e76': float(distances.mean()) if distances.size else None,
        'std_delta_e76': float(distances.std()) if distances.size else None,
        'median_delta_e76': float(np.median(distances)) if distances.size else None,
    }


def result_row(fold: str, image: Path, mask: Path, result: ColorDistance) -> dict[str, object]:
    """Flatten one image's measurements for CSV output.

    :param fold: DIS split name.
    :param image: Image source path.
    :param mask: Mask source path.
    :param result: Measured region colors and separation.
    :return: CSV row with empty measurements for missing regions.
    """
    row: dict[str, object] = {
        'fold': fold, 'image': str(image), 'mask': str(mask), 'status': result.status,
        'foreground_pixels': result.foreground_pixels,
        'background_pixels': result.background_pixels,
        'delta_e76': result.delta_e76,
    }
    regions = (('foreground', result.foreground_lab), ('background', result.background_lab))
    for name, mean in regions:
        for index, channel in enumerate(('L', 'a', 'b')):
            row[f'{name}_{channel}'] = mean[index] if mean is not None else None
    return row


def print_summary(name: str, summary: dict[str, int | float | None]) -> None:
    """Print a split's equally weighted average and usable sample count.

    :param name: Split or combined evaluation name.
    :param summary: Summarized counts and distances.
    """
    mean = summary['mean_delta_e76']
    value = f'{mean:.6f}' if mean is not None else 'undefined'
    print(f"{name}: mean ΔE76={value}, valid={summary['valid_images']}/{summary['images']}, "
          f"no foreground={summary['no_foreground']}, no background={summary['no_background']}",
          flush=True)


def main() -> None:
    """Measure all DIS folds and save per-image CSV plus split summaries as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, default=DATASET_ROOT)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--chunk-rows', type=int, default=256)
    parser.add_argument('--mask-threshold', type=int, default=128)
    parser.add_argument('--direct-conversion', action='store_true',
                        help='convert pixels directly instead of building a temporary RGB lookup')
    args = parser.parse_args()
    if args.workers < 1 or args.chunk_rows < 1 or not 0 <= args.mask_threshold < 255:
        parser.error('require positive workers/chunk rows and mask threshold in [0, 254]')
    pairs_by_fold = {fold: paired_files(args.dataset_root / fold) for fold in FOLDS}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, dict[str, int | float | None]] = {}
    evaluation_results: list[ColorDistance] = []
    csv_path = args.output_dir / 'per_image.csv'
    fieldnames = list(result_row('', Path(), Path(), ColorDistance(0, 0, None, None, None, '')))
    with TemporaryDirectory(prefix='dis-lab-') as temporary:
        lookup_path = None if args.direct_conversion else Path(temporary) / 'lab.dat'
        if lookup_path is not None:
            print('Building temporary sRGB-to-CIELAB lookup (192 MiB)...', flush=True)
            build_lab_lookup(lookup_path)
        with csv_path.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            with ProcessPoolExecutor(
                max_workers=args.workers, mp_context=mp.get_context('spawn'),
                initializer=initialize_worker, initargs=(lookup_path,),
            ) as pool:
                for fold, pairs in pairs_by_fold.items():
                    tasks = [(image, mask, args.chunk_rows, args.mask_threshold)
                             for image, mask in pairs]
                    results: list[ColorDistance] = []
                    progress = tqdm(pool.map(analyze_pair, tasks), total=len(tasks), desc=fold)
                    for (image, mask), result in zip(pairs, progress, strict=True):
                        writer.writerow(result_row(fold, image, mask, result))
                        results.append(result)
                    summaries[fold] = summarize(results)
                    print_summary(fold, summaries[fold])
                    if fold.startswith('DIS-TE'):
                        evaluation_results.extend(results)
    summaries['DIS-TE-all'] = summarize(evaluation_results)
    print_summary('DIS-TE-all', summaries['DIS-TE-all'])
    report = {
        'dataset_root': str(args.dataset_root.resolve()),
        'method': 'Euclidean distance between mean foreground and background pixel CIELAB colors',
        'color_space': 'sRGB to CIELAB, D65, 2-degree observer',
        'distance': 'Delta E 1976', 'aggregation': 'arithmetic mean over valid images',
        'resolution': 'native; all pixels', 'mask_foreground': f'value > {args.mask_threshold}',
        'chunk_rows': args.chunk_rows, 'workers': args.workers,
        'conversion': 'direct' if args.direct_conversion else 'temporary RGB lookup',
        'folds': summaries,
    }
    json_path = args.output_dir / 'summary.json'
    with json_path.open('w', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(f'Per-image results: {csv_path}\nSummary: {json_path}')


if __name__ == '__main__':
    main()
