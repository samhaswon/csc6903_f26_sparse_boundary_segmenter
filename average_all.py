import multiprocessing as mp
import os
from pathlib import Path
import time

import cv2
import numpy as np
from tqdm import tqdm

from evaluate import paired_files


def resize_image(image, target_size=(1024, 1024)):
    return cv2.resize(image, target_size)


def grayscale_image(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def chunk_list(lst, n):
    """Split lst into n chunks as evenly as possible.

    :param lst: List to split
    :param n: Number of chunks, must be > 0
    :return: List of chunks
    :raises ValueError: If n <= 0
    """
    if n <= 0:
        raise ValueError("n must be greater than 0")

    k, m = divmod(len(lst), n)
    return [
        lst[i * k + min(i, m):(i + 1) * k + min(i + 1, m)]
        for i in range(n)
    ]


def heatmap_worker(batch, idx, result_list):
    partial = np.zeros((1024, 1024), dtype=np.uint32)
    pbar = tqdm(
        total=len(batch),
        desc=f"Heatmap {idx}",
        position=idx,
        leave=False,
    )
    for fname in batch:
        mask_path = fname
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = resize_image(mask)
        partial += mask
        pbar.update(1)
    pbar.close()
    result_list[idx] = partial


def count_worker(batch, idx, result_list):
    partial = np.uint64(0)
    pbar = tqdm(
        total=len(batch),
        desc=f"Count {idx}",
        position=idx,
        leave=False,
    )
    for fname in batch:
        mask_path = fname
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        res = np.prod(np.array(mask.shape))
        partial += res
        pbar.update(1)
    pbar.close()
    result_list[idx] = partial


def hist_worker(img_batch, mask_batch, idx, result_list):
    hue_hist_w = np.zeros(180, dtype=np.uint64)
    saturation_hist_w = np.zeros(256, dtype=np.uint64)
    val_hist_w = np.zeros(256, dtype=np.uint64)
    pbar = tqdm(
        total=len(img_batch),
        desc=f"HSV Hist {idx}",
        position=idx,
        leave=False,
    )
    for img_fname, msk_fname in zip(img_batch, mask_batch):
        img_path = img_fname
        msk_path = msk_fname
        img = cv2.imread(img_path)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = grayscale_image(cv2.imread(msk_path))

        h = hsv[..., 0][mask > 0]
        s = hsv[..., 1][mask > 0]
        v = hsv[..., 2][mask > 0]

        h_counts, _ = np.histogram(h, bins=180, range=(0, 180))
        s_counts, _ = np.histogram(s, bins=256, range=(0, 256))
        v_counts, _ = np.histogram(v, bins=256, range=(0, 256))

        # fix dtype mismatch by casting before accumulation
        hue_hist_w += h_counts.astype(np.uint64)
        saturation_hist_w += s_counts.astype(np.uint64)
        val_hist_w += v_counts.astype(np.uint64)

        pbar.update(1)
    pbar.close()
    result_list[idx] = (hue_hist_w, saturation_hist_w, val_hist_w)


def hist_worker_ycbcr(img_batch, mask_batch, idx, result_list):
    """
    Compute per-channel YCbCr histograms over masked pixels for a batch of images.

    :param img_batch: List of image filenames (BGR, readable by OpenCV).
    :type img_batch: list[str]
    :param mask_batch: List of corresponding mask filenames; nonzero pixels are included.
    :type mask_batch: list[str]
    :param img_dir: Directory containing input images.
    :param idx: Index of this worker, used for progress bar position and result placement.
    :type idx: int
    :param result_list: Shared multiprocessing list where results are stored at result_list[idx].
    :type result_list: multiprocessing.Manager().list

    :return: None. Results are stored in result_list[idx] as a tuple:
             (y_hist, cb_hist, cr_hist, cbcr_hist2d), where each 1D histogram is a uint64 array
             of length 256, and cbcr_hist2d is a uint64 array with shape (256, 256).
    :rtype: None
    """
    y_hist = np.zeros(256, dtype=np.uint64)
    cb_hist = np.zeros(256, dtype=np.uint64)
    cr_hist = np.zeros(256, dtype=np.uint64)
    cbcr_hist2d = np.zeros((256, 256), dtype=np.uint64)

    pbar = tqdm(total=len(img_batch), desc=f"YCbCr Hist {idx}", position=idx, leave=False)

    for img_fname, msk_fname in zip(img_batch, mask_batch):
        img_path = img_fname
        msk_path = msk_fname

        img = cv2.imread(img_path)
        if img is None:
            pbar.update(1)
            continue

        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        mask = grayscale_image(cv2.imread(msk_path))
        if mask is None:
            pbar.update(1)
            continue

        y = ycrcb[..., 0][mask > 0]
        cr = ycrcb[..., 1][mask > 0]
        cb = ycrcb[..., 2][mask > 0]

        y_counts, _ = np.histogram(y, bins=256, range=(0, 256))
        cb_counts, _ = np.histogram(cb, bins=256, range=(0, 256))
        cr_counts, _ = np.histogram(cr, bins=256, range=(0, 256))
        y_hist += y_counts.astype(np.uint64)
        cb_hist += cb_counts.astype(np.uint64)
        cr_hist += cr_counts.astype(np.uint64)

        # 2D Cb–Cr histogram over masked pixels
        # Using histogram2d to avoid manual indexing. Cast to uint64 for safe accumulation.
        h2d, _, _ = np.histogram2d(
            cb.astype(np.uint8), cr.astype(np.uint8),
            bins=(256, 256),
            range=[[0, 256], [0, 256]],
        )
        cbcr_hist2d += h2d.astype(np.uint64)

        pbar.update(1)

    pbar.close()
    result_list[idx] = (y_hist, cb_hist, cr_hist, cbcr_hist2d)


def color_bars_in_ranges(ax, bars, ranges, in_color="red"):
    """
    Color bars whose x index falls within any given inclusive range.

    :param ax: Matplotlib Axes.
    :param bars: BarContainer from ax.bar.
    :param ranges: List of (lo, hi) tuples, inclusive on both ends.
    :param in_color: Color to apply to bars inside the ranges.
    """
    # Precompute mask of in-range x positions
    xmax = len(bars)
    mask = np.zeros(xmax, dtype=bool)
    for lo, hi in ranges:
        lo_i = max(int(lo), 0)
        hi_i = min(int(hi), xmax - 1)
        if hi_i >= lo_i:
            mask[lo_i:hi_i + 1] = True

    # Apply colors
    for i, rect in enumerate(bars):
        if mask[i]:
            rect.set_color(in_color)

    # Visual banding for the axis, helps at a glance
    ylim = ax.get_ylim()
    for lo, hi in ranges:
        ax.axvspan(lo, hi + 1, alpha=0.12, color=in_color, linewidth=0)

    # Keep original limits
    ax.set_ylim(ylim)


def main():
    mp.set_start_method("spawn", force=True)
    start_time = time.perf_counter()

    pairs = []
    for subset in ("DIS-TE1", "DIS-TE2", "DIS-TE3", "DIS-TE4", "DIS-TR", "DIS-VD"):
        subset_dir = Path("/home/samuel/ai_data/DIS5K") / subset
        pairs.extend(paired_files(subset_dir / "im", subset_dir / "gt"))

    imgs = [im for im, gt in pairs]
    msks = [gt for im, gt in pairs]

    assert len(imgs) == len(msks), \
        f"Number of images and masks must match. {len(imgs) = }; {len(msks) = }"
    cores = mp.cpu_count() - 1

    manager = mp.Manager()
    # ––– Heatmap pass –––
    hm_chunks = chunk_list(msks, cores)
    hm_results = manager.list([None] * cores)
    count_results = manager.list([None] * cores)
    processes = []
    for i, chunk in enumerate(hm_chunks):
        p = mp.Process(
            target=heatmap_worker,
            args=(chunk, i, hm_results),
        )
        p.start()
        processes.append(p)
        p2 = mp.Process(
            target=count_worker,
            args=(chunk, i, count_results),
        )
        p2.start()
        processes.append(p2)
    # for p in processes:
    #     p.join()


    # ––– Histogram pass –––
    img_chunks = chunk_list(imgs, cores)
    msk_chunks = chunk_list(msks, cores)
    hist_results = manager.list([None] * cores)
    # processes = []
    for i, (ib, mb) in enumerate(zip(img_chunks, msk_chunks)):
        p = mp.Process(
            target=hist_worker,
            args=(ib, mb, i, hist_results),
        )
        p.start()
        processes.append(p)
    # for p in processes:
    #     p.join()

    # --- Histogram (YCbCr) pass --
    # ––– Histogram pass –––
    img_chunks = chunk_list(imgs, cores)
    msk_chunks = chunk_list(msks, cores)
    hist_results_ycbcr = manager.list([None] * cores)
    # processes = []
    for i, (ib, mb) in enumerate(zip(img_chunks, msk_chunks)):
        p = mp.Process(
            target=hist_worker_ycbcr,
            args=(ib, mb, i, hist_results_ycbcr),
        )
        p.start()
        processes.append(p)
    for p in processes:
        p.join()

    heatmap = sum(hm_results)
    pixel_count = sum(count_results)
    print(
        f"\nMax accum = {heatmap.max():,} "
        f"(uint32 max = {np.iinfo(np.uint32).max:,})"
    )
    norm = (heatmap / heatmap.max() * 255).astype(np.uint8)
    cv2.imwrite(
        "heatmap.png",
        cv2.cvtColor(norm, cv2.COLOR_GRAY2BGR)
    )

    # aggregate HSV
    hue_hist = sum(r[0] for r in hist_results)
    sat_hist = sum(r[1] for r in hist_results)
    val_hist = sum(r[2] for r in hist_results)

    # aggregate YCbCr
    y_hist = sum(r[0] for r in hist_results_ycbcr)
    cb_hist = sum(r[1] for r in hist_results_ycbcr)
    cr_hist = sum(r[2] for r in hist_results_ycbcr)
    cbcr_hist2d = sum(r[3] for r in hist_results_ycbcr)

    end = time.perf_counter()
    elapsed = end - start_time
    print()
    print(
        f"Total time: {elapsed:.2f}s\n"
    )
    print(f"Max Hue Bin: {hue_hist.max():,}")
    print(f"Max Saturation Bin: {sat_hist.max():,}")
    print(f"Max Value Bin: {val_hist.max():,}")
    print(f"Pixel count: {pixel_count:,} ({pixel_count:.2E})")
    print(f"Mean pixels per image: {pixel_count / len(imgs):,.2f}")
    print(f"Average positive region: {np.sum(norm) / np.prod(heatmap.shape)}")

    # ––– Plot & save –––
    import matplotlib.pyplot as plt

    # --- HSV figure ---
    plt.figure(figsize=(18, 5))

    ax = plt.subplot(1, 3, 1)
    bars = ax.bar(np.arange(180), hue_hist, width=1)
    color_bars_in_ranges(ax, bars, [(0, 20)])
    ax.set_title("Hue Histogram")
    ax.set_xlabel("Hue")
    ax.set_ylabel("Count")
    ax.set_xlim(0, 179)

    ax = plt.subplot(1, 3, 2)
    bars = ax.bar(np.arange(256), sat_hist, width=1)
    color_bars_in_ranges(ax, bars, [(48, 255)])
    ax.set_title("Saturation Histogram")
    ax.set_xlabel("Saturation")
    ax.set_ylabel("Count")
    ax.set_xlim(0, 255)

    ax = plt.subplot(1, 3, 3)
    bars = ax.bar(np.arange(256), val_hist, width=1)
    color_bars_in_ranges(ax, bars, [(80, 255)])
    ax.set_title("Value Histogram")
    ax.set_xlabel("Value")
    ax.set_ylabel("Count")
    ax.set_xlim(0, 255)

    plt.tight_layout()
    plt.savefig("histograms_hsv.png")
    plt.close()

    # --- YCbCr figure ---
    plt.figure(figsize=(18, 5))

    ax = plt.subplot(1, 3, 1)
    bars = ax.bar(np.arange(256), y_hist, width=1)
    color_bars_in_ranges(ax, bars, [(0, 255)])
    ax.set_title("Y Histogram")
    ax.set_xlabel("Y")
    ax.set_ylabel("Count")
    ax.set_xlim(0, 255)

    ax = plt.subplot(1, 3, 2)
    bars = ax.bar(np.arange(256), cb_hist, width=1)
    color_bars_in_ranges(ax, bars, [(85, 135)])
    ax.set_title("Cb Histogram")
    ax.set_xlabel("Cb")
    ax.set_ylabel("Count")
    ax.set_xlim(0, 255)

    ax = plt.subplot(1, 3, 3)
    bars = ax.bar(np.arange(256), cr_hist, width=1)
    color_bars_in_ranges(ax, bars, [(137, 180)])
    ax.set_title("Cr Histogram")
    ax.set_xlabel("Cr")
    ax.set_ylabel("Count")
    ax.set_xlim(0, 255)

    plt.tight_layout()
    plt.savefig("histograms_ycbcr.png")
    # plt.show()
    plt.close()

    # --- 2D Cb–Cr histogram figure ---
    plt.figure(figsize=(6, 5))
    # origin='lower' for intuitive axes, log1p for visibility of sparse counts
    plt.imshow(
        np.log1p(cbcr_hist2d),
        origin="lower",
        extent=[0, 255, 0, 255],
        aspect="equal",
    )
    plt.title("Cb–Cr 2D Histogram")
    plt.xlabel("Cb")
    plt.ylabel("Cr")
    plt.colorbar(label="log(count + 1)")
    plt.tight_layout()
    plt.savefig("hist2d_cb_cr.png", dpi=300)
    plt.close()

    np.savez_compressed(
        "./cbcr_hist2d.npz",
        hist=cbcr_hist2d,
        axes=np.array(["Cb", "Cr"]),
        bins_cb=np.arange(257, dtype=np.uint16),
        bins_cr=np.arange(257, dtype=np.uint16),
        note="Counts for masked pixels. hist[i,j] => Cb=i, Cr=j.",
    )

if __name__ == "__main__":
    main()
