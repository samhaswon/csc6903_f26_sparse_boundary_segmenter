# IS-Net leave-one-out prediction comparison

Ten hand-picked DIS-TE1–4 examples, including the four supplied architecture images. Selection reasons and exact paths are in manifest.json. These are qualitative examples, not a representative benchmark or evidence of an overall ranking.

Each numbered PNG contains image, ground truth, and six continuous predictions. overview.jpg combines all ten. Native-resolution uint8 predictions are in masks/. metrics.csv records per-image IoU@0.5 and MAE from those saved masks. IS-Net-none is the display label for IS-Net-DIS, with no augmentation ablated. It appears first; IS-Net-all (all augmentations ablated) appears last. Checkpoint folder names and metric keys remain unchanged. Red rectangles mark the same region in every column, enlarged directly below. Normalized crop coordinates are recorded in manifest.json. Only the explicit six-model allowlist is loaded; both Skin checkpoints are excluded.

Inference reuses evaluate_isnet.py at 1024×1024 in FP32 without compilation or AMP. Masks use per-image min-max normalization, matching existing evaluation. Displayed masks are continuous, with identical 0–255 display ranges.

Reproduce from the repository root:

```sh
.venv/bin/python scripts/compare_isnet_leave_one_out.py --device cpu
```

Regenerate figures without inference:

```sh
.venv/bin/python scripts/compare_isnet_leave_one_out.py --render-only
```
