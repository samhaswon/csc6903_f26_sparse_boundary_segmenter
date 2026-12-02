# DIS model comparison

Columns: image, GT, IS-Net-none, IS-Net-all, then the OUR_CHECKPOINTS entries. Only Ours-none has a recurrent column. Recurrent inference uses the resolution and refinement settings from evaluate_recurrent.py. Suffixes identify augmentations ablated. Any entries sharing a checkpoint are duplicates, not separate trained variants. Duplicate paths are recorded in the manifest. The default Ours-none column is explicitly labeled as a placeholder. Edit the (Path, display name, recurrent flag) entries in OUR_CHECKPOINTS in scripts/compare_dis_models.py when training finishes.

The original images and red detail crops match the IS-Net ablation comparison. The additional helmet image is configured in SELECTIONS in this script. Our predictions are recomputed for every entry on every invocation, retained only in memory, and never read from or written to a prediction cache. Figures, metrics, and provenance are overwritten each run. IS-Net alone reuses the previous mask cache. Legacy cache imports validate paths and dimensions; the old manifest has no weight hashes. Subsequent cache reuse also checks checkpoint size/mtime and image mtime.

FP32 eager inference uses saved model configuration and ImageNet normalization. Our final logits use sigmoid and bilinear resizing before uint8 quantization, without min-max normalization or thresholding. This differs from evaluate.py's current threshold-before-resize visualization. IS-Net retains its original per-image min-max normalization. IoU@0.5 and MAE describe these displayed masks; these hand-picked images do not establish dataset-wide rankings.

```sh
.venv/bin/python scripts/compare_dis_models.py --device cpu
```
