# Skin segmentation comparison

Columns: image, ground truth, IS-Net-Skin, our model, and its recurrent version. Ours uses OUR_CHECKPOINT. Ours recurrent uses OUR_RECURRENT_CHECKPOINT, which defaults to checkpoints/skin_recurrent/best.pt. The recurrent column uses the resolution and refinement settings from evaluate_recurrent.py.

Edit IMAGE_FILENAMES or pass --images filename.png ... to change the examples. Each filename is paired in images/ and masks/. Red boxes mark a common region enlarged below every column. Regions default to dense ground-truth boundaries, independent of model predictions; optional normalized overrides in ZOOM_REGIONS are keyed by filename, so reordering images does not move their overrides. Manifest coordinates record the regions used. The overview and metrics contain only the current selection; older per-image panels may remain after changing it.

All inference modes run fresh in eager FP32 on every invocation. Predictions remain in memory; no prediction cache is read or written. Our final logits use sigmoid and native-size bilinear probability resizing before uint8 quantization, without min-max normalization. IS-Net uses its established per-image min-max normalization. IoU@0.5 and MAE describe these continuous displayed masks for the selected images.

```sh
.venv/bin/python scripts/compare_skin_models.py --device cpu
.venv/bin/python scripts/compare_skin_models.py --images 01389.png 00476.png
```
