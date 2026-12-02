# SparseBoundarySegmenter demo

The browser runs the bundled FP16 SwinV2 encoder and FP32 decoder ONNX model
using ONNX Runtime Web 1.31.1. Choose a JPEG, PNG, or WebP, generate a
foreground mask, and download the original-size PNG. A worker handles image
preprocessing, model execution and mask encoding. Uploaded images stay in
the browser.

## Local preview

From the repository root, run the static file server and open
[http://127.0.0.1:8765/](http://127.0.0.1:8765/).

```bash
python web_demo/server.py
```

The server uses Python's standard library and serves only `dist/`. The
browser downloads about 60 MiB of compressed model data on first inference.
A browser with a compatible WebGPU adapter and `shader-f16` can try GPU
execution. WASM CPU is the fallback. The sample took about 23 seconds in a
single-threaded WASM browser test. WebGPU FP16 execution depends on the
browser and graphics driver and was unavailable in the test browser.

## GitHub Pages

Publish this repository as a project site under the `samhaswon` account. If
the repository is named `sparse_boundary_segmenter`, the default public URL
will be `https://samhaswon.github.io/sparse_boundary_segmenter/`. Your main
site can link directly to that URL. [GitHub Pages project URLs](https://docs.github.com/en/pages/getting-started-with-github-pages/what-is-github-pages)

Commit `web_demo/dist/` and `.github/workflows/web-demo-pages.yml`, then
push them to the repository intended to host the demo. In **Settings → Pages**
select **GitHub Actions** as the source, then run **Deploy foreground demo
to GitHub Pages** from the **Actions** tab. The workflow publishes only
`web_demo/dist/`. All asset URLs are relative, including the model and
runtime files, so repository Pages subpaths work.
[GitHub Pages source and workflow setup](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)

The compressed model in `dist/model-fp16-encoder.onnx.gz` fits GitHub's single-file limit.
The workflow verifies that it decodes to the exact FP16 encoder and FP32 decoder export.
The ONNX Runtime scripts and WASM binary are bundled locally under
`dist/vendor/`, with their license. [ONNX Runtime Web deployment](https://onnxruntime.ai/docs/tutorials/web/deploy.html)

## Replace the bundle

Build the browser graph from `onnx_perf/optimized.onnx` by applying the same
FP16 encoder conversion used in the
[encoder-only benchmark](../analysis/onnx_mixed_precision/README.md). Update the
checksum in the deployment workflow if the resulting graph changed.

```bash
mkdir -p web_demo/assets
PYTHONPATH=/tmp/sbs-k192-ort .venv/bin/python - <<'PYTHON'
import onnx
from onnx_perf.quantize_swin_decoder import encoder_boundaries, half_encoder

model = onnx.load("onnx_perf/optimized.onnx")
browser_model, _ = half_encoder(model, encoder_boundaries(model.graph))
onnx.save(browser_model, "web_demo/assets/model.onnx")
PYTHON
gzip -n -6 -c web_demo/assets/model.onnx > web_demo/dist/model-fp16-encoder.onnx.gz
sha256sum web_demo/assets/model.onnx
```

The shipped graph's SHA256 is
`56e48977a1a292d951feced0750902e8f3fd9066224f1148dab19ac321ac32ac`.
It uses 1024×1024 input, ImageNet normalization, K=192 and a zero-logit
mask threshold. The runtime shown in the browser covers the model call.
The sample comes from `example/20250104_142720.jpg`.
