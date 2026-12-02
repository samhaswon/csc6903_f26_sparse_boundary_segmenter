import * as ort from "./vendor/ort.webgpu.min.mjs";

const side = 1024;
const mean = [0.485, 0.456, 0.406];
const std = [0.229, 0.224, 0.225];
let session;
let backend;
let fallbackReason;

ort.env.wasm.wasmPaths = new URL("./vendor/", import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated
  ? Math.min(navigator.hardwareConcurrency || 1, 4)
  : 1;

function status(message) {
  self.postMessage({ status: message });
}

async function createSession() {
  status("Downloading model (about 60 MiB on first use)…");
  const response = await fetch(new URL("./model-fp16-encoder.onnx.gz", import.meta.url));
  if (!response.ok || !response.body) throw new Error("The model bundle could not be downloaded.");
  const packed = await response.blob();
  // GitHub Pages can serve a .gz file with or without HTTP content encoding.
  const magic = new Uint8Array(await packed.slice(0, 2).arrayBuffer());
  const bytes = magic[0] === 31 && magic[1] === 139
    ? await new Response(packed.stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer()
    : await packed.arrayBuffer();
  if (!navigator.gpu) return openCpuSession(bytes, "WebGPU is unavailable in this browser worker");
  let adapter;
  try {
    adapter = await navigator.gpu.requestAdapter();
  } catch (error) {
    return openCpuSession(bytes, "WebGPU adapter request failed", error);
  }
  if (!adapter) return openCpuSession(bytes, "the browser returned no WebGPU adapter");
  if (!adapter.features.has("shader-f16")) {
    return openCpuSession(bytes, "the WebGPU adapter lacks shader-f16 support");
  }
  try {
    await openSession(bytes, "webgpu");
  } catch (error) {
    await openCpuSession(bytes, "ONNX Runtime could not initialize WebGPU", error);
  }
}

function openCpuSession(bytes, reason, error) {
  fallbackReason = reason;
  if (error) console.warn(`Using WASM CPU mode: ${reason}.`, error);
  return openSession(bytes, "wasm");
}

async function openSession(bytes, provider) {
  status(provider === "webgpu" ? "Initializing WebGPU…" : `Initializing WASM CPU mode (${fallbackReason})…`);
  const options = {
    executionProviders: provider === "webgpu" ? ["webgpu", "wasm"] : ["wasm"],
  };
  session = await ort.InferenceSession.create(bytes, options);
  backend = provider === "webgpu" ? "WebGPU + WASM" : "WASM CPU";
}

function spatialIndex(length) {
  return Array.from({ length: side }, (_, output) => {
    const coordinate = Math.max(0, (output + 0.5) * length / side - 0.5);
    const first = Math.floor(coordinate);
    return [first, Math.min(first + 1, length - 1), coordinate - first];
  });
}

async function prepare(image) {
  const bitmap = await createImageBitmap(image, { imageOrientation: "from-image" });
  try {
    const { width, height } = bitmap;
    const canvas = new OffscreenCanvas(width, height);
    const context = canvas.getContext("2d", { willReadFrequently: true });
    context.drawImage(bitmap, 0, 0);
    const data = context.getImageData(0, 0, width, height).data;
    const xs = spatialIndex(width);
    const ys = spatialIndex(height);
    const plane = side * side;
    const input = new Float32Array(3 * plane);
    for (let y = 0; y < side; y++) {
      const [top, bottom, vertical] = ys[y];
      for (let x = 0; x < side; x++) {
        const [left, right, horizontal] = xs[x];
        const topLeft = (top * width + left) * 4;
        const topRight = (top * width + right) * 4;
        const bottomLeft = (bottom * width + left) * 4;
        const bottomRight = (bottom * width + right) * 4;
        for (let c = 0; c < 3; c++) {
          const upper = data[topLeft + c] * (1 - horizontal) + data[topRight + c] * horizontal;
          const lower = data[bottomLeft + c] * (1 - horizontal) + data[bottomRight + c] * horizontal;
          const value = upper * (1 - vertical) + lower * vertical;
          input[c * plane + y * side + x] = (value / 255 - mean[c]) / std[c];
        }
      }
    }
    return { input, width, height };
  } finally {
    bitmap.close();
  }
}

async function maskImage(logits, width, height) {
  const core = new OffscreenCanvas(side, side);
  const context = core.getContext("2d");
  const pixels = context.createImageData(side, side);
  if (logits.length !== side * side) throw new Error("The model returned an unexpected mask size.");
  for (let i = 0; i < logits.length; i++) {
    if (!Number.isFinite(logits[i])) throw new Error("The model returned nonfinite logits.");
    const color = logits[i] > 0 ? 255 : 0;
    const offset = i * 4;
    pixels.data[offset] = pixels.data[offset + 1] = pixels.data[offset + 2] = color;
    pixels.data[offset + 3] = 255;
  }
  context.putImageData(pixels, 0, 0);
  const output = new OffscreenCanvas(width, height);
  const outputContext = output.getContext("2d");
  outputContext.imageSmoothingEnabled = false;
  outputContext.drawImage(core, 0, 0, width, height);
  return output.convertToBlob({ type: "image/png" });
}

self.onmessage = async ({ data: image }) => {
  try {
    const { input, width, height } = await prepare(image);
    if (!session) await createSession();
    status(fallbackReason ? `Generating mask on CPU (${fallbackReason}). This can take several minutes…` : "Generating mask…");
    const start = performance.now();
    const output = await session.run({ image: new ort.Tensor("float32", input, [1, 3, side, side]) });
    const elapsed = Math.round(performance.now() - start);
    try {
      const blob = await maskImage(output.logits.data, width, height);
      self.postMessage({ blob, elapsed, backend, fallbackReason });
    } finally {
      output.logits.dispose();
    }
  } catch (error) {
    self.postMessage({ error: error.message || String(error) });
  }
};
