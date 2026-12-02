const file = document.querySelector("#file");
const sample = document.querySelector("#sample");
const run = document.querySelector("#run");
const cancel = document.querySelector("#cancel");
const input = document.querySelector("#input-image");
const mask = document.querySelector("#mask");
const placeholder = document.querySelector("#placeholder");
const download = document.querySelector("#download");
const nameLabel = document.querySelector("#filename");
const status = document.querySelector("#status");

let current = null;
let inputUrl = null;
let maskUrl = null;

function showImage(blob, name) {
  if (inputUrl) URL.revokeObjectURL(inputUrl);
  if (maskUrl) URL.revokeObjectURL(maskUrl);
  current = blob;
  inputUrl = URL.createObjectURL(blob);
  maskUrl = null;
  input.src = inputUrl;
  nameLabel.textContent = name;
  mask.hidden = true;
  mask.removeAttribute("src");
  download.hidden = true;
  download.removeAttribute("href");
  placeholder.hidden = false;
  status.textContent = "";
}

function busy(active) {
  file.disabled = active;
  sample.disabled = active;
  run.disabled = active || !current;
}

async function loadSample() {
  busy(true);
  try {
    const response = await fetch("sample.jpg");
    if (!response.ok) throw new Error("The sample image could not be loaded.");
    showImage(await response.blob(), "Sample image");
  } catch (error) {
    status.textContent = error.message;
  } finally {
    busy(false);
  }
}

file.addEventListener("change", () => {
  const selected = file.files[0];
  file.value = "";
  if (!selected) return;
  if (selected.size > 16 * 1024 * 1024) {
    status.textContent = "Choose an image under 16 MiB.";
    return;
  }
  showImage(selected, selected.name);
  busy(false);
});
sample.addEventListener("click", loadSample);
let worker;
function inferenceWorker() {
  const active = new Worker("inference.mjs", { type: "module" });
  worker = active;
  active.addEventListener("message", ({ data }) => {
    if (worker !== active) return;
    if (data.status) {
      status.textContent = data.status;
      return;
    }
    if (data.error) {
      status.textContent = data.error;
      cancel.hidden = true;
      active.terminate();
      worker = null;
      busy(false);
      return;
    }
    if (maskUrl) URL.revokeObjectURL(maskUrl);
    maskUrl = URL.createObjectURL(data.blob);
    mask.src = maskUrl;
    mask.hidden = false;
    placeholder.hidden = true;
    download.href = maskUrl;
    download.hidden = false;
    const backend = data.fallbackReason ? `${data.backend} (${data.fallbackReason})` : data.backend;
    status.textContent = `Mask ready · ${data.elapsed} ms inference · ${backend}`;
    cancel.hidden = true;
    busy(false);
  });
  active.addEventListener("error", () => {
    if (worker !== active) return;
    status.textContent = "Browser inference could not start. See the browser console for details.";
    active.terminate();
    worker = null;
    cancel.hidden = true;
    busy(false);
  });
  return active;
}

run.addEventListener("click", () => {
  if (!current) return;
  busy(true);
  cancel.hidden = false;
  status.textContent = "Preparing image…";
  try {
    (worker || inferenceWorker()).postMessage(current);
  } catch (error) {
    status.textContent = error.message;
    cancel.hidden = true;
    busy(false);
  }
});
cancel.addEventListener("click", () => {
  worker?.terminate();
  worker = null;
  cancel.hidden = true;
  status.textContent = "Mask generation canceled.";
  busy(false);
});
loadSample();
