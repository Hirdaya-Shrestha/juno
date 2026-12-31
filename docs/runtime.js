// Shared loaders for the demo pages: ONNX Runtime Web and the model files.
export const ORT_VERSION = '1.31.1';
export const ORT_CDN = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
export const TARGET_RATE = 16000; // the models expect 16 kHz audio

// Feature models ship with openWakeWord (Apache-2.0) and are served with CORS enabled.
export const FEATURE_MODELS = [
  ['melspectrogram.onnx', 'https://media.githubusercontent.com/media/dscripka/openWakeWord/v0.5.1/openwakeword/resources/models/melspectrogram.onnx'],
  ['embedding_model.onnx', 'https://media.githubusercontent.com/media/dscripka/openWakeWord/v0.5.1/openwakeword/resources/models/embedding_model.onnx'],
];

// A wake word lives in this repo; raw.githubusercontent is the local-dev fallback.
export const wakeWordSources = (name) => [
  `./models/${name}.onnx`,
  `https://raw.githubusercontent.com/Hirdaya-Shrestha/juno/main/models/${name}.onnx`,
];

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = src;
    s.onload = resolve;
    s.onerror = () => reject(new Error(`Could not load ${src}`));
    document.head.appendChild(s);
  });
}

/** Load ONNX Runtime Web (UMD build) and configure its WASM runtime. */
export async function loadOrt() {
  if (!window.ort) await loadScript(`${ORT_CDN}ort.min.js`);
  window.ort.env.wasm.wasmPaths = ORT_CDN;
  window.ort.env.wasm.numThreads = 1; // GitHub Pages is not cross-origin isolated
  return window.ort;
}

export async function fetchBytes(url, label, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${label}: HTTP ${res.status}`);
  const total = Number(res.headers.get('content-length')) || 0;
  if (!res.body) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const parts = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    received += value.length;
    if (onProgress && total) onProgress(received / total);
  }
  const out = new Uint8Array(received);
  let offset = 0;
  for (const part of parts) {
    out.set(part, offset);
    offset += part.length;
  }
  return out;
}

export async function fetchFirstAvailable(urls, label, onProgress) {
  let lastError;
  for (const url of urls) {
    try {
      return await fetchBytes(url, label, onProgress);
    } catch (err) {
      lastError = err;
    }
  }
  throw lastError;
}

/** Fetch the two shared openWakeWord feature models. */
export async function fetchFeatureModels(onProgress) {
  const loaded = {};
  for (const [name, url] of FEATURE_MODELS) {
    loaded[name] = await fetchBytes(url, name, (p) => onProgress && onProgress(name, p));
  }
  return {
    melspectrogram: loaded['melspectrogram.onnx'],
    embedding: loaded['embedding_model.onnx'],
  };
}

/** Fetch one trained wake-word model from the repository. */
export function fetchWakeWord(name, onProgress) {
  return fetchFirstAvailable(wakeWordSources(name), `${name}.onnx`, onProgress);
}
