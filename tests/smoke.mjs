// End-to-end smoke test of the browser demo pipeline (docs/wakeword.js), run with
// onnxruntime-node so the exact code shipped to GitHub Pages is what gets tested.
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import ort from 'onnxruntime-node';
import { createWakeWord } from '../docs/wakeword.js';
import { fetchFeatureModels } from '../docs/runtime.js';

const MODEL_NAMES = ['red', 'blue', 'green', 'oyee_juno'];
const CHUNK = 1280; // 80 ms

function assert(condition, message) {
  if (!condition) {
    console.error(`FAIL: ${message}`);
    process.exit(1);
  }
}

function readModel(name) {
  const path = fileURLToPath(new URL(`../models/${name}.onnx`, import.meta.url));
  return new Uint8Array(fs.readFileSync(path));
}

// Deterministic test signal: quiet noise floor plus amplitude-modulated tone bursts,
// so the classifier output actually moves instead of sitting at a constant zero.
function testAudio(seconds) {
  const n = seconds * 16000;
  const out = new Int16Array(n);
  let seed = 0x2f6e2b1;
  const rand = () => {
    seed ^= seed << 13;
    seed ^= seed >>> 17;
    seed ^= seed << 5;
    return ((seed >>> 0) / 0xffffffff) * 2 - 1;
  };
  for (let i = 0; i < n; i++) out[i] = Math.round(rand() * 300);
  for (const [start, freq] of [[1.5, 440], [3.0, 880], [4.5, 330]]) {
    const i0 = Math.floor(start * 16000);
    const len = Math.floor(0.9 * 16000);
    for (let i = 0; i < len && i0 + i < n; i++) {
      const env = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / len);
      out[i0 + i] += Math.round(8000 * env * Math.sin((2 * Math.PI * freq * i) / 16000));
    }
  }
  return out;
}

const features = await fetchFeatureModels();
const detector = await createWakeWord({
  ort,
  ...features,
  wakeWords: Object.fromEntries(MODEL_NAMES.map((name) => [name, readModel(name)])),
});

const audio = testAudio(6);
const scores = [];
for (let i = 0; i + CHUNK <= audio.length; i += CHUNK) {
  scores.push(await detector.processChunk(audio.subarray(i, i + CHUNK)));
}

assert(scores.length === Math.floor(audio.length / CHUNK), `expected ${Math.floor(audio.length / CHUNK)} scores, got ${scores.length}`);
for (const name of MODEL_NAMES) {
  const values = scores.map((s) => s[name]);
  assert(
    values.every((s) => Number.isFinite(s) && s >= 0 && s <= 1),
    `${name}: scores must be finite probabilities in [0, 1]`
  );
  assert(
    values.slice(16).some((s) => s > 0),
    `${name}: expected a non-zero score after the feature buffer warmed up`
  );
}

const range = (name) => {
  const values = scores.map((s) => s[name]);
  return `[${Math.min(...values).toFixed(4)}, ${Math.max(...values).toFixed(4)}]`;
};
console.log(
  `ok: ${scores.length} frames x ${MODEL_NAMES.length} models — ` +
    MODEL_NAMES.map((n) => `${n} ${range(n)}`).join(', ')
);
