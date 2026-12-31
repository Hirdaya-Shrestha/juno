// UI controller for the juno live demo.
import { createWakeWord } from './wakeword.js';

const ORT_VERSION = '1.31.1';
const ORT_CDN = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
const TARGET_RATE = 16000;

// Feature models ship with openWakeWord (Apache-2.0) and are served with CORS enabled.
const FEATURE_MODELS = [
  ['melspectrogram.onnx', 'https://media.githubusercontent.com/media/dscripka/openWakeWord/v0.5.1/openwakeword/resources/models/melspectrogram.onnx'],
  ['embedding_model.onnx', 'https://media.githubusercontent.com/media/dscripka/openWakeWord/v0.5.1/openwakeword/resources/models/embedding_model.onnx'],
];
// The trained wake word lives in this repo; raw.githubusercontent is the local-dev fallback.
const WAKE_WORD_SOURCES = [
  './models/oyee_juno.onnx',
  'https://raw.githubusercontent.com/Hirdaya-Shrestha/juno/main/models/oyee_juno.onnx',
];

const TRACE_SECONDS = 15;
const WARMUP_MS = 1600; // the classifier needs ~1.3 s of embedding history
const DETECT_DEBOUNCE_MS = 1500;

const $ = (id) => document.getElementById(id);
const consoleEl = $('console');
const scoreValue = $('scoreValue');
const meterFill = $('meterFill');
const meterThreshold = $('meterThreshold');
const trace = $('trace');
const micBtn = $('micBtn');
const micLabel = $('micLabel');
const resetBtn = $('resetBtn');
const thresholdInput = $('threshold');
const thresholdValue = $('thresholdValue');
const statusEl = $('status');
const liveLabel = $('liveLabel');
const logEl = $('log');

let ww = null;
let threshold = 0.5;
let listening = false;
let startedAt = 0;
let lastDetect = 0;
let latestScore = 0;
let history = []; // {t, s}
let queue = [];
let draining = false;
let audioCtx = null;
let stream = null;
let workletNode = null;

function setStatus(text, isError = false) {
  statusEl.textContent = text;
  statusEl.classList.toggle('error', isError);
}

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = src;
    s.onload = resolve;
    s.onerror = () => reject(new Error(`Could not load ${src}`));
    document.head.appendChild(s);
  });
}

async function fetchBytes(url, label, onProgress) {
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

async function fetchFirstAvailable(urls, label, onProgress) {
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

async function boot() {
  try {
    setStatus('Loading ONNX Runtime…');
    if (!window.ort) await loadScript(`${ORT_CDN}ort.min.js`);
    window.ort.env.wasm.wasmPaths = ORT_CDN;
    window.ort.env.wasm.numThreads = 1; // GitHub Pages is not cross-origin isolated

    setStatus('Loading wake-word model…');
    const wakeWord = await fetchFirstAvailable(WAKE_WORD_SOURCES, 'oyee_juno.onnx', (p) =>
      setStatus(`Loading wake-word model… ${Math.round(p * 100)}%`)
    );

    const loaded = {};
    for (const [name, url] of FEATURE_MODELS) {
      loaded[name] = await fetchBytes(url, name, (p) =>
        setStatus(`Loading ${name}… ${Math.round(p * 100)}%`)
      );
    }

    setStatus('Building inference sessions…');
    ww = await createWakeWord({
      ort: window.ort,
      melspectrogram: loaded['melspectrogram.onnx'],
      embedding: loaded['embedding_model.onnx'],
      wakeWord,
    });

    micBtn.disabled = false;
    micLabel.textContent = 'start listening';
    setStatus('Ready — press start, then say “oyee juno”.');
    requestAnimationFrame(render);
  } catch (err) {
    console.error(err);
    setStatus(`Failed to load: ${err.message}`, true);
    micLabel.textContent = 'unavailable';
  }
}

/* ------------------------------ microphone ------------------------------ */

const WORKLET_SRC = `
class JunoCapture extends AudioWorkletProcessor {
  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (channel && channel.length) this.port.postMessage(new Float32Array(channel));
    return true;
  }
}
registerProcessor('juno-capture', JunoCapture);
`;

function toInt16(f32) {
  const out = new Int16Array(f32.length);
  for (let i = 0; i < f32.length; i++) {
    const s = Math.max(-1, Math.min(1, f32[i]));
    out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  return out;
}

function resample(f32, fromRate) {
  if (fromRate === TARGET_RATE) return f32;
  const ratio = fromRate / TARGET_RATE;
  const out = new Float32Array(Math.floor(f32.length / ratio));
  for (let i = 0; i < out.length; i++) {
    const pos = i * ratio;
    const lo = Math.floor(pos);
    const hi = Math.min(lo + 1, f32.length - 1);
    out[i] = f32[lo] + (f32[hi] - f32[lo]) * (pos - lo);
  }
  return out;
}

function enqueue(samples) {
  // Keep latency bounded: if inference falls behind, drop the oldest audio.
  if (queue.length > 6) queue.splice(0, queue.length - 2);
  queue.push(samples);
  drain();
}

async function drain() {
  if (draining) return;
  draining = true;
  while (queue.length && listening) {
    const f32 = resample(queue.shift(), audioCtx.sampleRate);
    try {
      latestScore = await ww.processChunk(toInt16(f32));
    } catch (err) {
      console.error(err);
      setStatus(`Inference error: ${err.message}`, true);
      break;
    }
    history.push({ t: performance.now(), s: latestScore });
  }
  draining = false;
}

async function startListening() {
  setStatus('Requesting microphone…');
  stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
  });
  audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: TARGET_RATE });
  await audioCtx.resume();
  await audioCtx.audioWorklet.addModule(
    URL.createObjectURL(new Blob([WORKLET_SRC], { type: 'text/javascript' }))
  );

  const source = audioCtx.createMediaStreamSource(stream);
  workletNode = new AudioWorkletNode(audioCtx, 'juno-capture');
  workletNode.port.onmessage = (e) => {
    if (listening) enqueue(e.data);
  };
  const mute = audioCtx.createGain();
  mute.gain.value = 0;
  source.connect(workletNode).connect(mute).connect(audioCtx.destination);

  listening = true;
  startedAt = performance.now();
  lastDetect = 0;
  latestScore = 0;
  history = [];
  ww.reset();
  consoleEl.classList.add('listening');
  liveLabel.textContent = 'listening';
  micLabel.textContent = 'stop';
  setStatus('Listening — say “oyee juno”.');
}

async function stopListening() {
  listening = false;
  queue = [];
  if (workletNode) workletNode.port.onmessage = null;
  if (stream) stream.getTracks().forEach((t) => t.stop());
  if (audioCtx) await audioCtx.close();
  stream = null;
  audioCtx = null;
  workletNode = null;
  consoleEl.classList.remove('listening', 'detecting');
  liveLabel.textContent = 'standby';
  micLabel.textContent = 'start listening';
  setStatus('Stopped.');
}

/* ------------------------------- detection ------------------------------ */

function beep() {
  const now = audioCtx.currentTime;
  const osc = audioCtx.createOscillator();
  const gain = audioCtx.createGain();
  osc.type = 'sine';
  osc.frequency.setValueAtTime(660, now);
  osc.frequency.exponentialRampToValueAtTime(1180, now + 0.18);
  gain.gain.setValueAtTime(0.0001, now);
  gain.gain.exponentialRampToValueAtTime(0.12, now + 0.02);
  gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.35);
  osc.connect(gain).connect(audioCtx.destination);
  osc.start(now);
  osc.stop(now + 0.4);
}

function onDetect(score) {
  const list = logEl.querySelector('ul') || (() => {
    logEl.innerHTML = '<ul></ul>';
    return logEl.querySelector('ul');
  })();
  const empty = logEl.querySelector('.log-empty');
  if (empty) empty.remove();

  const item = document.createElement('li');
  const time = document.createElement('time');
  time.textContent = new Date().toLocaleTimeString();
  const text = document.createElement('span');
  text.textContent = `“oyee juno” detected — ${score.toFixed(3)}`;
  item.append(text, time);
  list.prepend(item);
  while (list.children.length > 5) list.lastChild.remove();

  consoleEl.classList.add('detecting');
  setTimeout(() => consoleEl.classList.remove('detecting'), 900);
  if (audioCtx) beep();
}

function checkDetection(now) {
  if (!listening || latestScore < threshold) return;
  if (now - startedAt < WARMUP_MS) return;
  if (now - lastDetect < DETECT_DEBOUNCE_MS) return;
  lastDetect = now;
  onDetect(latestScore);
}

/* -------------------------------- render -------------------------------- */

function drawTrace(now) {
  const dpr = window.devicePixelRatio || 1;
  const width = trace.clientWidth;
  const height = trace.clientHeight;
  if (trace.width !== width * dpr || trace.height !== height * dpr) {
    trace.width = width * dpr;
    trace.height = height * dpr;
  }
  const ctx = trace.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);

  // threshold line
  const ty = height * (1 - threshold);
  ctx.strokeStyle = 'rgba(228, 241, 232, 0.45)';
  ctx.setLineDash([5, 5]);
  ctx.beginPath();
  ctx.moveTo(0, ty);
  ctx.lineTo(width, ty);
  ctx.stroke();
  ctx.setLineDash([]);

  const points = history.filter((p) => now - p.t < TRACE_SECONDS * 1000);
  if (points.length < 2) return;

  const x = (p) => width * (1 - (now - p.t) / (TRACE_SECONDS * 1000));
  const y = (p) => height * (1 - p.s);

  ctx.beginPath();
  ctx.moveTo(x(points[0]), height);
  for (const p of points) ctx.lineTo(x(p), y(p));
  ctx.lineTo(x(points[points.length - 1]), height);
  ctx.closePath();
  const grad = ctx.createLinearGradient(0, 0, 0, height);
  grad.addColorStop(0, 'rgba(124, 255, 155, 0.28)');
  grad.addColorStop(1, 'rgba(124, 255, 155, 0.02)');
  ctx.fillStyle = grad;
  ctx.fill();

  ctx.beginPath();
  points.forEach((p, i) => (i ? ctx.lineTo(x(p), y(p)) : ctx.moveTo(x(p), y(p))));
  ctx.strokeStyle = '#7cff9b';
  ctx.lineWidth = 1.6;
  ctx.shadowColor = 'rgba(124, 255, 155, 0.8)';
  ctx.shadowBlur = 7;
  ctx.stroke();
  ctx.shadowBlur = 0;

  const last = points[points.length - 1];
  ctx.beginPath();
  ctx.arc(x(last), y(last), 3, 0, Math.PI * 2);
  ctx.fillStyle = last.s >= threshold ? '#ffb86b' : '#7cff9b';
  ctx.fill();
}

function render(now) {
  const shown = listening || latestScore > 0 ? latestScore : null;
  scoreValue.textContent = shown === null ? '—.—' : shown.toFixed(3);
  scoreValue.classList.toggle('hot', shown !== null && shown >= threshold);
  meterFill.style.width = `${(shown || 0) * 100}%`;
  meterFill.classList.toggle('hot', shown !== null && shown >= threshold);

  if (listening && now - startedAt < WARMUP_MS) {
    setStatus('Listening — warming up the feature buffer…');
  } else if (listening && statusEl.textContent.startsWith('Listening — warming')) {
    setStatus('Listening — say “oyee juno”.');
  }

  checkDetection(now);
  drawTrace(now);
  requestAnimationFrame(render);
}

/* -------------------------------- wiring -------------------------------- */

micBtn.addEventListener('click', async () => {
  micBtn.disabled = true;
  try {
    if (listening) {
      await stopListening();
    } else {
      await startListening();
    }
  } catch (err) {
    console.error(err);
    setStatus(
      err.name === 'NotAllowedError'
        ? 'Microphone permission denied — allow access and try again.'
        : `Microphone error: ${err.message}`,
      true
    );
    if (stream) stream.getTracks().forEach((t) => t.stop());
    if (audioCtx) audioCtx.close().catch(() => {});
    listening = false;
    consoleEl.classList.remove('listening');
    liveLabel.textContent = 'standby';
  } finally {
    micBtn.disabled = false;
  }
});

resetBtn.addEventListener('click', () => {
  if (!ww) return;
  ww.reset();
  history = [];
  latestScore = 0;
  setStatus(listening ? 'History cleared — listening.' : 'History cleared.');
});

thresholdInput.addEventListener('input', () => {
  threshold = Number(thresholdInput.value);
  thresholdValue.textContent = threshold.toFixed(2);
  meterThreshold.style.left = `${threshold * 100}%`;
});

boot();
