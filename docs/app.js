// UI controller for the juno live demo.
import { createWakeWord } from './wakeword.js';
import { loadOrt, fetchFeatureModels, fetchWakeWord } from './runtime.js';
import { createMicCapture, beep } from './mic.js';

const TRACE_SECONDS = 15;
const WARMUP_MS = 1600; // the classifier needs ~1.3 s of embedding history
const DETECT_DEBOUNCE_MS = 1500;
const WAKE_WORD = 'oyee_juno';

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
let mic = null;

function setStatus(text, isError = false) {
  statusEl.textContent = text;
  statusEl.classList.toggle('error', isError);
}

async function boot() {
  try {
    setStatus('Loading ONNX Runtime…');
    await loadOrt();

    setStatus('Loading wake-word model…');
    const wakeWord = await fetchWakeWord(WAKE_WORD, (p) =>
      setStatus(`Loading wake-word model… ${Math.round(p * 100)}%`)
    );

    const features = await fetchFeatureModels((name, p) =>
      setStatus(`Loading ${name}… ${Math.round(p * 100)}%`)
    );

    setStatus('Building inference sessions…');
    ww = await createWakeWord({
      ort: window.ort,
      ...features,
      wakeWords: { [WAKE_WORD]: wakeWord },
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

async function startListening() {
  setStatus('Requesting microphone…');
  latestScore = 0;
  history = [];
  ww.reset();

  mic = await createMicCapture(async (samples) => {
    const scores = await ww.processChunk(samples);
    latestScore = scores[WAKE_WORD];
    history.push({ t: performance.now(), s: latestScore });
  });

  listening = true;
  startedAt = performance.now();
  lastDetect = 0;
  consoleEl.classList.add('listening');
  liveLabel.textContent = 'listening';
  micLabel.textContent = 'stop';
  setStatus('Listening — say “oyee juno”.');
}

async function stopListening() {
  listening = false;
  if (mic) await mic.stop();
  mic = null;
  consoleEl.classList.remove('listening', 'detecting');
  liveLabel.textContent = 'standby';
  micLabel.textContent = 'start listening';
  setStatus('Stopped.');
}

/* ------------------------------- detection ------------------------------ */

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
  beep(mic && mic.audioContext);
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
    setStatus(err.message, true);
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
