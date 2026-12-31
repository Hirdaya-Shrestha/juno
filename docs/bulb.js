// UI controller for the juno colour-bulb demo: three wake-word models, one bulb.
import { createWakeWord } from './wakeword.js';
import { loadOrt, fetchFeatureModels, fetchWakeWord } from './runtime.js';
import { createMicCapture, beep } from './mic.js';

const COLOURS = ['red', 'blue', 'green'];
const HEX = { red: '#ef4444', blue: '#3b82f6', green: '#22c55e' };
const DETECT_DEBOUNCE_MS = 2500; // re-trigger the same colour at most every 2.5 s
const CYCLE_MS = 1600;

const $ = (id) => document.getElementById(id);
const stage = $('stage');
const statusEl = $('status');
const logEl = $('log');
const micBtn = $('micBtn');
const micLabel = $('micLabel');
const cycleBtn = $('cycleBtn');
const thresholdInput = $('threshold');
const thresholdValue = $('thresholdValue');
const hintEl = $('hint');
const badgeLabel = $('badgeLabel');
const liveBadge = $('liveBadge');
const liveLabel = $('liveLabel');

const chips = Object.fromEntries(
  COLOURS.map((name) => [name, document.querySelector(`.chip[data-name="${name}"]`)])
);

let ww = null;
let mic = null;
let listening = false;
let latest = { red: 0, blue: 0, green: 0 };
const lastDetect = { red: 0, blue: 0, green: 0 };
let litColour = null;
let cycleTimer = null;
let cycleIndex = 0;

const threshold = () => Number(thresholdInput.value);

/* --------------------------------- helpers -------------------------------- */

function setStatus(text, isError = false) {
  statusEl.textContent = text;
  statusEl.classList.toggle('error', isError);
}

function setHint(text) {
  hintEl.textContent = text;
}

function lightUp(name, source) {
  litColour = name;
  stage.style.setProperty('--bulb-color', HEX[name]);
  stage.classList.add('lit');
  badgeLabel.textContent = source === 'preview' ? `preview · ${name}` : `lit · ${name}`;
  setHint(`“${name}” detected — say another colour to change it`);
}

function dimBulb() {
  litColour = null;
  stage.classList.remove('lit');
  badgeLabel.textContent = listening ? 'listening' : 'standby';
  setHint('say “red”, “blue” or “green”');
}

function addLog(name, score) {
  const empty = logEl.querySelector('.log-empty');
  if (empty) empty.remove();
  const line = document.createElement('p');
  line.className = 'log-line';
  line.style.setProperty('--c', HEX[name]);
  const time = new Date().toLocaleTimeString([], { hour12: false });
  line.innerHTML = `<b>${name}</b><span>${score.toFixed(3)}</span><time>${time}</time>`;
  logEl.prepend(line);
  while (logEl.children.length > 24) logEl.lastChild.remove();
}

function onDetect(name, score) {
  addLog(name, score);
  beep(mic && mic.audioContext, { red: 523, blue: 659, green: 784 }[name]);
  lightUp(name, 'voice');
}

function renderScores() {
  for (const name of COLOURS) {
    const score = latest[name];
    const chip = chips[name];
    chip.querySelector('.chip-score').textContent = score.toFixed(3);
    chip.querySelector('.chip-bar i').style.width = `${Math.min(100, score * 100)}%`;
    chip.classList.toggle('hot', listening && score >= threshold());
  }
}

function renderLoop() {
  renderScores();
  requestAnimationFrame(renderLoop);
}

/* ---------------------------------- boot ---------------------------------- */

async function boot() {
  try {
    setStatus('Loading ONNX Runtime…');
    await loadOrt();

    const features = await fetchFeatureModels((name, p) =>
      setStatus(`Loading ${name}… ${Math.round(p * 100)}%`)
    );

    const wakeWords = {};
    for (const name of COLOURS) {
      setStatus(`Loading ${name}.onnx…`);
      wakeWords[name] = await fetchWakeWord(name, (p) =>
        setStatus(`Loading ${name}.onnx… ${Math.round(p * 100)}%`)
      );
    }

    setStatus('Building inference sessions…');
    ww = await createWakeWord({ ort: window.ort, ...features, wakeWords });

    micBtn.disabled = false;
    cycleBtn.disabled = false;
    micLabel.textContent = 'start listening';
    setStatus('Ready — press start, then say a colour out loud.');
    requestAnimationFrame(renderLoop);
  } catch (err) {
    console.error(err);
    setStatus(`Failed to load: ${err.message}`, true);
    micLabel.textContent = 'unavailable';
  }
}

/* ------------------------------- microphone ------------------------------- */

async function startListening() {
  setStatus('Requesting microphone…');
  latest = { red: 0, blue: 0, green: 0 };
  ww.reset();

  mic = await createMicCapture(async (samples) => {
    const scores = await ww.processChunk(samples);
    latest = scores;
    const now = performance.now();
    for (const name of COLOURS) {
      if (scores[name] >= threshold() && now - lastDetect[name] > DETECT_DEBOUNCE_MS) {
        lastDetect[name] = now;
        onDetect(name, scores[name]);
      }
    }
  });

  listening = true;
  liveBadge.classList.add('listening');
  liveLabel.textContent = 'listening';
  badgeLabel.textContent = 'listening';
  micLabel.textContent = 'stop';
  cycleBtn.disabled = true;
  setStatus('Listening — say “red”, “blue” or “green”.');
}

async function stopListening() {
  listening = false;
  if (mic) await mic.stop();
  mic = null;
  liveBadge.classList.remove('listening');
  liveLabel.textContent = 'standby';
  badgeLabel.textContent = litColour ? `lit · ${litColour}` : 'standby';
  micLabel.textContent = 'start listening';
  cycleBtn.disabled = false;
  setStatus(litColour ? `Stopped — bulb stays “${litColour}”.` : 'Stopped.');
}

/* ---------------------------- mic-free preview ---------------------------- */

function toggleCycle() {
  if (cycleTimer) {
    clearInterval(cycleTimer);
    cycleTimer = null;
    cycleBtn.textContent = 'cycle colours';
    setStatus(litColour ? `Stopped — bulb stays “${litColour}”.` : 'Stopped.');
    return;
  }
  cycleBtn.textContent = 'stop cycling';
  const step = () => {
    const name = COLOURS[cycleIndex++ % COLOURS.length];
    lightUp(name, 'preview');
    addLog(name, 1);
    beep(mic && mic.audioContext, { red: 523, blue: 659, green: 784 }[name]);
  };
  step();
  cycleTimer = setInterval(step, CYCLE_MS);
  setStatus('Cycling colours — press stop to end.');
}

/* -------------------------------- wiring ---------------------------------- */

micBtn.addEventListener('click', async () => {
  if (listening) {
    await stopListening();
    return;
  }
  try {
    await startListening();
  } catch (err) {
    console.error(err);
    setStatus(err.message, true);
    listening = false;
    liveBadge.classList.remove('listening');
    liveLabel.textContent = 'standby';
    micLabel.textContent = 'start listening';
  }
});

cycleBtn.addEventListener('click', toggleCycle);

thresholdInput.addEventListener('input', () => {
  thresholdValue.textContent = threshold().toFixed(2);
});

$('resetBtn').addEventListener('click', () => {
  if (ww) ww.reset();
  latest = { red: 0, blue: 0, green: 0 };
  dimBulb();
  setStatus(listening ? 'History cleared — listening.' : 'History cleared.');
});

for (const name of COLOURS) {
  chips[name].addEventListener('click', () => {
    if (cycleTimer) toggleCycle();
    lightUp(name, 'preview');
    addLog(name, 1);
    beep(mic && mic.audioContext, { red: 523, blue: 659, green: 784 }[name]);
  });
}

document.addEventListener('visibilitychange', () => {
  if (document.hidden && cycleTimer) toggleCycle();
});

boot();
