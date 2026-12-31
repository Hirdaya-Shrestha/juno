// Colour-bulb section of the demo page: three wake-word models, one bulb.
// The page controller owns the microphone and the shared inference pipeline;
// this module only renders scores, lights the bulb and handles its own controls.
import { beep } from './mic.js';

const COLOURS = ['red', 'blue', 'green'];
const HEX = { red: '#ef4444', blue: '#3b82f6', green: '#22c55e' };
const CHIRP = { red: 523, blue: 659, green: 784 };
const DETECT_DEBOUNCE_MS = 2500; // re-trigger the same colour at most every 2.5 s
const CYCLE_MS = 1600;

/**
 * @param {object} opts
 * @param {() => void} opts.onReset  reset the shared pipeline (bulb's reset button)
 * @param {() => (AudioContext|null)} opts.getAudioContext  context for the beep
 */
export function initBulb({ onReset, getAudioContext }) {
  const $ = (id) => document.getElementById(id);
  const stage = $('bulbStage');
  const badgeLabel = $('bulbBadgeLabel');
  const hintEl = $('bulbHint');
  const liveBadge = $('bulbLive');
  const liveLabel = $('bulbLiveLabel');
  const micBtn = $('bulbMicBtn');
  const micLabel = $('bulbMicLabel');
  const cycleBtn = $('bulbCycleBtn');
  const thresholdInput = $('bulbThreshold');
  const thresholdValue = $('bulbThresholdValue');
  const statusEl = $('bulbStatus');
  const logEl = $('bulbLog');
  const chips = Object.fromEntries(
    COLOURS.map((name) => [name, document.querySelector(`.chip[data-name="${name}"]`)])
  );

  let listening = false;
  let litColour = null;
  let cycleTimer = null;
  let cycleIndex = 0;
  let latest = { red: 0, blue: 0, green: 0 };
  const lastDetect = { red: 0, blue: 0, green: 0 };

  const threshold = () => Number(thresholdInput.value);
  const chirp = (name) => beep(getAudioContext(), CHIRP[name]);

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
    chirp(name);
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
      chirp(name);
    };
    step();
    cycleTimer = setInterval(step, CYCLE_MS);
    setStatus('Cycling colours — press stop to end.');
  }

  /* -------------------------------- wiring -------------------------------- */

  cycleBtn.addEventListener('click', toggleCycle);

  thresholdInput.addEventListener('input', () => {
    thresholdValue.textContent = threshold().toFixed(2);
  });

  $('bulbResetBtn').addEventListener('click', () => {
    onReset();
    latest = { red: 0, blue: 0, green: 0 };
    dimBulb();
    setStatus(listening ? 'History cleared — listening.' : 'History cleared.');
  });

  for (const name of COLOURS) {
    chips[name].addEventListener('click', () => {
      if (cycleTimer) toggleCycle();
      lightUp(name, 'preview');
      addLog(name, 1);
      chirp(name);
    });
  }

  document.addEventListener('visibilitychange', () => {
    if (document.hidden && cycleTimer) toggleCycle();
  });

  return {
    setStatus,

    ready() {
      micBtn.disabled = false;
      cycleBtn.disabled = false;
      micLabel.textContent = 'start listening';
      setStatus('Ready — press start, then say a colour out loud.');
      requestAnimationFrame(renderLoop);
    },

    fail(message) {
      setStatus(message, true);
      micLabel.textContent = 'unavailable';
    },

    setListening(value) {
      listening = value;
      liveBadge.classList.toggle('listening', value);
      liveLabel.textContent = value ? 'listening' : 'standby';
      badgeLabel.textContent = value ? 'listening' : litColour ? `lit · ${litColour}` : 'standby';
      micLabel.textContent = value ? 'stop' : 'start listening';
      cycleBtn.disabled = value;
      if (value) setStatus('Listening — say “red”, “blue” or “green”.');
    },

    /** Feed the scores of every classifier after each inference chunk. */
    onScores(scores) {
      latest = scores;
      if (!listening) return;
      const now = performance.now();
      for (const name of COLOURS) {
        if (scores[name] >= threshold() && now - lastDetect[name] > DETECT_DEBOUNCE_MS) {
          lastDetect[name] = now;
          onDetect(name, scores[name]);
        }
      }
    },
  };
}
