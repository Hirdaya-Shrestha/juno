// Microphone capture: 16 kHz mono audio handed to a callback as int16 chunks.
// Shared by the wake-word demos so both use identical capture behaviour.
import { TARGET_RATE } from './runtime.js';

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

export function toInt16(f32) {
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

/**
 * Open the microphone and stream 16 kHz int16 chunks into `onAudio`.
 * Browser audio processing is left off: the models were trained on raw audio.
 *
 * @param {(samples: Int16Array) => (Promise<void>|void)} onAudio
 * @returns {Promise<{audioContext: AudioContext, stop: () => Promise<void>}>}
 */
export async function createMicCapture(onAudio) {
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
  } catch (err) {
    err.message =
      err.name === 'NotAllowedError'
        ? 'Microphone permission denied — allow access and try again.'
        : `Microphone error: ${err.message}`;
    throw err;
  }

  const audioContext = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: TARGET_RATE });
  try {
    await audioContext.resume();
    await audioContext.audioWorklet.addModule(
      URL.createObjectURL(new Blob([WORKLET_SRC], { type: 'text/javascript' }))
    );
  } catch (err) {
    stream.getTracks().forEach((t) => t.stop());
    await audioContext.close().catch(() => {});
    throw err;
  }

  const source = audioContext.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(audioContext, 'juno-capture');
  const mute = audioContext.createGain();
  mute.gain.value = 0;
  source.connect(node).connect(mute).connect(audioContext.destination);

  let queue = [];
  let draining = false;
  let active = true;

  async function drain() {
    if (draining) return;
    draining = true;
    while (queue.length && active) {
      const f32 = resample(queue.shift(), audioContext.sampleRate);
      try {
        await onAudio(toInt16(f32));
      } catch (err) {
        console.error(err);
        break;
      }
    }
    draining = false;
  }

  node.port.onmessage = (e) => {
    if (!active) return;
    // Keep latency bounded: if inference falls behind, drop the oldest audio.
    if (queue.length > 6) queue.splice(0, queue.length - 2);
    queue.push(e.data);
    drain();
  };

  return {
    audioContext,
    async stop() {
      active = false;
      queue = [];
      node.port.onmessage = null;
      stream.getTracks().forEach((t) => t.stop());
      await audioContext.close().catch(() => {});
    },
  };
}

/** Short confirmation chirp, sliding up from `freq`. */
export function beep(audioContext, freq = 660) {
  if (!audioContext) return;
  const now = audioContext.currentTime;
  const osc = audioContext.createOscillator();
  const gain = audioContext.createGain();
  osc.type = 'sine';
  osc.frequency.setValueAtTime(freq, now);
  osc.frequency.exponentialRampToValueAtTime(freq * 1.78, now + 0.18);
  gain.gain.setValueAtTime(0.0001, now);
  gain.gain.exponentialRampToValueAtTime(0.12, now + 0.02);
  gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.35);
  osc.connect(gain).connect(audioContext.destination);
  osc.start(now);
  osc.stop(now + 0.4);
}
