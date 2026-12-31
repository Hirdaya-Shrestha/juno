// Streaming wake-word pipeline: raw 16 kHz PCM -> mel -> speech embeddings -> classifiers.
// Faithful port of openWakeWord's AudioFeatures/Model streaming path (Apache-2.0).
// One shared feature stack feeds any number of wake-word classifiers.

const CHUNK = 1280; // 80 ms of 16 kHz audio, the streaming step
const MEL_CONTEXT = 160 * 3; // extra samples fed to the mel model per step
const MEL_WINDOW = 76; // mel frames per embedding input
const MEL_STEP = 8; // mel frames added per chunk
const MEL_FEATURES = 32; // fixed by the mel model
const EMBEDDING_FEATURES = 96; // fixed by the embedding model
const MEL_MAX_ROWS = 10 * 97; // ~10 s of mel history
const FEATURE_MAX_ROWS = 120; // ~10 s of embedding history
const FEATURE_FRAMES = 16; // frames consumed by the wake-word models
const RAW_MAX_SAMPLES = 160000; // 10 s of raw audio history

// Load an ONNX model from bytes (works in both browsers and Node).
async function createSession(ort, bytes) {
  return ort.InferenceSession.create(bytes);
}

/**
 * Create one or more wake-word detectors sharing a single feature pipeline.
 *
 * @param {object} opts
 * @param {object} opts.ort  An onnxruntime (web or node) module.
 * @param {Uint8Array} opts.melspectrogram  melspectrogram.onnx bytes.
 * @param {Uint8Array} opts.embedding       embedding_model.onnx bytes.
 * @param {Record<string, Uint8Array>} opts.wakeWords  Classifier name -> ONNX bytes.
 * @returns {Promise<{
 *   processChunk: (samples: Int16Array) => Promise<Record<string, number>>,
 *   reset: () => void
 * }>}
 */
export async function createWakeWord({ ort, melspectrogram, embedding, wakeWords }) {
  const [melSession, embeddingSession] = await Promise.all([
    createSession(ort, melspectrogram),
    createSession(ort, embedding),
  ]);
  const classifierSessions = await Promise.all(
    Object.entries(wakeWords).map(async ([name, bytes]) => [name, await createSession(ort, bytes)])
  );
  const melIn = melSession.inputNames[0];
  const melOut = melSession.outputNames[0];
  const embeddingIn = embeddingSession.inputNames[0];
  const embeddingOut = embeddingSession.outputNames[0];

  let raw = []; // int16 sample history
  let remainder = [];
  let accumulated = 0;
  // Mel history starts as padding, matching openWakeWord's np.ones((76, 32)).
  let melRows = Array.from({ length: MEL_WINDOW }, () => new Float32Array(MEL_FEATURES).fill(1));
  let featureRows = [];

  function bufferRaw(samples) {
    for (let i = 0; i < samples.length; i++) raw.push(samples[i]);
    // Trim in bulk so the history shift happens roughly once per second, not per chunk.
    if (raw.length >= RAW_MAX_SAMPLES + 2048) raw.splice(0, raw.length - RAW_MAX_SAMPLES);
  }

  async function streamingMel(nSamples) {
    const window = raw.slice(Math.max(0, raw.length - nSamples - MEL_CONTEXT));
    const input = new Float32Array(window.length);
    for (let i = 0; i < window.length; i++) input[i] = window[i]; // int16 values, as int the reference passes them
    const { [melOut]: output } = await melSession.run({
      [melIn]: new ort.Tensor('float32', input, [1, input.length]),
    });
    const frames = output.data.length / MEL_FEATURES;
    for (let f = 0; f < frames; f++) {
      const row = new Float32Array(MEL_FEATURES);
      for (let c = 0; c < MEL_FEATURES; c++) row[c] = output.data[f * MEL_FEATURES + c] / 10 + 2;
      melRows.push(row);
    }
    while (melRows.length > MEL_MAX_ROWS) melRows.shift();
  }

  async function embeddingFor(endRow) {
    const start = endRow - MEL_WINDOW;
    if (start < 0) return null;
    const window = new Float32Array(MEL_WINDOW * MEL_FEATURES);
    for (let r = 0; r < MEL_WINDOW; r++) window.set(melRows[start + r], r * MEL_FEATURES);
    const { [embeddingOut]: output } = await embeddingSession.run({
      [embeddingIn]: new ort.Tensor('float32', window, [1, MEL_WINDOW, MEL_FEATURES, 1]),
    });
    return Float32Array.from(output.data.slice(0, EMBEDDING_FEATURES));
  }

  // The 16-frame window is shared by every classifier, so build it once per chunk.
  function featureInput() {
    const input = new Float32Array(FEATURE_FRAMES * EMBEDDING_FEATURES);
    for (let r = 0; r < FEATURE_FRAMES; r++) {
      input.set(featureRows[featureRows.length - FEATURE_FRAMES + r], r * EMBEDDING_FEATURES);
    }
    return new ort.Tensor('float32', input, [1, FEATURE_FRAMES, EMBEDDING_FEATURES]);
  }

  async function scores() {
    const out = {};
    const ready = featureRows.length >= FEATURE_FRAMES; // not enough history yet
    const input = ready ? featureInput() : null;
    for (const [name, session] of classifierSessions) {
      if (!ready) {
        out[name] = 0;
        continue;
      }
      const { [session.outputNames[0]]: output } = await session.run({
        [session.inputNames[0]]: input,
      });
      out[name] = output.data[0];
    }
    return out;
  }

  return {
    /** Feed new 16 kHz int16 samples (any length) and get every classifier's score in [0, 1]. */
    async processChunk(samples) {
      let chunk = Array.from(samples);
      if (remainder.length) {
        chunk = remainder.concat(chunk);
        remainder = [];
      }
      if (accumulated + chunk.length >= CHUNK) {
        const tail = (accumulated + chunk.length) % CHUNK;
        const even = tail === 0 ? chunk : chunk.slice(0, chunk.length - tail);
        bufferRaw(even);
        accumulated += even.length;
        remainder = tail === 0 ? [] : chunk.slice(chunk.length - tail);
      } else {
        bufferRaw(chunk);
        accumulated += chunk.length;
      }

      if (accumulated >= CHUNK && accumulated % CHUNK === 0) {
        await streamingMel(accumulated);
        for (let i = Math.floor(accumulated / CHUNK) - 1; i >= 0; i--) {
          const endRow = i === 0 ? melRows.length : melRows.length - MEL_STEP * i;
          const row = await embeddingFor(endRow);
          if (row) featureRows.push(row);
        }
        accumulated = 0;
      }
      while (featureRows.length > FEATURE_MAX_ROWS) featureRows.shift();

      return scores();
    },

    reset() {
      raw = [];
      remainder = [];
      accumulated = 0;
      melRows = Array.from({ length: MEL_WINDOW }, () => new Float32Array(MEL_FEATURES).fill(1));
      featureRows = [];
    },
  };
}
