# juno

[![CI](https://github.com/Hirdaya-Shrestha/juno/actions/workflows/ci.yml/badge.svg)](https://github.com/Hirdaya-Shrestha/juno/actions/workflows/ci.yml)
[![Pages](https://img.shields.io/badge/live%20demo-juno%20%E2%80%94%20github%20pages-7cff9b)](https://hirdaya-shrestha.github.io/juno/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**`oyee juno`** is a custom wake word: a **405 KB** ONNX model that listens for the phrase
*"oyee juno"*. Three sibling models — `red.onnx`, `blue.onnx`, `green.onnx` — do the same
for the words "red", "blue" and "green". All four are trained entirely on a free Kaggle GPU
with [openWakeWord](https://github.com/dscripka/openWakeWord), committed to this repository
as single files, and run **live in your browser** — the demo pages are served from GitHub
Pages and perform inference client-side. No server, no upload; microphone audio never
leaves the device.

**▶ [Live demo](https://hirdaya-shrestha.github.io/juno/)** · **[Colour bulb section](https://hirdaya-shrestha.github.io/juno/#bulb)** · **[The model](models/oyee_juno.onnx)** · **[The training notebook](juno_train.ipynb)**

![juno live demo](docs/assets/demo.png)

## Contents

- [The model](#the-model)
- [Live demo (GitHub Pages)](#live-demo-github-pages)
- [Repository layout](#repository-layout)
- [Training on Kaggle](#training-on-kaggle)
- [Using the model](#using-the-model)
- [How the browser demo works](#how-the-browser-demo-works)
- [CI and GitHub Pages workflows](#ci-and-github-pages-workflows)
- [License](#license)
- [Acknowledgements](#acknowledgements)

## The model

| | |
|---|---|
| **Wake phrase** | `oyee juno` |
| **File** | [`models/oyee_juno.onnx`](models/oyee_juno.onnx) · 405 KB |
| **Siblings** | [`red.onnx`](models/red.onnx), [`blue.onnx`](models/blue.onnx), [`green.onnx`](models/green.onnx) · 201 KB each — same interface, trained on the words *red*, *blue* and *green* |
| **Input** | `float32 [1, 16, 96]` — the last 16 speech-embedding frames (80 ms hops ≈ 1.3 s of context) |
| **Output** | `float32 [1, 1]` — sigmoid probability; use a threshold of `0.50` |
| **Feature stack** | `melspectrogram.onnx` (32 mel bins) → `embedding_model.onnx` (96-d speech embedding) → fully-connected classifier |
| **Trained with** | openWakeWord `368c037` · 50,000 examples · 50,000 steps · false-activation penalty 1500 · Kaggle GPU (Python 3.10) |
| **Runtime** | onnxruntime ≥ 1.17 (Python / mobile / edge) or ONNX Runtime Web (browser) |

## Live demo (GitHub Pages)

The [`docs/`](docs/) folder is a static site deployed by GitHub Pages: one page with two
demos sharing a single streaming pipeline that runs the microphone through the models at
12.5 Hz:

1. `melspectrogram.onnx` — 32-bin mel spectrogram of each 80 ms chunk
2. `embedding_model.onnx` — Google speech embedding over a 76-frame window
3. four classifiers (`oyee_juno.onnx`, `red.onnx`, `blue.onnx`, `green.onnx`) over a rolling
   16-frame buffer — the mel and embedding passes happen once, every classifier scores the
   same features

**The `#demo` section** — say *"oyee juno"* and a confidence meter, a 15-second score trace
and a detection log react.

**The `#bulb` section** — say *"red"*, *"blue"* or *"green"* and a hanging bulb ignites in
that colour, with all three colour classifiers shown side by side as live score bars. Each
colour chip can also be clicked to preview it, and a *cycle colours* button plays the whole
thing without a microphone. The same microphone stream feeds both sections.

![the colour bulb section](docs/assets/bulb.png)

Requirements: a browser with WebAssembly and microphone access (desktop Chrome, Edge,
Firefox or Safari). First load downloads the two openWakeWord feature models (~2.3 MB), the
four wake-word classifiers (~1 MB) and the ONNX Runtime Web runtime.

To preview it locally, serve the assembled site exactly as the Pages workflow does:

```bash
mkdir -p /tmp/juno-site/models
cp -r docs/. /tmp/juno-site/
cp models/*.onnx /tmp/juno-site/models/
python3 -m http.server 8000 --directory /tmp/juno-site
# open http://localhost:8000
```

## Repository layout

```
juno/
├── juno_train.ipynb            # Kaggle training notebook (train + publish)
├── models/
│   ├── oyee_juno.onnx          # "oyee juno" wake-word model
│   └── red.onnx blue.onnx green.onnx   # the three colour wake words
├── docs/                       # GitHub Pages site (the live demo page)
│   ├── index.html              # landing page + both demo sections (#demo, #bulb)
│   ├── app.js                  # page controller: mic, pipeline, “oyee juno” console
│   ├── bulb.js bulb.css        # colour-bulb section (UI module + styling)
│   ├── wakeword.js             # streaming inference pipeline (browser port)
│   ├── runtime.js              # shared ONNX Runtime / model loaders
│   └── mic.js                  # shared microphone capture + beep
├── scripts/
│   └── validate_models.py      # ONNX model smoke test used by CI
├── tests/
│   └── smoke.mjs               # end-to-end test of the demo pipeline
└── .github/workflows/
    ├── ci.yml                  # model validation + demo pipeline test
    └── pages.yml               # build and deploy the demo to GitHub Pages
```

## Training on Kaggle

Everything happens in [`juno_train.ipynb`](juno_train.ipynb), written to run top-to-bottom
on a free Kaggle GPU session:

1. Open the notebook on Kaggle → **Add to session** → attach a GPU.
2. Create a Kaggle secret named `GITHUB_TOKEN` (`repo` scope) so the notebook can publish
   the finished model back to `models/` through the GitHub API.
3. Optional: attach a dataset named `juno-training-cache` so generated clips are reused
   across sessions instead of regenerated.
4. Run all cells.

The experiment is configured in the first code cell:

```python
target_word              = "oyee juno"
number_of_examples       = 50000    # clips to generate
number_of_training_steps = 50000
false_activation_penalty = 1500     # how hard false triggers are punished

# pronunciation for words missing from the CMU dictionary
word_sounds = {
    "oyee": "OOW1 IY0",
    "juno": "JH UW1 N OO0",
}
```

The notebook builds its own Python 3.10 environment (so Kaggle's base packages don't
matter), generates positive and negative clips with
[Piper](https://github.com/rhasspy/piper-sample-generator), trains the classifier, saves
the `.onnx` to Kaggle Output **and** pushes it to `models/` on GitHub.

## Using the model

The model is a regular openWakeWord model, so the standard API works. Feed it 16 kHz,
16-bit, mono audio in ~80 ms chunks:

```python
import openwakeword
from openwakeword.utils import download_models

download_models()  # one-time: mel + embedding feature models

model = openwakeword.Model(
    wakeword_models=["models/oyee_juno.onnx"],
    inference_framework="onnx",
)

# x: int16 mono samples at 16 kHz (multiples of 1280 = 80 ms)
score = model.predict(x)["oyee_juno"]
if score >= 0.50:
    print("wake word detected!")
```

## How the browser demo works

[`docs/wakeword.js`](docs/wakeword.js) is a dependency-free port of openWakeWord's
streaming pipeline (raw audio → mel → embedding → classifier, including the exact buffer
accounting). It talks to plain `InferenceSession` objects, so the same file runs against
**ONNX Runtime Web** in the browser and **onnxruntime-node** in tests — which is how CI
proves the shipped code works:

- `tests/smoke.mjs` feeds 6 seconds of deterministic test audio through `docs/wakeword.js`
  with **all four** classifiers attached and asserts each score stream is finite
  probabilities in `[0, 1]`.
- The port was also diffed frame-by-frame against the reference Python implementation
  (`openwakeword.Model.predict`) on the same audio: **identical scores** (max absolute
  difference `0.0`).

The pipeline takes a dictionary of classifiers, so the mel and embedding passes happen once
and every model scores the same features — that is what lets the `#bulb` section run three
colour wake words alongside *oyee juno* on one microphone stream.
[`docs/runtime.js`](docs/runtime.js) (ONNX Runtime and model loading) and
[`docs/mic.js`](docs/mic.js) (AudioWorklet capture at 16 kHz, confirmation beep) are shared
infrastructure; [`docs/app.js`](docs/app.js) is the page controller (boot, microphone,
confidence meter, score trace and log) and [`docs/bulb.js`](docs/bulb.js) is the colour-bulb
UI module it initialises (animated bulb, colour chips, threshold, detection log).

## CI and GitHub Pages workflows

**[`.github/workflows/ci.yml`](.github/workflows/ci.yml)** runs on every push and pull
request:

- **Validate ONNX models** — loads every file in `models/` with onnxruntime, checks the
  interface (single float32 input/output) and runs a dummy inference
  (`scripts/validate_models.py`).
- **Check demo pipeline** — `npm ci`, syntax-checks the site JavaScript, then runs the
  end-to-end pipeline test (`npm test`).

**[`.github/workflows/pages.yml`](.github/workflows/pages.yml)** deploys the demo on every
push that touches `docs/`, `models/` or the workflow itself: it assembles `docs/` plus the
trained models into a static site and publishes it with `actions/deploy-pages`.

> To turn the demo on: repository **Settings → Pages → Source → GitHub Actions**. The
> workflow then publishes to `https://hirdaya-shrestha.github.io/juno/`.

## License

- **Source code and website:** [MIT](LICENSE).
- **Trained weights (`models/*.onnx`):** the training data mixes sources with different
  licenses, so the weights are provided for **personal, non-commercial use only**.
- **Feature models** (`melspectrogram.onnx`, `embedding_model.onnx`) come from
  [openWakeWord](https://github.com/dscripka/openWakeWord) and are fetched at runtime from
  its repository.

## Acknowledgements

- [openWakeWord](https://github.com/dscripka/openWakeWord) by David Scripka — training
  framework, feature models and inference pipeline.
- [piper-sample-generator](https://github.com/rhasspy/piper-sample-generator) — synthetic
  speech for training data.
- [Kaggle](https://www.kaggle.com/) — free GPU sessions that made the training runs
  possible.
- [ONNX Runtime](https://onnxruntime.ai/) — runs the model in the browser.
