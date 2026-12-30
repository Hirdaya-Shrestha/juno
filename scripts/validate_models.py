"""Smoke-test every ONNX model committed to models/.

Fails if a model cannot be loaded, has an unexpected interface, or produces
non-finite predictions. Run from the repository root:

    python scripts/validate_models.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort


def fixed_dim(dim, default: int = 1) -> int:
    """Resolve a symbolic ONNX dimension to a concrete size for a dummy input."""
    return dim if isinstance(dim, int) and dim > 0 else default


def check(path: Path) -> str:
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inputs, outputs = session.get_inputs(), session.get_outputs()

    if len(inputs) != 1 or len(outputs) != 1:
        raise AssertionError(f"expected one input and one output, got {len(inputs)}/{len(outputs)}")
    if inputs[0].type != "tensor(float)":
        raise AssertionError(f"expected a float32 input, got {inputs[0].type}")

    shape = [fixed_dim(d) for d in inputs[0].shape]
    dummy = np.random.default_rng(0).random(shape, dtype=np.float32)
    scores = session.run(None, {inputs[0].name: dummy})[0]

    if not np.isfinite(scores).all():
        raise AssertionError("model produced non-finite values")
    return (
        f"input {inputs[0].shape} -> output {outputs[0].shape}, "
        f"sample score {float(np.ravel(scores)[0]):.4f}"
    )


def main() -> int:
    models = sorted(Path("models").glob("*.onnx"))
    if not models:
        print("error: no .onnx files found in models/", file=sys.stderr)
        return 1

    failed = False
    for model in models:
        try:
            print(f"ok   {model}: {check(model)}")
        except Exception as exc:  # noqa: BLE001 - report every failure, then fail the job
            failed = True
            print(f"FAIL {model}: {exc}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
