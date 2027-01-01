"""Regenerate v4c_colab_reranker.ipynb with a verbatim copy of the scorer module.

    python notebooks/build_v4c_notebook.py

A test fails if the notebook's copy and src/contextual_retrieval/offload_scorer.py drift apart.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCORER = ROOT / "src" / "contextual_retrieval" / "offload_scorer.py"
NOTEBOOK = ROOT / "notebooks" / "v4c_colab_reranker.ipynb"

INTRO = """\
# Stage V4c — score Candidate Pools with an open-weight Reranker

1. **Runtime → Change runtime type → GPU** (T4 is enough to hold this 0.6B model).
2. Upload `reasoning-official.pools.json.gz` in the **Files** panel on the left (or skip this: the
   upload cell asks for it).
3. **Runtime → Run all**.
4. The last cell downloads `reasoning-official.scores.cuda.json.gz`. Bring that file back and follow
   the checklist at the end of `docs/guides/09-v4c-open-weight-reranker-offload.md`.

If scoring is interrupted while the runtime is still alive, *Run all* again: it resumes from its
checkpoint. The model, revision and instruction come from the bundle, so there is nothing to edit.
"""

PARAMETERS = """\
import os

# Environment variables exist only so this notebook can be tested without a GPU.
DEVICE = os.environ.get("CR2_DEVICE", "cuda")
DTYPE = os.environ.get("CR2_DTYPE", "float16")  # the model card's GPU setting
MAX_DEPTH = None  # None scores every pool depth in the bundle
BATCH_SIZE = 32
BATCH_TOKENS = 16384  # padded tokens per batch; halve it if the GPU runs out of memory
"""

INSTALL = """\
# torch is not reinstalled: Colab's build matches its GPU driver. Its version is recorded.
%pip install -q transformers==5.27.1 tokenizers==0.23.3 safetensors==0.8.0 huggingface_hub==2.9.0
"""

GPU_CHECK = """\
import torch

if DEVICE == "cuda":
    if not torch.cuda.is_available():
        raise RuntimeError("No GPU: choose Runtime > Change runtime type > GPU, then Run all")
    print("GPU:", torch.cuda.get_device_name(0))
print("torch", torch.__version__)
"""

UPLOAD = """\
from pathlib import Path

bundles = sorted(Path(".").glob("*.pools*.json.gz"))
if not bundles:
    from google.colab import files

    files.upload()
    bundles = sorted(Path(".").glob("*.pools*.json.gz"))
if not bundles:
    raise FileNotFoundError("Upload a bundle named <slice>.pools.json.gz")
print("bundles:", [str(path) for path in bundles])
"""

SCORE = """\
import offload_scorer

outputs = []
for path in bundles:
    bundle = offload_scorer.read_json(path)
    output = Path(f"{bundle['slice_id']}.scores.{DEVICE}.json.gz")
    offload_scorer.score_bundle(
        bundle,
        output,
        device=DEVICE,
        dtype=DTYPE,
        max_depth=MAX_DEPTH,
        batch_size=BATCH_SIZE,
        batch_tokens=BATCH_TOKENS,
    )
    outputs.append(output)
"""

SUMMARY = """\
from statistics import median

for output in outputs:
    scores = offload_scorer.read_json(output)
    print(output, scores["pairs"], "pairs on", scores["environment"]["device_name"])
    print("  model-card check:", scores["reference_check"])
    for depth in scores["pool_depths"]:
        latencies = [
            sum(seg["latency_ms"] for seg in row["segments"] if seg["start"] < depth)
            for row in scores["queries"]
        ]
        print(f"  N={depth}: median {median(latencies):.1f} ms per query")
"""

DOWNLOAD = """\
try:
    from google.colab import files
except ImportError:
    print("not on Colab; files are in", Path(".").resolve())
else:
    for output in outputs:
        files.download(str(output))
"""


def _code(source: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def _markdown(source: str) -> dict[str, Any]:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def build_notebook() -> dict[str, Any]:
    cells = [
        _markdown(INTRO),
        _code(PARAMETERS),
        _code(INSTALL),
        _code(GPU_CHECK),
        _code("%%writefile offload_scorer.py\n" + SCORER.read_text(encoding="utf-8")),
        _code(UPLOAD),
        _code(SCORE),
        _code(SUMMARY),
        _code(DOWNLOAD),
    ]
    for index, cell in enumerate(cells):
        cell["id"] = f"v4c-{index}"
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    NOTEBOOK.write_text(json.dumps(build_notebook(), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {NOTEBOOK}")
