# Circular Desk

Does keeping table headers and units improve page Recall@5 over flat Patram text? The comparison is pending. On a 16 GiB Apple Silicon Mac, the Tesseract baseline retrieved every labeled page within five results for seven synthetic questions. One chart value disappeared in OCR. Run `scripts/reproduce.sh smoke` in the existing workspace to reproduce the development checks.

## Local demo

From the project root with the dependencies in pyproject.toml installed, run

```sh
scripts/reproduce.sh smoke
./desk ask --collection demo --variant A --question "What changed on 1 July 2026?"
./desk ask --collection demo --variant A --question "What is the pension amount?"
PYTHONPATH=src python3 -m streamlit run src/circular_desk/ui.py --server.address 127.0.0.1
```

The smoke command regenerates three named synthetic PDFs, renders at 180 DPI, resumes Tesseract reads, builds index A, predicts, scores and runs tests and Ruff. To force fresh OCR, run `./desk read --collection demo --reader tesseract` without --resume and rebuild the index. Use a single writer. The viewer uses the same service as the CLI. Select a citation in the source dropdown to inspect the rendered page. All numbers describe invented examples.

## Setup and scope

This workspace used Python 3.14.6 with preinstalled dependencies. Install Tesseract with English data (Homebrew tesseract or Debian tesseract-ocr and tesseract-ocr-eng). The PDF generator uses macOS Arial or Linux DejaVu Sans. Font changes can alter OCR. For a fresh networked environment, the intended, unverified path is `uv lock --python 3.11`, then `uv sync --frozen --extra dev` and `source .venv/bin/activate`. No verified uv.lock yet. The local ./desk launcher runs the source tree directly.

Variant A uses flat OCR, 320 whitespace-token windows with 48 overlap, BM25 and conservative English line matching. The dated change rule checks both documents against the synthetic amendment template. Broad queries can miss qualifying details. The status reflects the bounded search. Never use these answers to decide eligibility. Stored inputs and indexes must be trusted local artifacts. Keep real records out of the demo.

## GPU and public evaluation

Follow [the remote runbook](GPU.md). Use `python3 scripts/check_release.py` to build the private source transfer archive. Both gated model pages confirmed account access. Remote authentication, code review, model execution and dependency resolution remain pending. B and C use the same cached Patram transcription. D adds Param 2 to C. Visual checks are available through the CLI. No model-based finding is available.

The [ViDoRe Energy dataset card](https://huggingface.co/datasets/vidore/vidore_v3_energy) describes French documents. The proposed English query evaluation measures cross-language retrieval. [Sources](DATA_SOURCES.md) and [status](STATUS.md) explain outstanding coverage and rights checks.
