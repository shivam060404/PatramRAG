# Circular Desk · Phase 0 checkpoint

Both Hugging Face pages showed access granted. The Patram form used Student and opted out of marketing. The approved read-only token reached its one-time save prompt. No secret was copied to the project. Account access does not establish inference or worker authentication.

**Next action** — follow [GPU.md](GPU.md) on a network-connected CUDA machine. No remote host is configured. The Mac GPU doctor fails as expected. The shell still cannot resolve PyPI for uv lock. No uv.lock, model files, actual model outputs, public benchmark scores or submission exist. The working directory has no Git repository.

The signed-in browser exposed the official Patram example at revision 02bef1fe7f87ee19288aacca852a7314567e3d96 and the Param 2 Transformers example. The project now contains a review manifest, fresh GPU pilot, offline worker, resumable Patram page reads, B/C serializers, D embeddings and fusion, full-page visual veto checks and a ViDoRe adapter. All model paths require remote testing. Full custom code review remains outstanding. Param 2 resolves to an exact revision only during preparation.

The tests use isolated fixtures for error handling, cache keys, normalization, paired statistics and label separation. They do not prove model compatibility. The synthetic CPU smoke reproduced nine of ten answer checks, including the unresolved chart failure. The benchmark adapter has only been exercised against miniature local records. Public timing, paired gains and audits are unavailable. Partial answers, general amendment handling, trusted crops, complete structured provenance and multilingual answer validation remain unfinished. Source bundle scanning does not replace Git history or rights review.

## Earlier CPU checkpoint

The following table describes the initial fallback before the remote scripts.

| Phase | Evidence and remaining gaps |
|---|---|
| 1 | Three generated PDFs, ten pages, content and renderer cache, manifest checkpoints, page caps and demo scan rotation. Initial PDFium context error fixed with explicit closing. Generic orientation detection, full contracts, SQLite and reviewed real documents pending. |
| 2 | Independent Tesseract read records in artifacts/reads/demo and artifacts/collections/demo/tesseract.json. Ten fresh successes. Median 253.34 ms per page, nearest-rank p95 425.63 ms. Second pass ten cache hits. Patram, truncation and OOM handling pending. |
| 3–4 | A indexed. B/C serializers tested on snippets only. Partial HTML span and Markdown support, BM25, unique page ranking and fusion helper. No dense path, full provenance or cross-page table linking. |
| 5–6 | Extractive English CLI and Streamlit AppTest. Dated template cites River Grant page 1 and River Amendment page 2. Pension amount returns not_found. Visual checks, partial answers, translated queries and multi-collection UI testing pending. |
| 7 | Synthetic development run in artifacts/runs/dev01 and repeated smoke runs. Predictions and labels separate, no enforced process isolation. Linear-gain nDCG. Seven positive questions, three negatives, Recall@5 1.0, nine of ten status/text-fragment/page checks passed. Chart page retrieved but OCR omitted 25 for 2023 and the system abstained. No held-out or public score, paired difference, independent audit or inference cost estimate. |
| 8–9 | Eight CPU tests passed and Ruff clean. GPU and full modes blocked. No release scan, publication, video, final report or submission. Owner authorization required for publication and submission. |

## Commands exercised

```sh
./desk doctor --profile cpu
./desk doctor --profile gpu
python3 scripts/prepare_gpu.py
python3 scripts/generate_demo.py
./desk ingest --collection demo --input data/synthetic
./desk read --collection demo --reader tesseract --resume
./desk index --collection demo --variant A
./desk ask --collection demo --variant A --question "What is the revised annual income ceiling?"
./desk ask --collection demo --variant A --question "What is the pension amount?"
./desk ask --collection demo --variant A --question "What changed on 1 July 2026?"
./desk predict --collection demo --variant A --run dev01
./desk score --run dev01
./desk report --run dev01
scripts/reproduce.sh smoke
```

Use a new run ID for new predictions. The smoke wrapper generates one automatically. The last verified run is artifacts/runs/smoke-1798294065-4923. No positive comparison can be inferred from this tiny development set.


## Deployment archive verification

Ran python3 scripts/check_release.py, extracted artifacts/deploy/PatramRAG.tar.gz to an empty temporary directory and ran scripts/reproduce.sh smoke there with the preinstalled Python environment. The extracted tree generated ten fresh Tesseract reads, zero cache hits, synthetic Recall@5 1.0 over seven positive queries and 9/10 answer checks. The chart value was missed. 18 CPU tests passed, one GPU test deselected, Ruff clean. This verifies source packaging and local CPU execution only. Both Bash scripts and the POSIX wrapper passed syntax checks. scripts/gpu.sh setup stopped on missing nvidia-smi. The default desk prepare command rejected the unreviewed rights configuration before acquisition.

## CUDA readiness recheck

No authorized CUDA endpoint available. GPU doctor still fails. Python 3.11 uv lock failed on PyPI DNS, and the shell could not resolve huggingface.co. Variant D prediction now batches uncached queries in one worker and records preparation time separately. No actual GPU performance measurement. scripts/reproduce.sh smoke passed 19 CPU tests and Ruff with one GPU test deselected. Run artifacts/runs/smoke-1798296150-7410 reused ten Tesseract reads and reproduced 9/10 synthetic checks. The chart failure persists. First acceptance check remains the fresh Patram pilot.

## Manual Patram Playground check

The user supplied a Patram Playground transcription and a separate `not_found` response for the pension question. Saved both under artifacts/playground/river-amendment. The transcription preserves the labelled Previous and Revised table columns, INR 2,50,000 and INR 3,00,000, the effective date of 1 July 2026 and the circular IDs. The existing Tesseract read contains the same checked facts as flat text. The local test image hash matches the saved Tesseract read. The actual browser upload, hosted model revision, latency and credit usage were not independently verified. This is a manual synthetic check. The pinned CUDA pilot and public benchmark remain pending.
