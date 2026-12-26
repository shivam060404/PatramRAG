# Remote GPU runbook

The two gated model pages granted access to the signed-in account. The CLI credentials, CUDA worker, custom model code, benchmark download and public scores remain unverified. The token belongs only in a private secret manager or the hidden prompt. Never include it in commands, logs or transfer bundles.

## Prepare a Linux host

Use a private CUDA environment with a BF16 NVIDIA GPU of at least 20 GiB, sufficient disk for both snapshots and data, Python 3.11, uv, English Tesseract and DejaVu Sans. Check the provider's costs before provisioning. Transfer the archive and SHA256SUMS from artifacts/deploy to the same clean remote directory. Run the following from there. Debian or Ubuntu hosts may need the package installation step.

```bash
sha256sum -c SHA256SUMS
tar -xzf PatramRAG.tar.gz
cd PatramRAG
sudo apt-get update
sudo apt-get install -y tesseract-ocr tesseract-ocr-eng fonts-dejavu-core
scripts/gpu.sh setup
scripts/gpu.sh prepare
scripts/gpu.sh prepare --embedding
```

Setup resolves the first uv.lock if absent. Preserve it with the run and return it to the development workspace after verifying a clean frozen sync. Both preparation commands read HF_TOKEN or use a hidden prompt. No persistent CLI login is necessary. For an optional separate CLI login use a private environment outside the inference container and run `hf auth login` and `hf auth whoami`. The preparation code requires an environment token even when the CLI is logged in.

## Review before loading

Inspect artifacts/review/access.json, revisions.json and each snapshot's Python, templates and configuration. Compare the processor and decoding calls to [Patram's pinned example](https://huggingface.co/bharatgenai/Patram1.5-7B/blob/02bef1fe7f87ee19288aacca852a7314567e3d96/examples/hf_examples.py) and [Param 2 usage](https://huggingface.co/bharatgenai/Param2-Embedding-1.4B#usage). Verify the actual local manifest digests with `sha256sum artifacts/review/*.source.json`. After source review, enter the corresponding printed SHA256 values in place of the two placeholders.

```bash
scripts/gpu.sh prepare --reviewed PATRAM_SOURCE_SHA256
scripts/gpu.sh prepare --embedding --reviewed PARAM2_SOURCE_SHA256
unset HF_TOKEN
scripts/gpu.sh doctor
scripts/gpu.sh smoke
```

Use a separate, disposable inference container with no secrets or network and only the necessary files mounted. The subprocess strips credentials and requests offline loading. These flags alone do not isolate arbitrary Python from the filesystem or network. Use a trusted environment for data preparation and offline scoring. No custom repository code runs during the download step.

Smoke forces two uncached Patram generations on River Amendment page 2, transcription and the missing pension question. It uses the existing Tesseract reader with resume. Review artifacts/collections/demo/pilot.json and the raw files it references. Check old and revised columns, date, units, full page and refusal by eye. Stop on swapped columns, missing evidence or truncation. A failed smoke blocks bulk Patram reads. Timings include cold model loading on the first request. The first retry halves each image dimension after CUDA OOM.

## Build and compare

```bash
scripts/gpu.sh demo
scripts/gpu.sh hybrid
source .venv/bin/activate
desk ask --collection demo --variant C --question "What is the revised annual income ceiling?" --visual selective --fresh
desk ask --collection demo --variant D --question "वार्षिक आय सीमा क्या है?"
desk predict --collection demo --variant A,B,C,D --run development01
desk score --run development01
desk report --run development01
```

A is Tesseract. B and C share Patram reads. D combines C and Param 2 using reciprocal rank fusion. Hindi and Gujarati queries are retrieval probes only. Inspect ranked pages separately from English answer status. D launches a worker on a query cache miss. Selective and always verification currently veto proposed extracts only. They cannot recover missing OCR. The fresh flag disables reuse of the verification read. No E or F result is claimed.

## Public run after rights and numbering review

Verify the pinned corpus, queries and qrels splits, English language code, report licences, permitted local processing and page numbering against originals. Record each approved doc_id and supporting rights note in approved_documents in configs/evaluation.yaml, set page_base to the verified 0 or 1, and choose page_budget before seeing results. Keep this config in JSON syntax, a YAML subset. Default null budget means full corpus. A subset selects whole reports by seeded hash order. Do not publish reports, images, labels or restricted artifacts. This adapter expects a single split per configuration and fails on mismatches. The loader may cache entire dataset files, so verify rights before acquisition even for a subset.

```bash
scripts/reproduce.sh full paired01 --resume
```

Omit --resume for fresh reads. Model execution uses offline subprocesses. Dataset acquisition and scoring require Hub connectivity or a populated datasets cache. Keep reference data inaccessible to inference jobs using separate mounts. The wrapper logically separates the calls but does not enforce filesystem isolation. Inspect artifacts/runs/paired01, including the frozen IDs, config, reader traces, latency, failure log, predictions and report. Record a separately reviewed failure analysis before publication. No public run has occurred.

## Batch accounting

For variant D, predict deduplicates questions and sends cache misses to a single Param 2 worker in groups of up to eight. Each completed batch persists its vectors. The run's embedding_job.json records the revision, batch count, unique questions, preexisting hits and preparation time including model startup. Per-query latency.csv measures subsequent retrieval and answering on prepared vectors. Include preparation time in end-to-end costs. For document embeddings, each batch moves to CPU before the next batch runs. The batch size is a starting value pending hardware measurements.
