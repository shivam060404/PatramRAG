"""Stage pinned source for inspection. Never import downloaded Python here."""

import argparse
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from circular_desk.doctor import MODEL, REV
from circular_desk.store import ART, digest, get, now, put


from circular_desk.snapshots import EMBEDDING, inventory


def check_access(api, pins):
    """Resolve each repository independently. Never persist token or exception text."""
    report = {}
    for repo, pin in [(MODEL, REV), (EMBEDDING, pins.get(EMBEDDING))]:
        record = report[repo] = {"verified": False, "revision": pin}
        try:
            if pin is not None and not re.fullmatch("[0-9a-f]{40}", pin):
                raise ValueError("Invalid revision")
            sha = api.model_info(repo, revision=pin or "main").sha
            if not re.fullmatch("[0-9a-f]{40}", sha) or (pin and pin != sha):
                raise ValueError("Revision mismatch")
            api.auth_check(repo_id=repo, repo_type="model")
            record.update(verified=True, revision=sha)
        except Exception as exc:
            record["error"] = type(exc).__name__
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reviewed", help="SHA256 of the reviewed source manifest")
    parser.add_argument("--embedding", action="store_true")
    args = parser.parse_args()
    token = os.getenv("HF_TOKEN")
    if not token:
        raise SystemExit(
            "Accept model conditions and export HF_TOKEN in the worker environment."
        )
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi(token=token)
    review = ART / "review"
    pins = review / "revisions.json"
    report = check_access(api, get(pins) if pins.exists() else {})
    put(review / "access.json", {"checked_at": now(), "models": report})
    for repo, result in report.items():
        print(repo, result)
    if not report[MODEL]["verified"]:
        raise SystemExit(
            "Patram access failed. Check network, account approval and token permissions."
        )
    put(pins, {repo: r["revision"] for repo, r in report.items() if r["revision"]})
    repo = EMBEDDING if args.embedding else MODEL
    if not report[repo]["verified"]:
        raise SystemExit("Embedding access unavailable")
    rev = report[repo]["revision"]
    root = review / rev

    def download(patterns):
        snapshot_download(
            repo, revision=rev, token=token, local_dir=root, allow_patterns=patterns
        )

    download(["*.py", "*.json", "*.jinja", "*.md", "*.txt", "*.model", "*.tiktoken"])
    if repo == MODEL and not (root / "examples/hf_examples.py").is_file():
        raise SystemExit("Missing pinned example")
    record = dict(repo=repo, revision=rev, files=inventory(root))
    manifest = review / (rev + ".source.json")
    put(manifest, record)
    fingerprint = digest(manifest.read_bytes())
    if not args.reviewed:
        print(
            "Inspect", root, "including every Python file. Manifest SHA256", fingerprint
        )
        return
    if args.reviewed != fingerprint:
        raise SystemExit("Reviewed hash mismatch")
    download(["*.safetensors"])
    if not list(root.glob("*.safetensors")) or inventory(root) != record["files"]:
        raise SystemExit("Missing weights or changed source files")
    put(review / (rev + ".approved.json"), record)
    print("Staged", repo, rev)


if __name__ == "__main__":
    main()
