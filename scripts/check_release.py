"""Create a transfer bundle from a narrow source allowlist. No local credentials or data."""

from pathlib import Path
import hashlib
import tarfile
import re

ROOT = Path(__file__).resolve().parents[1]


def bundle():
    dest = ROOT / "artifacts/deploy"
    dest.mkdir(exist_ok=True, parents=True)
    target = dest / "PatramRAG.tar.gz"
    files = [
        ROOT / x
        for x in [
            "desk",
            "README.md",
            "GPU.md",
            "pyproject.toml",
            ".gitignore",
            "DATA_SOURCES.md",
            "STATUS.md",
            "Patram_Track2_Implementation_Plan.md",
        ]
    ]
    if (ROOT / "uv.lock").exists():
        files.append(ROOT / "uv.lock")
    for pattern in [
        "src/circular_desk/*.py",
        "tests/*.py",
        "tests/gold.json",
        "scripts/*.py",
        "scripts/*.sh",
        "prompts/*.md",
        "configs/questions.json",
        "configs/evaluation.yaml",
    ]:
        files.extend(ROOT.glob(pattern))
    for p in files:
        if p.is_symlink() or not p.resolve().is_relative_to(ROOT) or not p.is_file():
            raise SystemExit("Invalid source path")
        if re.search(
            rb"hf_[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|/Use[r]s/[^/]+/",
            p.read_bytes(),
        ):
            raise SystemExit("Review " + p.name)
    with tarfile.open(target, "w:gz") as archive:
        for p in sorted(files):
            entry = archive.gettarinfo(
                str(p), arcname="PatramRAG/" + str(p.relative_to(ROOT))
            )
            entry.uid = entry.gid = 0
            entry.uname = entry.gname = ""
            with p.open("rb") as stream:
                archive.addfile(entry, stream)
    checksum = hashlib.sha256(target.read_bytes()).hexdigest()
    (dest / "SHA256SUMS").write_text(checksum + "  " + target.name + "\n")
    print(
        len(files),
        "files packaged. Source-only transfer. No Git history or rights audit.",
    )


if __name__ == "__main__":
    bundle()
