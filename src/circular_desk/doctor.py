import os
import platform
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version

import psutil

MODEL = "bharatgenai/Patram1.5-7B"
REV = "02bef1fe7f87ee19288aacca852a7314567e3d96"


def inspect_host(profile):
    errors = []
    info = dict(
        profile=profile,
        os=platform.platform(),
        ram_gib=round(psutil.virtual_memory().total / 2**30, 1),
        free_gib=round(shutil.disk_usage(".").free / 2**30, 1),
        python=sys.version.split()[0],
        driver=None,
        gpu=None,
        cuda=None,
        bf16=False,
        HF_TOKEN=bool(os.getenv("HF_TOKEN")),
        patram_revision=REV,
    )
    for name in [
        "pillow",
        "pypdfium2",
        "streamlit",
        "beautifulsoup4",
        "pydantic",
        "markdown-it-py",
    ]:
        try:
            info[name] = version(name)
        except PackageNotFoundError:
            errors.append("uv sync --frozen for " + name)
    if shutil.which("tesseract"):
        info["tesseract"] = subprocess.check_output(
            ["tesseract", "--version"], text=True
        ).splitlines()[0]
        info["languages"] = subprocess.check_output(
            ["tesseract", "--list-langs"], text=True
        ).splitlines()[1:]
    if "eng" not in info.get("languages", []):
        errors.append("Install Tesseract and eng.traineddata")
    if shutil.which("nvidia-smi"):
        info["driver"] = subprocess.getoutput(
            "nvidia-smi --query-gpu=driver_version --format=csv,noheader"
        )
    if profile == "gpu" or info["driver"]:
        try:
            import torch

            info.update(torch=torch.__version__, cuda=torch.version.cuda)
            if torch.cuda.is_available():
                info.update(
                    gpu=torch.cuda.get_device_name(),
                    bf16=torch.cuda.is_bf16_supported(including_emulation=False),
                    vram_gib=round(
                        torch.cuda.get_device_properties(0).total_memory / 2**30, 2
                    ),
                )
        except ImportError:
            errors.append("Install gpu extra")
    if profile == "gpu":
        if not info["bf16"]:
            errors.append("Use a CUDA BF16 host with 20 GB+ VRAM")
        if info.get("vram_gib", 0) < 20:
            errors.append("Use at least 20 GiB of VRAM")
        for package, expected in {
            "torch": "2.10.0",
            "transformers": "4.57.6",
            "torchvision": "0.25.0",
            "accelerate": None,
            "einops": None,
        }.items():
            try:
                info[package] = version(package)
                if expected and info[package].split("+")[0] != expected:
                    errors.append(f"Sync gpu extra for {package} {expected}")
            except PackageNotFoundError:
                errors.append("Missing " + package + ". Sync gpu extra")
        from .snapshots import snapshot

        try:
            info["reviewed_snapshot"] = snapshot().name
        except ValueError as e:
            errors.append(str(e))
    return dict(info, errors=errors)
