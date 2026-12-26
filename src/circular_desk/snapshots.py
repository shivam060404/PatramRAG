"""Pin and check the exact local files that will be trusted by Transformers."""

from . import store
from .doctor import REV, MODEL
import re

EMBEDDING = "bharatgenai/Param2-Embedding-1.4B"


def inventory(root):
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Unexpected symlink in snapshot")
        if (
            path.is_file()
            and ".cache" not in path.relative_to(root).parts
            and path.suffix != ".safetensors"
        ):
            files[str(path.relative_to(root))] = store.digest(path.read_bytes())
    return files


def snapshot(repo=MODEL):
    review = store.ART / "review"
    try:
        rev = store.get(review / "revisions.json")[repo]
        if not re.fullmatch("[a-f0-9]{40}", rev) or (repo == MODEL and rev != REV):
            raise ValueError("Invalid model revision")
        root = review / rev
        approval = store.get(review / (rev + ".approved.json"))
        if (
            approval["repo"] != repo
            or approval["revision"] != rev
            or approval["files"] != inventory(root)
            or not list(root.glob("*.safetensors"))
        ):
            raise ValueError("Snapshot changed or incomplete. Repeat source review.")
        return root
    except (KeyError, OSError) as e:
        raise ValueError(
            "Run scripts/gpu.sh prepare and review the pinned snapshot first"
        ) from e
