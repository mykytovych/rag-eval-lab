"""Download model files from a pinned Hugging Face revision and verify them (ADR-002)."""

import hashlib
from pathlib import Path

from huggingface_hub import hf_hub_download


def ensure_files(repo: str, revision: str, files: dict[str, str], target: Path) -> Path:
    """Download each file in `files` (name -> expected SHA-256) if missing, then verify it."""
    for name, expected in files.items():
        path = target / name
        if not path.exists():
            hf_hub_download(repo, name, revision=revision, local_dir=target)
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"{path} has SHA-256 {actual}, expected {expected}")
    return target
