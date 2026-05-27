#!/usr/bin/env python
"""Download Wan2.2 weight bundles into ./Wan2.2/weights/<name>/.

Login nodes have tight memory limits, so we:
  - download one file at a time (serial),
  - disable hf_xet,
  - retry on transient errors,
so a failed worker can't drag the whole job down.
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import HfHubHTTPError

REPOS = [
    ("Wan-AI/Wan2.2-TI2V-5B",  "Wan2.2-TI2V-5B"),
    ("Wan-AI/Wan2.2-T2V-A14B", "Wan2.2-T2V-A14B"),
    ("Wan-AI/Wan2.2-I2V-A14B", "Wan2.2-I2V-A14B"),
]

WEIGHTS_DIR = Path(__file__).resolve().parent / "Wan2.2" / "weights"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

api = HfApi()


def fetch(repo_id: str, dest_name: str) -> None:
    local_dir = WEIGHTS_DIR / dest_name
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {repo_id} -> {local_dir} ===", flush=True)
    files = api.list_repo_files(repo_id)
    for i, rel in enumerate(files, 1):
        target = local_dir / rel
        # huggingface_hub writes the final file at local_dir/rel; if it exists and
        # matches size, hf_hub_download is a no-op so this is cheap to re-run.
        for attempt in range(5):
            try:
                hf_hub_download(
                    repo_id=repo_id,
                    filename=rel,
                    local_dir=str(local_dir),
                )
                print(f"  [{i}/{len(files)}] {rel}", flush=True)
                break
            except (HfHubHTTPError, OSError, ConnectionError) as e:
                wait = 10 * (attempt + 1)
                print(f"  retry {attempt+1}/5 for {rel} after error: {e!r}; "
                      f"sleeping {wait}s", flush=True)
                time.sleep(wait)
        else:
            raise RuntimeError(f"failed after retries: {repo_id}:{rel}")
    print(f"=== DONE {repo_id} ===", flush=True)


def main() -> int:
    only = sys.argv[1:]  # e.g. python download_weights.py Wan2.2-TI2V-5B
    for repo, name in REPOS:
        if only and name not in only:
            continue
        fetch(repo, name)
    print("\nALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
