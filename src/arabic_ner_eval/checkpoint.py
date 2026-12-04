"""Resumable JSONL checkpoints (one line per processed sentence)."""

import json
import os
from typing import Dict, List


def checkpoint_path(ckpt_dir: str, exp_name: str) -> str:
    """Path of the JSONL checkpoint of an experiment."""
    return os.path.join(ckpt_dir, f"{exp_name}.jsonl")


def load_checkpoint(ckpt_dir: str, exp_name: str) -> List[Dict]:
    """Read all rows of a checkpoint, sorted by sentence index.

    A corrupt trailing line (e.g. caused by an interrupted write) is ignored.
    """
    path = checkpoint_path(ckpt_dir, exp_name)
    if not os.path.exists(path):
        return []
    rows: List[Dict] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return sorted(rows, key=lambda r: r["idx"])


def append_checkpoint(ckpt_dir: str, exp_name: str, row: Dict) -> None:
    """Append one row and force it to disk so no work is lost on interruption."""
    os.makedirs(ckpt_dir, exist_ok=True)
    with open(checkpoint_path(ckpt_dir, exp_name), "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
