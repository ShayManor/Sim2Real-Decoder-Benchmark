#!/usr/bin/env python3
"""Vendor the Pathfinder neural decoder (github.com/bledden/pathfinder) at a pinned commit.

Clones into third_party/pathfinder (gitignored). The adapter in
``ising_sim2real.decoders.pathfinder_decoder`` imports ``train/model.py`` from the
clone and loads the pretrained checkpoints shipped under ``train/checkpoints/``
(plain files in the repo, no git-lfs).

Usage:
    python scripts/setup_pathfinder.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ising_sim2real.paths import PATHFINDER_ROOT  # noqa: E402

PATHFINDER_REPO_URL = "https://github.com/bledden/pathfinder.git"
# Pin for reproducibility; the commit the adapter and its tests were validated against.
PATHFINDER_PINNED_COMMIT = "bf221ef0f9acd769b628aa2892f8df096cabfa2c"


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    print("  $", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> int:
    if (PATHFINDER_ROOT / "train" / "model.py").exists():
        print(f"[clone] already present at {PATHFINDER_ROOT}")
        return 0
    if PATHFINDER_ROOT.exists() and set(p.name for p in PATHFINDER_ROOT.iterdir()) <= {".git"}:
        shutil.rmtree(PATHFINDER_ROOT)  # leftover of an interrupted clone
    PATHFINDER_ROOT.mkdir(parents=True, exist_ok=True)
    _run(["git", "init", "-q"], cwd=PATHFINDER_ROOT)
    _run(["git", "remote", "add", "origin", PATHFINDER_REPO_URL], cwd=PATHFINDER_ROOT)
    _run(["git", "fetch", "-q", "--depth", "1", "origin", PATHFINDER_PINNED_COMMIT], cwd=PATHFINDER_ROOT)
    _run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=PATHFINDER_ROOT)
    ckpts = sorted(p.relative_to(PATHFINDER_ROOT) for p in (PATHFINDER_ROOT / "train" / "checkpoints").rglob("best_model.pt"))
    print(f"[ok] {PATHFINDER_ROOT} @ {PATHFINDER_PINNED_COMMIT}: {len(ckpts)} checkpoints")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
