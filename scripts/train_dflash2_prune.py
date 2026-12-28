#!/usr/bin/env python3
"""Train a 96%-MLP-pruned DFlash 2 drafter via multi-anchor dual-teacher distillation.

Trains a 100% standard SwiGLU DFlash 2 drafter (`intermediate_size = 768` by default, zero custom ops)
that exports directly to drop-in HuggingFace `model.safetensors` + `config.json` via `scripts/export_safetensors.py`.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dflash2_prune.train import main

if __name__ == "__main__":
    main()
