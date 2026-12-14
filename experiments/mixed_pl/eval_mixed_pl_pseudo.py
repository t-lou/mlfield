"""Generate pseudo labels with a MixPL (or its mean-teacher / supervised baselines) model and compare them with COCO annotations.

python experiments/mixed_pl/eval_mixed_pl_pseudo.py --checkpoint runs/mixed_pl/final.pt
python experiments/mixed_pl/eval_mixed_pl_pseudo.py --checkpoint runs/mixed_pl/final.pt --subset unlabeled --limit 5000
python experiments/mixed_pl/eval_mixed_pl_pseudo.py --onnx runs/mixed_pl/exports/final_teacher.onnx --data-root ./data/coco
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root -> `components`

from components.semi_detr.cli import eval_pseudo_main

if __name__ == "__main__":
    eval_pseudo_main(__doc__)
