"""Generate pseudo labels with a Semi-DETR model and compare them with COCO annotations.

python experiments/semi_detr/eval_semi_detr_pseudo.py --checkpoint runs/semi_detr/final.pt
python experiments/semi_detr/eval_semi_detr_pseudo.py --checkpoint runs/semi_detr/final.pt --subset unlabeled --limit 5000
python experiments/semi_detr/eval_semi_detr_pseudo.py --onnx runs/semi_detr/exports/final_teacher.onnx --data-root ./data/coco
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root -> `components`

from components.semi_detr.cli import eval_pseudo_main

if __name__ == "__main__":
    eval_pseudo_main(__doc__)
