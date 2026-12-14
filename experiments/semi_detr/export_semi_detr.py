"""Export the detector of a Semi-DETR checkpoint to ONNX.

python experiments/semi_detr/export_semi_detr.py runs/semi_detr/final.pt
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root -> `components`

from components.semi_detr.cli import export_main

if __name__ == "__main__":
    export_main(__doc__)
