"""Export the detector of a MixPL (or its mean-teacher / supervised baselines) checkpoint to ONNX.

python experiments/mixed_pl/export_mixed_pl.py runs/mixed_pl/final.pt
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root -> `components`

from components.semi_detr.cli import export_main

if __name__ == "__main__":
    export_main(__doc__)
