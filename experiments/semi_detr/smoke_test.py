"""Wiring check with a dummy DETR: burn-in -> teacher init -> O2M stage -> hybrid stage.

python experiments/semi-detr/smoke_test.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root -> `components`

import tempfile

import torch
from components.semi_detr.box_ops import cxcywh_to_xyxy, pairwise_giou
from components.semi_detr.losses import OneToManyLoss
from components.semi_detr.semi_detr import SemiDETR
from components.semi_detr.semi_detr_data import LabeledDataset, UnlabeledDataset
from components.semi_detr.semi_detr_defs import DETRAdapter, DETROutput, SemiDETRConfig
from components.semi_detr.semi_detr_transform import SemiTransform
from components.utils.logger import configure_logger, logger
from experiments.semi_detr.semi_detr_trainer import SemiDETRTrainer
from torch import nn
from torch.utils.data import Dataset

Q, D, C = 20, 32, 5


class DummyDETR(DETRAdapter):
    def __init__(self):
        super().__init__()
        self.num_classes = C
        self.backbone = nn.Sequential(nn.Conv2d(3, D, 8, 8), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.queries = nn.Embedding(Q, D)
        self.cls = nn.Linear(D, C + 1)  # softmax layout, no-object last
        self.box = nn.Linear(D, 4)
        self.l = OneToManyLoss("softmax")

    def class_probs(self, output):
        return output.pred_logits.float().softmax(-1)[..., :-1]

    def forward(self, images, masks=None):
        f = self.backbone(images)
        q = self.queries.weight[None] + f[:, None]
        logits, boxes = self.cls(q), self.box(q).sigmoid()
        return DETROutput(logits, boxes, q, aux_outputs=[])

    def matching_cost(self, output, targets):
        costs = []
        for b, t in enumerate(targets):
            p = self.class_probs(output)[b][:, t["labels"]]
            l1 = torch.cdist(output.pred_boxes[b].float(), t["boxes"].float(), p=1)
            g = pairwise_giou(cxcywh_to_xyxy(output.pred_boxes[b].float()), cxcywh_to_xyxy(t["boxes"].float()))
            costs.append((-p + 5 * l1 - 2 * g).detach())
        return costs

    def hungarian_match(self, output, targets, costs=None):
        res = []
        for c in self.matching_cost(output, targets) if costs is None else costs:  # greedy stand-in for Hungarian
            used, qi, ti = set(), [], []
            for j in range(c.shape[1]):
                for q in c[:, j].argsort().tolist():
                    if q not in used:
                        used.add(q)
                        qi.append(q)
                        ti.append(j)
                        break
            res.append((torch.tensor(qi, dtype=torch.long), torch.tensor(ti, dtype=torch.long)))
        return res

    def criterion(self, output, targets, indices=None):
        indices = self.hungarian_match(output, targets) if indices is None else indices
        return {k.replace("o2m", "o2o"): v for k, v in self.l(output, targets, indices).items()}


class FakeBase(Dataset):
    def __init__(self, labeled: bool):
        self.labeled = labeled

    def __len__(self):
        return 16

    def __getitem__(self, i):
        img = torch.rand(3, 64, 64)
        if not self.labeled:
            return img
        n = int(torch.randint(0, 4, ()))
        boxes = torch.rand(n, 4) * 0.4 + 0.3
        return img, {"boxes": boxes, "labels": torch.randint(0, C, (n,))}


def main():
    torch.manual_seed(0)
    output_dir = tempfile.mkdtemp()
    configure_logger("semi_detr_smoke", log_dir=output_dir)
    cfg = SemiDETRConfig(
        num_classes=C,
        batch_labeled=2,
        batch_unlabeled=2,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
        burn_in_iters=2,
        hybrid_switch_iter=2,
        total_iters=6,
        warmup_iters=1,
        amp=False,
        ema_decay=0.9,
        score_thr=0.3,
        log_interval=1,
        ckpt_interval=100,
        eval_interval=100,
        output_dir=output_dir,
        lr=1e-3,
    )
    tf = SemiTransform()
    model = SemiDETR(DummyDETR(), cfg)
    tr = SemiDETRTrainer(
        model, cfg, LabeledDataset(FakeBase(True), tf), UnlabeledDataset(FakeBase(False), tf), device="cpu"
    )
    tr.train()
    assert model.teacher_ready and tr.it == 6
    diff = sum((a - b).abs().sum().item() for a, b in zip(model.student.parameters(), model.teacher.parameters()))
    assert diff > 0, "teacher should lag behind the student"
    assert all(not p.requires_grad for p in model.teacher.parameters())
    logger.info("Smoke test OK")


if __name__ == "__main__":
    main()
