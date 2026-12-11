"""Edge-case tests for the reusable components.

python experiments/semi-detr/test_components.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root -> `components`

import torch
from components.semi_detr.consistency import cqc_loss
from components.semi_detr.losses import OneToManyLoss
from components.semi_detr.matching import one_to_many_assign
from components.semi_detr.pseudo_labels import gmm_low_cost_mask
from components.semi_detr.semi_detr import SemiDETR
from components.semi_detr.semi_detr_data import *
from components.semi_detr.semi_detr_defs import *
from components.semi_detr.semi_detr_transform import SemiTransform
from semi_detr_trainer import SemiDETRTrainer
from smoke_test import C, DummyDETR, FakeBase
from train import parse_args

# 1. one-to-many assignment: conflict resolution + k
c = torch.tensor([[0.1, 0.2], [0.3, 0.05], [0.9, 0.9], [0.4, 0.6]])  # Q=4,N=2
((q, t),) = one_to_many_assign([c], 2)
print("o2m", q.tolist(), t.tolist())
assert dict(zip(q.tolist(), t.tolist())) == {0: 0, 1: 1}, (q, t)  # q1 picked by both -> t1 (0.05); q0->t0
((q, t),) = one_to_many_assign([torch.zeros(4, 0)], 2)
assert len(q) == 0

# 2. cqc: identical views -> low loss; empty -> zero w/ grad
e = torch.randn(1, 6, 8, requires_grad=True)
m = [(torch.tensor([0, 1, 2]), torch.tensor([0, 1, 2]))]
l = cqc_loss(e, e.detach(), m, m, 0.1)
l.backward()
print("cqc same", float(l))
assert l < 0.5
z = cqc_loss(e, e, [(torch.empty(0, dtype=torch.long),) * 2], m)
assert z.requires_grad and float(z) == 0

# 3. GMM
x = torch.cat([torch.randn(50) * 0.1, torch.randn(50) * 0.1 + 3])
mask = gmm_low_cost_mask(x, 10)
assert mask[:50].float().mean() > 0.9 and mask[50:].float().mean() < 0.1
assert not gmm_low_cost_mask(x[:3], 10).any()

# 4. sigmoid-mode o2m loss + empty assignments
out = DETROutput(torch.randn(2, 5, 4), torch.rand(2, 5, 4) * 0.5 + 0.2)
tg = [
    {"boxes": torch.rand(2, 4) * 0.3 + 0.3, "labels": torch.tensor([0, 3])},
    {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)},
]
asg = [(torch.tensor([0, 1]), torch.tensor([0, 1])), (torch.empty(0, dtype=torch.long),) * 2]
for mode in ("softmax", "sigmoid"):
    lg = torch.randn(2, 5, 5 if mode == "softmax" else 4, requires_grad=True)
    o = DETROutput(lg, out.pred_boxes.clone().requires_grad_())
    d = OneToManyLoss(mode)(o, tg, asg)
    s = sum(d.values())
    s.backward()
    assert torch.isfinite(s), d
    d = OneToManyLoss(mode)(o, tg, [(torch.empty(0, dtype=torch.long),) * 2] * 2)
    sum(d.values()).backward()
print("o2m loss ok")

# 5. PLM path with a cost fn
cfg = SemiDETRConfig(
    num_classes=C,
    plm_enabled=True,
    plm_min_samples=4,
    score_thr=0.9,
    burn_in_iters=0,
    hybrid_switch_iter=0,
    cqc_enabled=False,
)
model = SemiDETR(DummyDETR(), cfg)
model._plm_cost_fn  # exists
model.miner.cost_fn = lambda out, pl: [torch.rand(out.pred_logits.shape[1]) for _ in range(out.pred_logits.shape[0])]
model.init_teacher()
o = model.teacher(torch.randn(2, 3, 64, 64))
pl = model.pl_gen(o)
n0 = pl.mean_per_image
pl = model.miner(o, pl)
print("plm", n0, "->", pl.mean_per_image)
assert pl.mean_per_image >= n0

# 6. trainer: bf16 autocast on CPU, CQC on, ckpt save/resume, CLI
tf = SemiTransform()
d = tempfile.mkdtemp()
cfg = SemiDETRConfig(
    num_classes=C,
    batch_labeled=2,
    batch_unlabeled=2,
    num_workers=2,
    pin_memory=False,
    persistent_workers=True,
    burn_in_iters=2,
    hybrid_switch_iter=1,
    total_iters=5,
    warmup_iters=1,
    amp=True,
    log_interval=5,
    ckpt_interval=3,
    eval_interval=100,
    output_dir=d,
    score_thr=0.3,
)
mk = lambda cfg: SemiDETRTrainer(
    SemiDETR(DummyDETR(), cfg),
    cfg,
    LabeledDataset(FakeBase(True), tf),
    UnlabeledDataset(FakeBase(False), tf),
    device="cpu",
)
tr = mk(cfg)
tr.train()
cfg2 = SemiDETRConfig(**{**cfg.__dict__, "resume": d + "/iter_0000003.pt", "total_iters": 6})
tr2 = mk(cfg2)
assert tr2.it == 3 and tr2.model.teacher_ready
tr2.train()
assert tr2.it == 6
print("trainer/resume ok")

sys.argv = ["x", "--detr-variant", "M", "--amp", "false", "--score-thr", "0.5", "--resume", "a.pt"]
a = parse_args()
assert a.detr_variant == "M" and a.amp is False and a.score_thr == 0.5 and a.resume == "a.pt", a
print("ALL OK")
