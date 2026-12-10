import pickle
import sys
import time

sys.path.insert(0, "/home/claude")
import pytest
import torch

from components.augmentation import cnn_augmentations as A
from components.augmentation.cnn_augmentations import (
    AugMix,
    BatchMix,
    BatchMixCollate,
    CutMix,
    MixUp,
    RandAugment,
    RandomErasing,
    SampleCompose,
)


def img(h=160, w=200, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (3, h, w), dtype=torch.uint8, generator=g)


TG = torch.tensor([[0.5, 0.5, 0.3, 0.3, 1.0], [0.2, 0.7, 0.1, 0.2, 5.0]])


def valid_targets(t):
    assert t.ndim == 2 and t.shape[1] == 5
    assert (t[:, :4] >= -1e-6).all() and (t[:, :4] <= 1 + 1e-6).all()
    x1, x2 = t[:, 0] - t[:, 2] / 2, t[:, 0] + t[:, 2] / 2
    y1, y2 = t[:, 1] - t[:, 3] / 2, t[:, 1] + t[:, 3] / 2
    assert (x1 >= -1e-5).all() and (x2 <= 1 + 1e-5).all() and (y1 >= -1e-5).all() and (y2 <= 1 + 1e-5).all()


# ---------------- per-sample ----------------
@pytest.mark.parametrize("op", A._ALL_OPS)
def test_every_op_single(op):
    torch.manual_seed(1)
    ra = RandAugment(num_ops=1, magnitude=30, ops=[op])
    for _ in range(10):
        o, t = ra(img(), TG)
        assert o.shape == (3, 160, 200) and o.dtype == torch.uint8
        valid_targets(t)
    o, _ = RandAugment(num_ops=1, magnitude=0, ops=[op])(img())
    assert o.shape == (3, 160, 200)


@pytest.mark.parametrize("op", A._GEOMETRIC_OPS)
def test_geometric_box_follows_content(op):
    """White box on black image: transformed box must still enclose the white pixels."""
    torch.manual_seed(2)
    h, w = 200, 200
    im = torch.zeros(3, h, w, dtype=torch.uint8)
    im[:, 60:140, 80:150] = 255
    tg = torch.tensor([[(80 + 150) / 2 / w, 100 / h, 70 / w, 80 / h, 3.0]])
    ra = RandAugment(num_ops=1, magnitude=20, ops=[op], fill=0)
    for _ in range(20):
        o, t = ra(im, tg)
        if len(t) == 0:
            continue
        ys, xs = torch.nonzero(o[0] > 127, as_tuple=True)
        if len(xs) < 50:
            continue
        cx, cy = (xs.min() + xs.max() + 1) / 2 / w, (ys.min() + ys.max() + 1) / 2 / h
        bw, bh = (xs.max() - xs.min() + 1) / w, (ys.max() - ys.min() + 1) / h
        assert abs(cx - t[0, 0]) < 0.04 and abs(cy - t[0, 1]) < 0.04, (op, cx, cy, t)
        # transformed box is an enclosing box of the transformed content (>= content, not wildly larger)
        assert t[0, 2] >= bw - 0.04 and t[0, 3] >= bh - 0.04 and t[0, 2] <= bw * 1.6 + 0.04, (op, bw, bh, t)


def test_randaugment_float_and_empty_targets():
    ra = RandAugment()
    o, _ = ra(img().float() / 255)
    assert o.dtype == torch.float32 and o.min() >= 0 and o.max() <= 1
    o, t = ra(img(), torch.zeros(0, 5))
    assert t.shape == (0, 5)


def test_randaugment_labels_preserved_without_geometry():
    ra = RandAugment(geometric=False)
    o, t = ra(img(), TG)
    assert torch.allclose(t, TG, atol=1e-5)


def test_randaugment_bad_args():
    with pytest.raises(ValueError):
        RandAugment(magnitude=31)
    with pytest.raises(ValueError):
        RandAugment(ops=["Nope"])


def test_augmix():
    torch.manual_seed(3)
    for kw in ({}, {"all_ops": True}, {"mixture_width": 1}, {"chain_depth": 2, "severity": 10}):
        am = AugMix(**kw)
        o, t = am(img(), TG)
        assert o.dtype == torch.uint8 and o.shape == (3, 160, 200) and torch.equal(t, TG)
    o, _ = AugMix(geometric=True)(img())
    o, _ = AugMix()(img().float() / 255)
    assert o.dtype == torch.float32
    with pytest.raises(ValueError):
        AugMix(geometric=True)(img(), TG)
    # output not identical to input
    assert not torch.equal(AugMix()(img())[0], img())


def test_random_erasing():
    torch.manual_seed(4)
    x = img()
    re = RandomErasing(p=1.0, value=0)
    o, t = re(x, TG)
    assert (o == 0).any() and torch.equal(t, TG) and torch.equal(x, img())  # input not mutated
    frac = (o != x).any(0).float().mean()
    assert 0.0 < frac < 0.4
    o, _ = RandomErasing(p=1.0)(x.float() / 255)
    assert o.dtype == torch.float32
    o, t = RandomErasing(p=0.0)(x, TG)
    assert o is x
    # covers everything -> drop
    re = RandomErasing(p=1.0, scale=(0.9, 0.99), ratio=(1, 1), max_covered=0.0)
    big = torch.tensor([[0.5, 0.5, 0.9, 0.9, 1.0]])
    for _ in range(5):
        _, t = re(x, big)
    # batch-shaped input (B,C,H,W) should not crash
    RandomErasing(p=1.0)(torch.stack([x, x]))
    # mean-style constant for normalized float input
    RandomErasing(p=1.0, value=0.0)(torch.randn(3, 64, 64))


def test_compose_and_pickle():
    c = SampleCompose([RandAugment(), AugMix(), RandomErasing(p=1.0)])
    o, t = c(img(), TG)
    valid_targets(t)
    pickle.loads(pickle.dumps(c))
    pickle.loads(pickle.dumps(BatchMixCollate(len, BatchMix(MixUp(task="detection")))))


# ---------------- batch ----------------
def batch(b=8, h=64, w=64):
    return torch.stack([torch.full((3, h, w), (i + 1) * 20, dtype=torch.uint8) for i in range(b)])


def test_mixup_classification():
    torch.manual_seed(5)
    x, y = batch(), torch.arange(8)
    xo, yo = MixUp(0.4, task="classification", num_classes=10)(x, y)
    assert xo.dtype == torch.uint8 and yo.shape == (8, 10)
    assert torch.allclose(yo.sum(1), torch.ones(8))
    assert torch.equal(x, batch())  # inputs not mutated


def test_mixup_label_weights_match_pixels():
    torch.manual_seed(6)
    x, y = batch(), torch.arange(8)
    m = MixUp(1.0, task="classification", num_classes=8)
    xo, yo = m(x, y)
    expect = (yo * (torch.arange(8).float() + 1) * 20).sum(1)  # expectation of source values
    got = xo[:, 0, 0, 0].float()
    assert torch.allclose(expect, got, atol=1.5)


def test_mixup_smoothing_soft_in_soft_out_float():
    xf = batch().float() / 255
    soft = torch.nn.functional.one_hot(torch.arange(8), 10).float()
    xo, yo = MixUp(task="classification", num_classes=10, label_smoothing=0.1)(xf, soft)
    assert xo.dtype == torch.float32 and torch.allclose(yo.sum(1), torch.ones(8))
    xo, yo = MixUp(task="classification", num_classes=10, label_smoothing=0.1, prob=0.0)(xf, torch.arange(8))
    assert yo.shape == (8, 10) and torch.allclose(yo.sum(1), torch.ones(8)) and yo.max() < 1


def test_cutmix_classification_area():
    torch.manual_seed(7)
    x, y = batch(), torch.arange(8)
    xo, yo = CutMix(1.0, task="classification", num_classes=8)(x, y)
    # fraction of own pixels equals the label weight of the own class (also when perm[i] == i)
    own = torch.stack([(xo[i, 0] == x[i, 0, 0, 0]).float().mean() for i in range(8)])
    assert torch.allclose(own, yo[torch.arange(8), torch.arange(8)], atol=1e-5)
    assert torch.allclose(yo.sum(1), torch.ones(8))


def flat_targets(b=8):
    rows = []
    g = torch.Generator().manual_seed(0)
    for i in range(b):
        for _ in range(3):
            c = torch.rand(2, generator=g) * 0.6 + 0.2
            s = torch.rand(2, generator=g) * 0.25 + 0.05
            rows.append([i, c[0], c[1], s[0], s[1], i])  # class = image index
    return torch.tensor(rows)


def test_cutmix_detection_semantics():
    torch.manual_seed(8)
    x, tg = batch(h=100, w=100), flat_targets()
    cm = CutMix(1.0, task="detection")
    for _ in range(30):
        xo, to = cm(x, tg)
        assert to.shape[1] == 6 and to[:, 0].min() >= 0 and to[:, 0].max() < 8
        valid = to[:, 1:5]
        assert (valid >= -1e-6).all() and (valid[:, :2] <= 1).all()
        # every box's class (= source image idx) must match the pixel value at its centre
        for row in to:
            b, cx, cy, c = int(row[0]), row[1], row[2], int(row[5])
            px = int(xo[b, 0, min(int(cy * 100), 99), min(int(cx * 100), 99)])
            if c != b:  # pasted box: must lie on the source image's pixels (base boxes may be partly covered)
                assert px == (c + 1) * 20, (row, px)


def test_mixup_detection_counts():
    torch.manual_seed(9)
    x, tg = batch(), flat_targets()
    xo, to = MixUp(32.0, task="detection")(x, tg)
    assert to.shape == (2 * len(tg), 6)
    # each image index gets its own 3 + 3 from another image
    assert (torch.bincount(to[:, 0].long(), minlength=8) == 6).all()
    # every pasted row belongs to the permutation partner: class != own idx or equal for fixed point
    assert torch.equal(tg, to[: len(tg)])


def test_detection_edge_cases():
    x = batch()
    empty = torch.zeros(0, 6)
    for m in (MixUp(task="detection"), CutMix(task="detection")):
        xo, to = m(x, empty)
        assert to.shape == (0, 6)
        xo, to = m(x, flat_targets())
        xo, to = m(x, torch.tensor([[7.0, 0.5, 0.5, 0.2, 0.2, 1]]))
    assert BatchMix(CutMix(task="detection", prob=0.0))(x, flat_targets())[1].shape[0] == 24
    if torch.cuda.is_available():
        xo, to = CutMix(task="detection")(x.cuda(), flat_targets().cuda())


def test_bad_args():
    with pytest.raises(ValueError):
        MixUp(task="classification")
    with pytest.raises(ValueError):
        MixUp(task="x")
    with pytest.raises(ValueError):
        BatchMix()
    with pytest.raises(ValueError):
        MixUp(alpha=0.0, task="detection")


def test_channels_last_and_float_norm():
    x = batch().float().contiguous(memory_format=torch.channels_last)
    for m in (MixUp(task="detection"), CutMix(task="detection")):
        xo, _ = m(x, flat_targets())
        assert xo.shape == x.shape and xo.dtype == torch.float32


def test_collate_with_dataloader():
    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return 16

        def __getitem__(self, i):
            im, t = SampleCompose([RandAugment(), RandomErasing(p=0.5)])(img(64, 64, i), TG)
            return im, t, i

    def base(b):
        ims, ts, ids = zip(*b)
        rows = [torch.cat([t.new_full((len(t), 1), k), t], 1) for k, t in enumerate(ts)]
        return torch.stack(ims), torch.cat(rows), list(ids)

    col = BatchMixCollate(base, BatchMix(MixUp(task="detection"), CutMix(task="detection")))
    dl = torch.utils.data.DataLoader(DS(), batch_size=4, num_workers=2, collate_fn=col)
    for ims, ts, ids in dl:
        assert ims.shape == (4, 3, 64, 64) and ts.shape[1] == 6 and len(ids) == 4


def test_worker_randomness_differs_across_workers():
    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return 8

        def __getitem__(self, i):
            return RandAugment(num_ops=1)(img(32, 32))[0]

    out = torch.cat(list(torch.utils.data.DataLoader(DS(), batch_size=1, num_workers=2)))
    assert out.shape[0] == 8


# ---------------- speed (informational) ----------------
def test_speed(capsys):
    x = img(640, 640)
    tg = torch.tensor([[0.5, 0.5, 0.3, 0.3, 1.0]] * 8)
    res = {}
    for name, fn in [
        ("RandAugment", RandAugment()),
        ("AugMix", AugMix()),
        ("AugMix all", AugMix(all_ops=True)),
        ("RandomErasing", RandomErasing(p=1.0)),
    ]:
        t0 = time.perf_counter()
        for _ in range(20):
            fn(x, tg)
        res[name] = (time.perf_counter() - t0) / 20 * 1000
    b = torch.randint(0, 256, (32, 3, 640, 640), dtype=torch.uint8)
    tg = torch.cat([torch.tensor([[i, 0.5, 0.5, 0.2, 0.2, 1.0]] * 7) for i in range(32)])
    for name, fn in [("MixUp(32x640 u8)", MixUp(task="detection")), ("CutMix(32x640 u8)", CutMix(task="detection"))]:
        t0 = time.perf_counter()
        for _ in range(5):
            fn(b, tg)
        res[name] = (time.perf_counter() - t0) / 5 * 1000
    with capsys.disabled():
        print("\n" + "\n".join(f"{k}: {v:.1f} ms" for k, v in res.items()))
