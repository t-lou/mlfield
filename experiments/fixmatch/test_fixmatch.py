import json
import math
import random

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from components.augmentation.fixmatch import CTA_OPS, RANDAUGMENT_OPS, CTAugment, RandAugment, cutout, weak_augment
from components.cnn.baseline_train_config import FixMatchTrainConfig
from components.cnn.wide_resnet import WIDE_RESNETS, WideResNet
from components.dataset.classifier_dataset import ImageArrays, InfiniteSampler, find_images, labeled_split
from components.utils.checkpoint_io import load_checkpoint
from PIL import Image

from experiments.fixmatch import fixmatch
from experiments.supervised_baselines.classifier.classifier_model import load_classifier


def _image(seed=0, size=32):
    return np.random.default_rng(seed).integers(0, 256, (size, size, 3), dtype=np.uint8)


def test_weak_augment_shifts_with_reflection(monkeypatch):
    image = _image()
    monkeypatch.setattr(random, "randint", lambda low, high: low)  # the largest shift down and right
    shifted = weak_augment(image, flip=False, shift=0.125)
    assert np.array_equal(shifted[4:, 4:], image[:-4, :-4])
    assert np.array_equal(shifted[:4, 4:], image[4:0:-1, :-4])  # reflected, not filled
    assert np.array_equal(weak_augment(image, flip=False, shift=0), image)


def test_weak_augment_flip_is_optional():
    image = _image()
    views = {weak_augment(image, flip=True, shift=0).tobytes() for _ in range(64)}
    assert views == {image.tobytes(), image[:, ::-1].tobytes()}


def test_cutout_is_gray_and_bounded():
    random.seed(0)
    black = Image.new("RGB", (32, 32))
    for level in (0.0, 0.5, 1.0):
        pixels = np.asarray(cutout(black, level))
        gray = (pixels == 127).all(axis=2)
        side = 1 + int(level * 32 * 0.499)
        assert 0 < gray.sum() <= side * side and (pixels[~gray] == 0).all()


@pytest.mark.parametrize("size", [32, 96])
def test_every_operation_keeps_size_and_mode(size):
    image = Image.fromarray(_image(size=size))
    for name, op in RANDAUGMENT_OPS.items():
        for u in (0.0, 0.5, 0.999999):
            out = op(image, u)
            assert (out.size, out.mode) == (image.size, "RGB"), name
    for name, (bins, op) in CTA_OPS.items():
        for level in (0.0, 0.5, 1.0):
            out = op(image, *[level] * len(bins))
            assert (out.size, out.mode) == (image.size, "RGB"), name
    assert RandAugment()(image).size == image.size


def test_cta_rates_favour_magnitudes_that_keep_the_prediction():
    cta = CTAugment(depth=2, threshold=0.8, decay=0.9)
    row = cta.rows["rotate"][0]
    assert np.array_equal(cta.probabilities(row), np.ones(17))  # nothing is excluded before anything was measured
    bad = [("rotate", [0.0]), ("identity", []), ("cutout", [0.5])]
    for _ in range(30):
        cta.update(cta.encode(bad)[None], torch.tensor([0.0]))  # the model is completely wrong
    probabilities = cta.probabilities(row)
    assert probabilities[0] == 0 and np.array_equal(probabilities[1:], np.ones(16))
    assert cta.probabilities(cta.rows["cutout"][0])[int(0.5 * 17 * 0.999)] == 0
    random.seed(0)
    for _ in range(100):
        policy = cta.policy(probe=False)
        assert len(policy) == 3 and policy[-1][0] == "cutout"
        assert all(m >= 1 / 17 for name, mags in policy if name == "rotate" for m in mags)


def test_cta_policy_applies_and_encodes():
    cta = CTAugment()
    image = Image.fromarray(_image())
    random.seed(0)
    for _ in range(200):
        policy = cta.policy(probe=True)
        assert cta.apply(image, policy).size == image.size
        assert cta.encode(policy).shape == cta.policy_shape


def test_wide_resnets_match_the_paper_sizes():
    for name, millions in (("wrn_28_2", 1.47), ("wrn_37_2", 5.93)):
        model = WideResNet(10, *WIDE_RESNETS[name])
        assert sum(p.numel() for p in model.parameters()) / 1e6 == pytest.approx(millions, abs=0.01)
    assert WideResNet(10)(torch.zeros(2, 3, 32, 32)).shape == (2, 10)
    assert WideResNet(10, *WIDE_RESNETS["wrn_37_2"])(torch.zeros(2, 3, 96, 96)).shape == (2, 10)


def test_loss_masks_and_averages_over_all_unlabeled():
    labeled = torch.zeros(2, 3)
    weak = torch.tensor([[10.0, 0, 0], [0.1, 0, 0], [0, 10.0, 0], [0, 0, 0]], requires_grad=True)
    strong = torch.randn(4, 3, requires_grad=True)
    l_s, l_u, pseudo, mask = fixmatch.fixmatch_loss(labeled, torch.tensor([0, 1]), weak, strong, 0.95)
    assert mask.tolist() == [True, False, True, False] and pseudo.tolist()[::2] == [0, 1]
    assert l_s.item() == pytest.approx(math.log(3))
    expected = (F.cross_entropy(strong[0:1], torch.tensor([0])) + F.cross_entropy(strong[2:3], torch.tensor([1]))) / 4
    assert l_u.item() == pytest.approx(expected.item())
    l_u.backward()
    assert weak.grad is None and strong.grad[1].abs().sum() == 0  # no gradient for the pseudo label / below tau


def test_learning_rate_schedule():
    assert fixmatch.learning_rate_at(0, 100, 0.03) == 0.03
    assert fixmatch.learning_rate_at(100, 100, 0.03) == pytest.approx(0.03 * math.cos(7 * math.pi / 16))


def test_average_includes_batchnorm_statistics():
    model = torch.nn.BatchNorm1d(2)
    average = fixmatch.AveragedModel(model, decay=0.9)
    with torch.no_grad():
        model.weight.fill_(3.0)
        model.running_mean.fill_(10.0)
    average.update(model)
    assert average.module.weight.tolist() == pytest.approx([1.2, 1.2])
    assert average.module.running_mean.tolist() == pytest.approx([1.0, 1.0])


def test_cached_images_are_shared_not_decoded_twice(dataset):
    samples = [(path, 0) for path in find_images(dataset / "train")]
    every = ImageArrays(samples, 16, cache_max_mb=16)
    head = every.first(5)
    assert len(head) == 5 and head.pixels.data_ptr() == every.pixels.data_ptr()
    assert every.pixels.shape == (24, 16, 16, 3) and np.array_equal(head[4], np.asarray(Image.open(samples[4][0])))


def test_labeled_split_is_balanced_and_reproducible():
    targets = [c for c in range(5) for _ in range(20)]
    chosen = labeled_split(targets, 15, seed=1)
    assert chosen == labeled_split(targets, 15, seed=1) != labeled_split(targets, 15, seed=2)
    assert len(set(chosen)) == 15 and [sum(targets[i] == c for i in chosen) for c in range(5)] == [3] * 5
    for bad in (12, 0, 105):
        with pytest.raises(ValueError):
            labeled_split(targets, bad, seed=0)


def test_infinite_sampler_resumes_where_it_stopped():
    full = iter(InfiniteSampler(7, seed=3))
    first = [next(full) for _ in range(30)]
    assert [p for p, _ in first] == list(range(30))
    assert sorted(i for _, i in first[:7]) == list(range(7))
    resumed = iter(InfiniteSampler(7, seed=3, start=11))
    assert [next(resumed) for _ in range(19)] == first[11:]


def test_find_images_ignores_junk(tmp_path):
    (tmp_path / "a" / "__MACOSX").mkdir(parents=True)
    for name in ("a/1.png", "a/._1.png", "a/__MACOSX/2.png", "a/notes.txt"):
        (tmp_path / name).touch()
    assert find_images(tmp_path) == [str(tmp_path / "a" / "1.png")]


@pytest.fixture
def dataset(tmp_path):
    for split, per_class in (("train", 12), ("test", 4)):
        for label in range(2):
            folder = tmp_path / "data" / split / f"c{label}"
            folder.mkdir(parents=True)
            for i in range(per_class):
                pixels = _image(10 * label + i, size=16) // 2 + 120 * label
                Image.fromarray(pixels.astype(np.uint8)).save(folder / f"{i}.png")
    return tmp_path / "data"


def _config(dataset, output, **changes):
    values = {
        "data_root": str(dataset), "output_dir": str(output), "image_size": 16, "num_labels": 4, "batch_size": 4,
        "mu": 2, "steps": 6, "eval_interval": 3, "threshold": 0.5, "num_workers": 0,
    }  # fmt: skip
    return FixMatchTrainConfig(**{**values, **changes})


@pytest.mark.parametrize("strong", ["ra", "cta"])
def test_train_and_resume(dataset, tmp_path, strong):
    straight = _config(dataset, tmp_path / "straight", strong_augment=strong)
    result = fixmatch.train(straight)
    assert result["step"] == 6 and 0 <= result["top1"] <= 1
    assert [p.name for p in (tmp_path / "straight").glob("*.pth")] == ["epoch_2.pth"]  # only the newest is kept
    lines = (tmp_path / "straight" / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(line)["step"] for line in lines] == [3, 6]
    model, _ = load_classifier(tmp_path / "straight" / "epoch_2.pth", "cpu")
    assert model(torch.zeros(1, 3, 16, 16)).shape == (1, 2)
    with pytest.raises(FileExistsError):
        fixmatch.train(straight)

    # stop after 3 of the same 6 steps (the schedule depends on the total), then resume: same weights
    class Stop(Exception):
        pass

    def stop(*args):
        raise Stop

    part = _config(dataset, tmp_path / "part", strong_augment=strong)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fixmatch, "_prune", stop)  # right after the first checkpoint
        with pytest.raises(Stop):
            fixmatch.train(part)
    part.resume = True
    fixmatch.train(part)
    a, b = (load_checkpoint(tmp_path / name / "epoch_2.pth") for name in ("straight", "part"))
    for key in ("model", "ema"):
        left = a[key]["module"] if key == "ema" else a[key]
        right = b[key]["module"] if key == "ema" else b[key]
        for name in left:
            torch.testing.assert_close(left[name], right[name], msg=f"{key}.{name}")
    if strong == "cta":
        assert torch.equal(a["cta_rates"], b["cta_rates"]) and not torch.equal(
            a["cta_rates"], torch.ones_like(a["cta_rates"])
        )


def test_supervised_baseline_and_extra_unlabeled(dataset, tmp_path):
    assert fixmatch.train(_config(dataset, tmp_path / "supervised", mu=0, steps=3))["l_u"] == 0
    extra = tmp_path / "extra"
    extra.mkdir()
    Image.fromarray(_image(1, size=20)).save(extra / "u.png")  # another size: fitted to image_size
    cfg = _config(dataset, tmp_path / "stl", unlabeled_root=str(extra), steps=3, num_workers=2)
    assert fixmatch.train(cfg)["step"] == 3


def test_flags_and_yaml(monkeypatch, tmp_path):
    path = tmp_path / "config.yaml"
    monkeypatch.setattr("sys.argv", ["x", "--path-config", str(path), "--no-flip", "--num-labels", "40"])
    cfg = fixmatch.parse_args()
    assert (cfg.flip, cfg.num_labels, cfg.mu, cfg.steps) == (False, 40, 7, 2**20) and path.is_file()
    monkeypatch.setattr("sys.argv", ["x", "--path-config", str(path), "--strong-augment", "no"])
    with pytest.raises(ValueError, match="strong_augment"):
        fixmatch.parse_args()
