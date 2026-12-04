"""Training-recipe helpers of the DeiT paper: Mixup / CutMix with label smoothing, and a weight EMA.

Not part of the model: use them next to ``components.vit.deit`` (``DeiT``, ``DeiTDistillationLoss``,
``deit_param_groups``). Defaults are the DeiT recipe (mixup 0.8, cutmix 1.0, switch probability 0.5, label smoothing
0.1, EMA decay 0.99996).

Example:
    >>> mix = MixupCutmix(num_classes=1000)
    >>> images, targets = mix(images, labels)          # targets: (B, num_classes) soft labels
    >>> loss = criterion(images, model(images), targets)   # DeiTDistillationLoss(soft_target_cross_entropy, ...)
    >>> ema.update(model)                                # after optimizer.step()
"""

import copy

import torch
import torch.nn as nn


class MixupCutmix:
    """Batch-wise Mixup / CutMix (as timm's ``Mixup`` in ``mode="batch"``), returning smoothed soft targets.

    One ``lambda`` per batch; every sample is mixed with the batch flipped along dim 0. With probability ``switch_prob``
    CutMix is used (if ``cutmix_alpha > 0``), otherwise Mixup. With probability ``1 - prob`` the batch stays unmixed
    (targets are then only label-smoothed). CutMix's lambda is corrected to the area that was really pasted.
    """

    def __init__(
        self,
        num_classes: int,
        mixup_alpha: float = 0.8,
        cutmix_alpha: float = 1.0,
        prob: float = 1.0,
        switch_prob: float = 0.5,
        label_smoothing: float = 0.1,
    ):
        if mixup_alpha <= 0 and cutmix_alpha <= 0:
            raise ValueError("mixup_alpha or cutmix_alpha must be positive")
        if not 0.0 <= label_smoothing < 1.0:
            raise ValueError("label_smoothing must be in [0, 1)")
        self.num_classes = num_classes
        self.mixup_alpha, self.cutmix_alpha = mixup_alpha, cutmix_alpha
        self.prob, self.switch_prob = prob, switch_prob
        self.label_smoothing = label_smoothing

    def _smooth(self, labels: torch.Tensor) -> torch.Tensor:
        off = self.label_smoothing / self.num_classes
        target = torch.full((labels.shape[0], self.num_classes), off, device=labels.device)
        return target.scatter_(1, labels[:, None].long(), 1.0 - self.label_smoothing + off)

    def __call__(self, images: torch.Tensor, labels: torch.Tensor):
        """Mix ``images`` (B, C, H, W) in place; returns ``(images, soft_targets)``. Uses the global torch RNG."""
        target = self._smooth(labels)
        if images.shape[0] < 2 or torch.rand(1).item() >= self.prob:
            return images, target
        use_cutmix = self.cutmix_alpha > 0 and (self.mixup_alpha <= 0 or torch.rand(1).item() < self.switch_prob)
        alpha = self.cutmix_alpha if use_cutmix else self.mixup_alpha
        lam = float(torch.distributions.Beta(alpha, alpha).sample())
        if use_cutmix:
            height, width = images.shape[-2:]
            cut = (1.0 - lam) ** 0.5
            cut_h, cut_w = int(height * cut), int(width * cut)
            cy, cx = int(torch.randint(height, (1,))), int(torch.randint(width, (1,)))
            y0, y1 = max(cy - cut_h // 2, 0), min(cy + cut_h // 2, height)
            x0, x1 = max(cx - cut_w // 2, 0), min(cx + cut_w // 2, width)
            images[:, :, y0:y1, x0:x1] = images[:, :, y0:y1, x0:x1].flip(0)  # flip only the pasted region
            lam = 1.0 - (y1 - y0) * (x1 - x0) / (height * width)  # area that was really pasted
        else:
            partner = images.flip(0)  # copy first: the in-place mix below must not see its own result
            images = images.mul_(lam).add_(partner, alpha=1.0 - lam)
        return images, target * lam + target.flip(0) * (1.0 - lam)


class ModelEMA:
    """Exponential moving average of the weights (DeiT: decay 0.99996), evaluated instead of the raw weights.

    ``update(model)`` after every optimizer step; parameters are averaged, buffers (e.g. BatchNorm statistics) copied.
    ``decay`` ramps up with ``warmup``: ``min(decay, (1 + n) / (10 + n))`` for the first updates (``n`` = update count).
    """

    def __init__(self, model: nn.Module, decay: float = 0.99996, warmup: bool = True):
        self.module = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay, self.warmup, self.updates = decay, warmup, 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        decay = min(self.decay, (1 + self.updates) / (10 + self.updates)) if self.warmup else self.decay
        ema_params = [p for p in self.module.parameters()]
        params = [p.detach() for p in model.parameters()]
        torch._foreach_mul_(ema_params, decay)
        torch._foreach_add_(ema_params, params, alpha=1.0 - decay)
        for ema_buf, buf in zip(self.module.buffers(), model.buffers(), strict=True):
            ema_buf.copy_(buf)

    def state_dict(self) -> dict:
        return {"module": self.module.state_dict(), "updates": self.updates}

    def load_state_dict(self, state: dict) -> None:
        self.module.load_state_dict(state["module"])
        self.updates = state["updates"]


def _smoke_test():
    torch.manual_seed(0)
    k = 10
    mix = MixupCutmix(k)
    labels = torch.arange(6) % k

    # targets are probability vectors; smoothing alone (prob=0) keeps images
    img = torch.randn(6, 3, 32, 32)
    same, tgt = MixupCutmix(k, prob=0.0)(img.clone(), labels)
    assert torch.equal(same, img) and torch.allclose(tgt.sum(1), torch.ones(6)) and abs(tgt[0, 0] - 0.91) < 1e-6

    # Mixup: x' = lam x + (1 - lam) flip(x), targets mixed with the same lambda
    m = MixupCutmix(k, cutmix_alpha=0.0, label_smoothing=0.0)
    out, tgt = m(img.clone(), labels)
    lam_est = ((out[0] - img[5]) / (img[0] - img[5])).median().item()
    assert abs(tgt[0, labels[0]] - lam_est) < 1e-4 and abs(tgt[0, labels[5]] - (1 - lam_est)) < 1e-4, (lam_est, tgt[0])

    # CutMix: pasted pixels come from the partner, lambda = kept area
    c = MixupCutmix(k, mixup_alpha=0.0, label_smoothing=0.0)
    for _ in range(20):
        out, tgt = c(img.clone(), labels)
        pasted = (out[0] != img[0]).any(0).float().mean().item()
        assert abs(tgt[0, labels[0]] - (1 - pasted)) < 1e-6 and torch.allclose(tgt.sum(1), torch.ones(6))
    # batch of one stays unmixed
    one, t1 = mix(img[:1].clone(), labels[:1])
    assert torch.equal(one, img[:1]) and torch.allclose(t1.sum(1), torch.ones(1))

    # EMA: formula, warm-up and buffers
    net = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4))
    ema = ModelEMA(net, decay=0.9, warmup=False)
    w0 = ema.module[0].weight.clone()
    with torch.no_grad():
        net[0].weight.add_(1.0)
    net.train()
    net(torch.randn(8, 4))
    ema.update(net)
    assert torch.allclose(ema.module[0].weight, 0.9 * w0 + 0.1 * net[0].weight, atol=1e-6)
    assert torch.equal(ema.module[1].running_mean, net[1].running_mean) and not ema.module.training
    assert all(not p.requires_grad for p in ema.module.parameters())
    warm = ModelEMA(net, decay=0.99996)
    warm.update(net)
    assert warm.updates == 1
    ema2 = ModelEMA(net)
    ema2.load_state_dict(ema.state_dict())
    assert ema2.updates == ema.updates

    # end to end with DeiT: mixed batch, distillation loss, EMA
    from components.vit.deit import DeiTDistillationLoss, deit_param_groups, deit_tiny, soft_target_cross_entropy

    model = deit_tiny(num_classes=k).train()
    teacher = nn.Sequential(nn.Flatten(), nn.Linear(3 * 224 * 224, k)).eval()
    crit = DeiTDistillationLoss(soft_target_cross_entropy, teacher, "hard")
    opt = torch.optim.AdamW(deit_param_groups(model), lr=1e-3)
    ema = ModelEMA(model)
    for _ in range(2):
        x, t = MixupCutmix(k)(torch.randn(4, 3, 224, 224), torch.tensor([0, 1, 2, 3]))
        loss = crit(x, model(x), t)
        opt.zero_grad()
        loss.backward()
        opt.step()
        ema.update(model)
        assert torch.isfinite(loss)
    with torch.no_grad():
        assert ema.module(x).shape == (4, k)
    print("DeiT recipe smoke test passed")


if __name__ == "__main__":
    _smoke_test()
