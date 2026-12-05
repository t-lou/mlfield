"""Canonical DeiT (Touvron et al., "Training data-efficient image transformers & distillation through attention").

Built on the existing ``VitEncoder`` (patch embedding, transformer blocks, final norm are reused). What makes it a
DeiT compared to the plain encoder:

- a second learnable *distillation token* next to the class token (token order ``[cls, dist, patches]``),
- learnable position embeddings for all ``2 + N`` tokens (truncated normal, std 0.02) instead of the fixed sin-cos
  buffer; they are bicubically resized for other input sizes (e.g. fine-tuning at 384 px),
- two linear classifier heads: ``head`` (on the class token) and ``head_dist`` (on the distillation token),
- training: ``forward`` returns ``(logits, logits_dist)``; inference: the average of both heads,
- ``DeiTDistillationLoss``: hard (default) or soft distillation from a teacher, as in the paper (``alpha = 0.5``),
- ``distilled=False`` gives the plain DeiT/ViT recipe model (class token and one head only).

Variants follow the paper (patch 16, 224 px, qkv bias, drop path 0.1): Ti = ViTVariant.T (192/12/3),
S = ViTVariant.S (384/12/6), B = ViTVariant.B (768/12/12).

Example:
    >>> model = deit_small(num_classes=1000)               # distilled DeiT-S
    >>> teacher = torchvision.models.regnet_y_16gf(...)    # any classifier producing logits
    >>> criterion = DeiTDistillationLoss(soft_target_cross_entropy, teacher, "hard", alpha=0.5)
    >>> loss = criterion(images, model(images), targets)    # model in train mode -> (logits, logits_dist)
    >>> model.eval(); logits = model(images)                # average of both heads
"""

import math
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from components.vit.vit_config import ViTConfig, ViTVariant
from components.vit.vit_encoder import VitEncoder


class _GeluLinearFunction(torch.autograd.Function):
    """``F.linear(F.gelu(h), weight, bias)`` that stores ``h`` only and recomputes ``gelu(h)`` in the backward pass.

    The plain version keeps both the pre-activation ``h`` (for the GELU backward) and ``gelu(h)`` (for the weight
    gradient of the second MLP layer): two ``(B, N, 4 * dim)`` tensors per block, the largest part of a block's
    activations. Recomputing the cheap element-wise GELU removes one of them (exact, same result).
    """

    @staticmethod
    def forward(ctx, h, weight, bias):
        ctx.save_for_backward(h, weight)
        ctx.has_bias = bias is not None
        return F.linear(F.gelu(h), weight, bias)

    @staticmethod
    def backward(ctx, grad_out):
        h, weight = ctx.saved_tensors
        grad_out = grad_out.to(h.dtype)
        with torch.enable_grad():
            h_ = h.detach().requires_grad_(True)
            g = F.gelu(h_)
        grad_g = grad_out @ weight
        grad_h = torch.autograd.grad(g, h_, grad_g)[0] if ctx.needs_input_grad[0] else None
        grad_w = (
            grad_out.reshape(-1, grad_out.shape[-1]).t() @ g.detach().reshape(-1, g.shape[-1])
            if ctx.needs_input_grad[1]
            else None
        )
        grad_b = grad_out.reshape(-1, grad_out.shape[-1]).sum(0) if ctx.has_bias and ctx.needs_input_grad[2] else None
        return grad_h, grad_w, grad_b


def _mlp_is_fusable(blk) -> bool:
    mlp = blk.mlp
    return (
        len(mlp) == 5
        and isinstance(mlp[1], nn.GELU)
        and mlp[1].approximate == "none"
        and mlp[2].p == 0.0
        and mlp[4].p == 0.0
    )


def _block_forward_lean(blk, x: torch.Tensor) -> torch.Tensor:
    """``VitBlock.forward`` (no padding mask) with a memory-lean MLP (see ``_GeluLinearFunction``). Same result."""
    if not _mlp_is_fusable(blk):
        return blk(x)
    batch, tokens, dim = x.shape
    qkv = blk.qkv(blk.norm1(x)).reshape(batch, tokens, 3, blk.num_heads, blk.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    out = F.scaled_dot_product_attention(q, k, v, dropout_p=blk.attn_drop.p if blk.training else 0.0)
    x = x + blk.drop_path(blk.proj_drop(blk.proj(out.transpose(1, 2).reshape(batch, tokens, dim))))
    h = blk.mlp[0](blk.norm2(x))
    fc2 = blk.mlp[3]
    weight, bias = fc2.weight, fc2.bias
    if torch.is_autocast_enabled(h.device.type):
        dtype = torch.get_autocast_dtype(h.device.type)
        h, weight, bias = h.to(dtype), weight.to(dtype), None if bias is None else bias.to(dtype)
    return x + blk.drop_path(_GeluLinearFunction.apply(h, weight, bias))


def _block_on_first_tokens(blk, x: torch.Tensor, n: int) -> torch.Tensor:
    """``VitBlock`` output for the first ``n`` tokens only, exactly (all tokens still serve as keys / values).

    Used for the last block: the heads read just the class / distillation token, so queries, projection and MLP of the
    ~196 patch tokens are dead computation (about 1/12 of the network). Identical to ``blk(x)[:, :n]`` (also in the
    drop-path random stream; only element-wise dropout with p > 0 consumes the random numbers differently).
    """
    batch, tokens, dim = x.shape
    heads, head_dim = blk.num_heads, blk.head_dim
    xn = blk.norm1(x)
    weight, bias = blk.qkv.weight, blk.qkv.bias
    q = F.linear(xn[:, :n], weight[:dim], None if bias is None else bias[:dim])
    kv = F.linear(xn, weight[dim:], None if bias is None else bias[dim:])
    q = q.reshape(batch, n, heads, head_dim).transpose(1, 2)
    k, v = kv.reshape(batch, tokens, 2, heads, head_dim).permute(2, 0, 3, 1, 4).unbind(0)
    out = F.scaled_dot_product_attention(q, k, v, dropout_p=blk.attn_drop.p if blk.training else 0.0)
    out = blk.proj_drop(blk.proj(out.transpose(1, 2).reshape(batch, n, dim)))
    x = x[:, :n] + blk.drop_path(out)
    return x + blk.drop_path(blk.mlp(blk.norm2(x)))


def deit_param_groups(model: nn.Module, weight_decay: float = 0.05) -> list[dict]:
    """Optimizer groups of the DeiT recipe: no weight decay for biases, norm weights, ``pos_embed`` and the tokens."""
    skip = set(model.no_weight_decay()) if hasattr(model, "no_weight_decay") else set()
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (no_decay if param.ndim <= 1 or name in skip else decay).append(param)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


class DeiT(VitEncoder):
    """DeiT classifier (``distilled=True``: class + distillation token, two heads)."""

    def __init__(
        self,
        config: ViTConfig | None = None,
        *,
        num_classes: int = 1000,
        distilled: bool = True,
    ):
        """
        Args:
            config: ViT configuration. Defaults to DeiT-S (``ViTVariant.S``, qkv bias, drop path 0.1). Must have
                ``add_cls_token=True``.
            num_classes: Number of classes (0 = no heads, ``forward`` returns the pooled features).
            distilled: Add the distillation token and ``head_dist``.
        """
        if config is None:
            config = ViTConfig.from_variant(ViTVariant.S, qkv_bias=True, drop_path_rate=0.1)
        if not config.add_cls_token:
            raise ValueError("DeiT needs a class token (add_cls_token=True)")
        if not config.qkv_bias:
            warnings.warn(
                "DeiT uses qkv bias; the given config has qkv_bias=False (non-canonical, no pretrained compatibility)",
                stacklevel=2,
            )
        super().__init__(config=config)

        self.num_classes = num_classes
        self.distilled = distilled
        self.grad_checkpointing = False
        self.checkpoint_blocks = len(self.blocks)
        self.lean_mlp = True  # training: recompute GELU in the backward pass (less activation memory, same result)
        self.num_extra_tokens = 2 if distilled else 1
        dim = self.embed_dim

        self.dist_token = nn.Parameter(torch.zeros(1, 1, dim)) if distilled else None
        # learnable position embedding for [cls, (dist), patches] replaces the fixed sin-cos buffer
        grid = config.base_res // config.patch_size
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_extra_tokens + grid * grid, dim))

        self.head = nn.Linear(dim, num_classes) if num_classes > 0 else nn.Identity()
        self.head_dist = nn.Linear(dim, num_classes) if (distilled and num_classes > 0) else None

        self._init_deit()
        # canonical DeiT / timm use LayerNorm eps 1e-6 (the shared VitBlock keeps torch's default 1e-5)
        for module in self.modules():
            if isinstance(module, nn.LayerNorm):
                module.eps = 1e-6

    def no_weight_decay(self) -> set[str]:
        """Parameters that the DeiT recipe excludes from weight decay (in addition to biases and norm weights)."""
        return {"pos_embed", "cls_token", "dist_token"}

    def _init_deit(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        if self.dist_token is not None:
            nn.init.trunc_normal_(self.dist_token, std=0.02)
        for head in (self.head, self.head_dist):
            if isinstance(head, nn.Linear):
                nn.init.trunc_normal_(head.weight, std=0.02)
                nn.init.zeros_(head.bias)

    # ------------------------------------------------------------------ tokens
    def interpolate_pos_encoding(self, H: int, W: int) -> torch.Tensor:
        """Position embeddings for an ``H x W`` patch grid (bicubic resize of the patch part, extras kept)."""
        n_extra = self.num_extra_tokens
        n_patch = self.pos_embed.shape[1] - n_extra
        old = math.isqrt(n_patch)
        if old == H and old == W:
            return self.pos_embed
        extra, spatial = self.pos_embed[:, :n_extra], self.pos_embed[:, n_extra:]
        spatial = spatial.float().reshape(1, old, old, -1).permute(0, 3, 1, 2)
        spatial = F.interpolate(spatial, size=(H, W), mode="bicubic", align_corners=False)
        spatial = spatial.permute(0, 2, 3, 1).reshape(1, H * W, -1).to(self.pos_embed.dtype)
        return torch.cat([extra, spatial], dim=1)

    def _tokenize(self, imgs: torch.Tensor) -> torch.Tensor:
        batch = imgs.shape[0]
        x = self.patch_embed(imgs)
        pos = self.interpolate_pos_encoding(imgs.shape[2] // self._patch_size, imgs.shape[3] // self._patch_size)
        tokens = [self.cls_token.expand(batch, -1, -1)]
        if self.distilled:
            tokens.append(self.dist_token.expand(batch, -1, -1))
        tokens.append(x)
        return torch.cat(tokens, dim=1) + pos

    def set_grad_checkpointing(self, enable: bool = True, fraction: float = 1.0) -> "DeiT":
        """Recompute block activations in the backward pass (training only): less memory, more time.

        ``fraction`` < 1 checkpoints only the first ``ceil(fraction * depth)`` blocks (e.g. 0.5: about half of the
        activation memory saved for roughly half of the recompute time), to just fit a given GPU.
        """
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("fraction must be in [0, 1]")
        self.grad_checkpointing = enable
        self.checkpoint_blocks = math.ceil(fraction * len(self.blocks))
        return self

    def _block_fn(self, x: torch.Tensor, blk) -> torch.Tensor:
        if self.lean_mlp and self.training and torch.is_grad_enabled():
            return _block_forward_lean(blk, x)
        return blk(x)

    def _run(self, fn, x, *args, checkpointed: bool = True):
        if checkpointed and self.grad_checkpointing and self.training and torch.is_grad_enabled() and x.requires_grad:
            return checkpoint(fn, x, *args, use_reentrant=False)  # RNG state (drop path) is restored
        return fn(x, *args)

    def _forward_tokens(self, imgs, patch_keep_mask=None):
        if patch_keep_mask is not None:
            raise NotImplementedError("DeiT does not support patch_keep_mask")
        x = self._tokenize(imgs)
        for i, blk in enumerate(self.blocks):
            x = self._run(self._block_fn, x, blk, checkpointed=i < self.checkpoint_blocks)
        return x, None, False

    def _forward_head_tokens(self, imgs: torch.Tensor) -> torch.Tensor:
        """Normalized class (and distillation) tokens ``(B, n_extra, dim)``: the last block and the final norm
        only process the tokens the heads read (same values as ``forward_features(imgs)[:, :n_extra]``)."""
        x = self._tokenize(imgs)
        for i, blk in enumerate(self.blocks[:-1]):
            x = self._run(self._block_fn, x, blk, checkpointed=i < self.checkpoint_blocks)
        x = self._run(
            lambda t, blk, n: _block_on_first_tokens(blk, t, n),
            x,
            self.blocks[-1],
            self.num_extra_tokens,
            checkpointed=len(self.blocks) - 1 < self.checkpoint_blocks,
        )
        return self.norm(x)

    def forward_visible(self, imgs, keep_idx):
        raise NotImplementedError("DeiT does not support MAE-style visible-patch encoding")

    # ----------------------------------------------------------------- forward
    def forward_features(self, imgs: torch.Tensor) -> torch.Tensor:
        """Normalized tokens ``(B, n_extra + N, dim)`` in the order ``[cls, (dist), patches]``."""
        x, _, _ = self._forward_tokens(imgs)
        return self.norm(x)

    def forward_full(self, imgs, patch_keep_mask=None, return_padding_mask=False):
        if patch_keep_mask is not None:
            raise NotImplementedError("DeiT does not support patch_keep_mask")
        x = self.forward_features(imgs)
        return (x, None) if return_padding_mask else x

    def forward(self, imgs: torch.Tensor, patch_keep_mask=None):
        """Training + distilled: ``(logits, logits_dist)``; otherwise the logits (average of both heads when distilled).

        With ``num_classes=0`` the pooled features (class token, or the mean of class and distillation token) are
        returned instead of logits.
        """
        if patch_keep_mask is not None:
            raise NotImplementedError("DeiT does not support patch_keep_mask")
        x = self._forward_head_tokens(imgs)
        cls = x[:, 0]
        if not self.distilled:
            return self.head(cls)
        dist = x[:, 1]
        if self.head_dist is None:  # num_classes == 0
            return (cls + dist) / 2
        out, out_dist = self.head(cls), self.head_dist(dist)
        if self.training:
            return out, out_dist
        return (out + out_dist) / 2

    # --------------------------------------------------- checkpoint conversion
    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        """Adapt ``pos_embed`` of a checkpoint to this model before loading:

        - another resolution (e.g. 224 px checkpoint into a 384 px model): bicubic resize of the patch part,
        - distilled <-> plain DeiT/ViT: the distillation position is a copy of the class-token position (inserted),
          or dropped. The other keys (``dist_token``, ``head_dist``) are reported by ``strict`` as usual.
        """
        key = prefix + "pos_embed"
        if key in state_dict and state_dict[key].shape != self.pos_embed.shape:
            old = state_dict[key]
            n_extra = self.num_extra_tokens
            if old.ndim == 3 and old.shape[2] == self.pos_embed.shape[2]:
                for old_extra in (n_extra, 1, 2):  # the checkpoint's number of extra tokens (own layout first)
                    old_grid = math.isqrt(old.shape[1] - old_extra)
                    if old_grid > 0 and old_grid * old_grid == old.shape[1] - old_extra:
                        break
                else:
                    old_grid = 0
                if old_grid > 0:
                    new_grid = math.isqrt(self.pos_embed.shape[1] - n_extra)
                    extra, spatial = old[:, :old_extra], old[:, old_extra:]
                    if old_grid != new_grid:
                        spatial = spatial.float().reshape(1, old_grid, old_grid, -1).permute(0, 3, 1, 2)
                        spatial = F.interpolate(spatial, size=(new_grid, new_grid), mode="bicubic", align_corners=False)
                        spatial = spatial.permute(0, 2, 3, 1).reshape(1, new_grid * new_grid, -1).to(old.dtype)
                    if old_extra < n_extra:
                        extra = torch.cat([extra, extra[:, :1].expand(-1, n_extra - old_extra, -1)], dim=1)
                    else:
                        extra = extra[:, :n_extra]
                    state_dict[key] = torch.cat([extra, spatial], dim=1)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )


def convert_timm_state_dict(state_dict: dict) -> dict:
    """Rename the keys of a timm / official-DeiT state dict (``blocks.N.attn.qkv`` ...) to this implementation.

    Only the names differ (``attn.qkv`` -> ``qkv``, ``attn.proj`` -> ``proj``, ``mlp.fc1`` -> ``mlp.0``,
    ``mlp.fc2`` -> ``mlp.3``); the tensor layouts are identical. Not verified against a real timm checkpoint here
    (timm is not installed in the test environment): load with ``strict=True`` and check the first outputs.
    """
    renames = (("attn.qkv", "qkv"), ("attn.proj", "proj"), ("mlp.fc1", "mlp.0"), ("mlp.fc2", "mlp.3"))
    converted = {}
    for key, value in state_dict.items():
        for old, new in renames:
            key = key.replace(old, new)
        converted[key] = value
    return converted


# --------------------------------------------------------------------------- #
# Factories (paper settings: patch 16, 224 px, qkv bias, drop path 0.1)
# --------------------------------------------------------------------------- #
def _make(variant: ViTVariant, num_classes: int, distilled: bool, **kwargs) -> DeiT:
    kwargs.setdefault("qkv_bias", True)
    kwargs.setdefault("drop_path_rate", 0.1)
    return DeiT(ViTConfig.from_variant(variant, **kwargs), num_classes=num_classes, distilled=distilled)


def deit_tiny(num_classes: int = 1000, distilled: bool = True, **kwargs) -> DeiT:
    """DeiT-Ti: 192 dim, 12 blocks, 3 heads (~5.7M params without distillation token / head)."""
    return _make(ViTVariant.T, num_classes, distilled, **kwargs)


def deit_small(num_classes: int = 1000, distilled: bool = True, **kwargs) -> DeiT:
    """DeiT-S: 384 dim, 12 blocks, 6 heads (~22M params)."""
    return _make(ViTVariant.S, num_classes, distilled, **kwargs)


def deit_base(num_classes: int = 1000, distilled: bool = True, **kwargs) -> DeiT:
    """DeiT-B: 768 dim, 12 blocks, 12 heads (~86M params). Use ``base_res=384`` for the fine-tuned 384 px model."""
    return _make(ViTVariant.B, num_classes, distilled, **kwargs)


# --------------------------------------------------------------------------- #
# Distillation loss
# --------------------------------------------------------------------------- #
def soft_target_cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross entropy for soft (Mixup / CutMix) targets ``(B, num_classes)``; hard integer targets are accepted too."""
    logits = logits.float()  # logits are bf16 / fp16 under autocast; the loss is computed in fp32
    if target.dtype in (torch.int32, torch.int64) and target.ndim == 1:
        return F.cross_entropy(logits, target)
    return torch.sum(-target.float() * F.log_softmax(logits, dim=-1), dim=-1).mean()


class DeiTDistillationLoss(nn.Module):
    """Distillation through attention: ``(1 - alpha) * base(cls head, labels) + alpha * distill(dist head, teacher)``.

    - ``"hard"``: cross entropy of the distillation head against the teacher's argmax (paper default, alpha 0.5).
    - ``"soft"``: ``tau^2``-scaled KL divergence between the softened teacher and distillation-head distributions.
    - ``"none"``: only the base criterion (also used when the model returns a single tensor).

    The teacher is evaluated without gradients (put it in ``eval`` mode yourself). It receives the same inputs as
    the student; with different input resolutions / normalisations wrap the teacher accordingly.
    """

    def __init__(
        self,
        base_criterion: nn.Module,
        teacher_model: nn.Module | None,
        distillation_type: str = "hard",
        alpha: float = 0.5,
        tau: float = 1.0,
    ):
        super().__init__()
        if distillation_type not in ("none", "soft", "hard"):
            raise ValueError("distillation_type must be 'none', 'soft' or 'hard'")
        if distillation_type != "none" and teacher_model is None:
            raise ValueError("a teacher model is required for soft / hard distillation")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        self.base_criterion = base_criterion
        self.teacher_model = teacher_model
        if teacher_model is not None:
            teacher_model.eval().requires_grad_(False)
        self.distillation_type = distillation_type
        self.alpha = alpha
        self.tau = tau

    def train(self, mode: bool = True):
        """The teacher stays in eval mode (BatchNorm statistics, dropout), also if the trainer calls ``.train()``."""
        super().train(mode)
        if self.teacher_model is not None:
            self.teacher_model.eval()
        return self

    def forward(self, inputs: torch.Tensor, outputs, labels: torch.Tensor) -> torch.Tensor:
        if isinstance(outputs, torch.Tensor):
            if self.distillation_type != "none":
                raise ValueError(
                    "the model returned a single tensor: distillation needs the (logits, logits_dist) pair that a "
                    "distilled DeiT returns in train mode"
                )
            return self.base_criterion(outputs, labels)
        outputs, outputs_kd = outputs[0].float(), outputs[1].float()
        base_loss = self.base_criterion(outputs, labels)
        if self.distillation_type == "none" or self.alpha == 0.0:
            return base_loss  # no teacher forward needed

        with torch.no_grad():
            teacher_outputs = self.teacher_model(inputs).float()

        if self.distillation_type == "soft":
            t = self.tau
            distill_loss = (
                F.kl_div(
                    F.log_softmax(outputs_kd / t, dim=1),
                    F.log_softmax(teacher_outputs / t, dim=1),
                    reduction="sum",
                    log_target=True,
                )
                * (t * t)
                / outputs_kd.numel()
            )
        else:
            distill_loss = F.cross_entropy(outputs_kd, teacher_outputs.argmax(dim=1))
        return base_loss * (1 - self.alpha) + distill_loss * self.alpha


# --------------------------------------------------------------------------- #
def _smoke_test_invalid_inputs(model, teacher, imgs, labels):
    plain = deit_tiny(num_classes=10, distilled=False).train()
    assert plain(imgs).shape == (2, 10) and plain.dist_token is None and plain.forward_features(imgs).shape[1] == 197
    try:
        DeiTDistillationLoss(soft_target_cross_entropy, teacher, "hard")(imgs, plain(imgs), labels)
        raise SystemExit("expected ValueError")
    except ValueError:
        pass
    try:
        model(imgs, patch_keep_mask=torch.ones(2, 196, dtype=torch.bool))
        raise SystemExit("expected NotImplementedError")
    except NotImplementedError:
        pass


def _smoke_test():
    torch.manual_seed(0)

    # parameter counts of the published models (1000 classes, 224 px)
    expected = {"tiny": 5_717_416, "small": 22_050_664, "base": 86_567_656}
    for name, fn in (("tiny", deit_tiny), ("small", deit_small), ("base", deit_base)):
        plain = sum(p.numel() for p in fn(distilled=False).parameters())
        assert plain == expected[name], (name, plain, expected[name])
    distilled = sum(p.numel() for p in deit_tiny(distilled=True).parameters())
    assert distilled == 5_910_800, distilled  # timm deit_tiny_distilled_patch16_224

    model = deit_tiny(num_classes=10)
    imgs = torch.randn(2, 3, 224, 224)
    labels = torch.tensor([1, 7])

    # train: pair of logits, eval: their average
    model.train()
    out, out_dist = model(imgs)
    assert out.shape == out_dist.shape == (2, 10)
    model.eval()
    with torch.no_grad():
        avg = model(imgs)
        feats = model.forward_features(imgs)
        out_e, out_dist_e = model.head(feats[:, 0]), model.head_dist(feats[:, 1])
    assert feats.shape == (2, 2 + 196, 192)
    assert torch.allclose(avg, (out_e + out_dist_e) / 2, atol=1e-6)

    # token layout: cls and dist tokens differ, and the encoder's attention maps work
    assert not torch.allclose(feats[:, 0], feats[:, 1])
    assert model.get_last_selfattention(imgs).shape == (2, 3, 198, 198)

    # other resolutions (non-square too), position embedding resize
    model.eval()
    with torch.no_grad():
        assert model(torch.randn(1, 3, 160, 256)).shape == (1, 10)

    # loading a 224 px checkpoint into a 384 px model resizes pos_embed
    big = deit_tiny(num_classes=10, base_res=384)
    missing = big.load_state_dict(model.state_dict(), strict=True)
    assert big.pos_embed.shape == (1, 2 + 24 * 24, 192) and not missing.missing_keys

    # distilled <-> plain checkpoints and resolution change in one go
    plain_m = deit_tiny(num_classes=10, distilled=False)
    dist_m = deit_tiny(num_classes=10, base_res=384)
    res = dist_m.load_state_dict(plain_m.state_dict(), strict=False)
    assert set(res.missing_keys) == {"dist_token", "head_dist.weight", "head_dist.bias"} and not res.unexpected_keys
    assert torch.equal(dist_m.pos_embed[:, 0], dist_m.pos_embed[:, 1])  # dist position = copy of the cls position
    back = deit_tiny(num_classes=10, distilled=False).load_state_dict(dist_m.state_dict(), strict=False)
    assert {"dist_token", "head_dist.weight", "head_dist.bias"} == set(back.unexpected_keys) and not back.missing_keys

    # hard / soft / none distillation, gradients reach both heads and the tokens
    teacher = nn.Sequential(nn.Flatten(), nn.Linear(3 * 224 * 224, 10)).eval()
    for kind in ("hard", "soft", "none"):
        model = deit_tiny(num_classes=10).train()
        crit = DeiTDistillationLoss(soft_target_cross_entropy, teacher, kind, alpha=0.5, tau=2.0)
        loss = crit(imgs, model(imgs), labels)
        loss.backward()
        assert torch.isfinite(loss)
        assert model.head.weight.grad is not None
        assert (model.head_dist.weight.grad is not None) == (kind != "none")
        assert model.dist_token.grad is not None  # the token also takes part in attention for the class head
    # soft targets (mixup) for the base loss
    mix = F.one_hot(labels, 10).float() * 0.7 + 0.03
    assert torch.isfinite(soft_target_cross_entropy(torch.randn(2, 10), mix))
    # hard loss equals the explicit formula
    model = deit_tiny(num_classes=10).train()
    outs = model(imgs)
    hard = DeiTDistillationLoss(soft_target_cross_entropy, teacher, "hard", alpha=0.3)(imgs, outs, labels)
    ref = 0.7 * F.cross_entropy(outs[0], labels) + 0.3 * F.cross_entropy(outs[1], teacher(imgs).argmax(1))
    assert torch.allclose(hard, ref, atol=1e-6)

    # non-distilled model: single tensor, no distillation token; invalid inputs raise.
    _smoke_test_invalid_inputs(model, teacher, imgs, labels)

    # the teacher must stay in eval mode when the criterion is switched to train mode
    bn_teacher = nn.Sequential(nn.Flatten(), nn.Linear(3 * 224 * 224, 10), nn.BatchNorm1d(10))
    crit = DeiTDistillationLoss(soft_target_cross_entropy, bn_teacher, "hard")
    crit.train()
    assert not bn_teacher.training and not any(p.requires_grad for p in bn_teacher.parameters())
    before = bn_teacher[2].running_mean.clone()
    crit(imgs, model(imgs), labels)
    assert torch.equal(before, bn_teacher[2].running_mean), "teacher BatchNorm statistics must not update"

    # recipe details: LayerNorm eps and the no-weight-decay set
    assert all(m.eps == 1e-6 for m in model.modules() if isinstance(m, nn.LayerNorm))
    names = dict(model.named_parameters())
    assert model.no_weight_decay() <= set(names)

    # feature mode without heads
    feat_model = deit_tiny(num_classes=0).eval()
    assert feat_model(imgs).shape == (2, 192)

    # pruned last block / norm == full path (eval and train with the same random stream), incl. gradients
    ref = deit_tiny(num_classes=10, drop_path_rate=0.3)
    for mode in (False, True):
        ref.train(mode)
        torch.manual_seed(3)
        a = ref(imgs)
        torch.manual_seed(3)
        feats = ref.forward_features(imgs)
        b = (ref.head(feats[:, 0]), ref.head_dist(feats[:, 1]))
        if not mode:
            b = (b[0] + b[1]) / 2
            assert torch.allclose(a, b, atol=1e-5)
        else:
            assert all(torch.allclose(x, y, atol=1e-5) for x, y in zip(a, b))
    ref.train()
    torch.manual_seed(4)
    g1 = torch.autograd.grad(sum(o.square().sum() for o in ref(imgs)), list(ref.parameters()), allow_unused=True)
    ref.set_grad_checkpointing(True)
    torch.manual_seed(4)
    g2 = torch.autograd.grad(sum(o.square().sum() for o in ref(imgs)), list(ref.parameters()), allow_unused=True)
    for x, y in zip(g1, g2):
        assert (x is None) == (y is None) and (x is None or torch.allclose(x, y, atol=1e-5, rtol=1e-4))
    ref.set_grad_checkpointing(True, fraction=0.5)  # partial checkpointing gives the same gradients too
    torch.manual_seed(4)
    g3 = torch.autograd.grad(sum(o.square().sum() for o in ref(imgs)), list(ref.parameters()), allow_unused=True)
    for x, y in zip(g1, g3):
        assert (x is None) == (y is None) and (x is None or torch.allclose(x, y, atol=1e-5, rtol=1e-4))
    ref.lean_mlp = False  # plain block path: same gradients as the lean MLP
    torch.manual_seed(4)
    g4 = torch.autograd.grad(sum(o.square().sum() for o in ref(imgs)), list(ref.parameters()), allow_unused=True)
    for x, y in zip(g1, g4):
        assert (x is None) == (y is None) and (x is None or torch.allclose(x, y, atol=1e-5, rtol=1e-4))
    ref.lean_mlp = True
    ref.set_grad_checkpointing(False)
    # no_grad / bf16 autocast stay finite and consistent
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        ref.eval()
        assert torch.isfinite(ref(imgs)).all()

    # optimizer groups
    groups = deit_param_groups(ref)
    assert sum(len(g["params"]) for g in groups) == len(list(ref.parameters()))
    assert all(p.ndim >= 2 for p in groups[0]["params"]) and any(q is ref.pos_embed for q in groups[1]["params"])

    # independent plain-torch reference of the architecture (explicit softmax attention, LayerNorm eps 1e-6)
    def reference(m, x):
        b = x.shape[0]
        t = m.patch_embed.proj(x).flatten(2).transpose(1, 2)
        t = torch.cat([m.cls_token.expand(b, -1, -1), m.dist_token.expand(b, -1, -1), t], 1) + m.pos_embed
        ln = lambda z, n: F.layer_norm(z, (z.shape[-1],), n.weight, n.bias, 1e-6)  # noqa: E731
        for blk in m.blocks:
            h = ln(t, blk.norm1)
            q, k, v = blk.qkv(h).reshape(b, -1, 3, blk.num_heads, blk.head_dim).permute(2, 0, 3, 1, 4)
            a = ((q @ k.transpose(-2, -1)) * blk.head_dim**-0.5).softmax(-1)
            t = t + blk.proj((a @ v).transpose(1, 2).reshape(b, -1, m.embed_dim))
            t = t + blk.mlp[3](F.gelu(blk.mlp[0](ln(t, blk.norm2))))
        t = ln(t, m.norm)
        return (m.head(t[:, 0]) + m.head_dist(t[:, 1])) / 2

    ref_model = deit_tiny(num_classes=10).eval()
    with torch.no_grad():
        assert torch.allclose(ref_model(imgs), reference(ref_model, imgs), atol=1e-4, rtol=1e-4)

    # timm-style key names convert to ours
    timm_like = {
        (
            k.replace(".qkv", ".attn.qkv")
            .replace(".proj.", ".attn.proj.")
            .replace("mlp.0", "mlp.fc1")
            .replace("mlp.3", "mlp.fc2")
            if k.startswith("blocks.")
            else k
        ): v
        for k, v in ref_model.state_dict().items()
    }
    assert any("attn.qkv" in k for k in timm_like) and "patch_embed.proj.weight" in timm_like
    deit_tiny(num_classes=10).load_state_dict(convert_timm_state_dict(timm_like), strict=True)

    # losses in fp32 even for bf16 logits
    lb = torch.randn(4, 10).bfloat16()
    assert soft_target_cross_entropy(lb, F.one_hot(torch.arange(4), 10).float()).dtype == torch.float32

    # the encoder pieces stay shared with the plain ViT (no hidden copy)
    assert isinstance(model, VitEncoder) and len(model.blocks) == 12
    print("DeiT smoke test passed")


if __name__ == "__main__":
    _smoke_test()
