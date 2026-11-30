from __future__ import annotations

import torch
from torch import Tensor, nn

from components.mmperc.fusion.perceiver_fusion import (
    ModalityRegistry,
    ModalitySpec,
    PerceiverCore,
    TokenSet,
)


class LatentFusion(nn.Module):
    """
    Multimodal JEPA fusion, built on the same PerceiverCore / ModalityRegistry as
    PerceiverFusionBlock (perceiver_fusion.py) rather than a separate
    reimplementation, so paper-conformance fixes (LN on key/value tokens, first
    cross-attention unshared, latent init, K/V caching, padding masks) apply to both.
    Concretely this backports, vs. the first draft:
      - F.scaled_dot_product_attention instead of manual matmul+softmax
      - learned per-attention logit_scale (temperature) -- matters here at
        least as much as in PerceiverFusionBlock: lidar tokens (a full BEV
        grid) and camera tokens (a per-camera dict) will differ in count by
        orders of magnitude, and an uncalibrated softmax can let the larger
        modality dominate attention mass and starve the smaller one
      - true interleaved Perceiver structure: (cross-attn into all input
        tokens, then latent self-attn), repeated `depth` times, so latents
        can re-query the input after refining themselves -- not a single
        cross-attn pass followed by self-attn-only refinement
      - share_weights, the standard Perceiver parameter-saving trick
      - a real modality registry (ModalityRegistry/ModalitySpec/add_modality)
        instead of a hardcoded 3-tuple of modality names

    Per-camera modality registration (see camera_names below) also fixes the
    "single cam_hw tuple" limitation that both MultiCameraEncoder's caller
    and PerceiverFusionBlock's default 2-modality setup still carry: each
    camera gets its own registered modality and its own spatial hint,
    instead of one hint describing a concatenated multi-camera sequence.

    No lidar tokenizer is needed separately: ModalityEncoder's "grid" kind
    already does project + position-embed + flatten for a (B, C, H, W) input,
    so PointPillarBEV's raw BEV grid can be passed here directly.

    LeJEPA-style (Balestriero & LeCun, 2025): NO momentum/EMA teacher copy of
    this module, NO stop-gradient on any branch. The same instance is meant
    to be called on both the context (masked) view and the target (full)
    view. Collapse is prevented by a SIGReg regularization term applied to
    this module's *output* embeddings in the training loss, not by anything
    architectural here -- implement SIGReg by consulting the official repo
    (rbalestr-lab/lejepa) rather than guessing the exact statistic; it is
    not reproduced in this module.

    Open question, not resolved here: MultiCameraEncoder already adds a
    per-camera cam_id_embed before fusion, and this module's ModalityEncoder
    adds its own per-camera modality_embed on top. That's two learned
    camera-identity signals at two stages -- possibly fine (harmless
    redundancy, or usefully layered), possibly worth dropping one. Flagging
    rather than deciding silently.
    """

    def __init__(
        self,
        dim: int,
        camera_names: list[str],
        camera_channels: int,
        lidar_channels: int,
        can_channels: int | None = None,
        num_latents: int = 32,
        num_heads: int = 8,
        depth: int = 2,
        share_weights: bool = False,
        dropout: float = 0.1,
        num_self_attends_per_block: int = 1,
        lidar_kind: str = "grid",
        lidar_kwargs: dict | None = None,
        camera_num_prefix_tokens: int = 0,
        camera_spec_kwargs: dict | None = None,
    ):
        """
        lidar_kind="grid"   : lidar_bev is a (B, C, H, W) BEV grid.
        lidar_kind="points" : lidar_bev is a TokenSet (e.g. from pad_point_batch on PTv3 output); lidar_kwargs are
                              extra ModalitySpec fields such as coord_dim / coord_range / max_freq.
        camera_num_prefix_tokens: CLS / register tokens at the start of every camera's ViT token sequence.
        camera_spec_kwargs: extra ModalitySpec fields for every camera, e.g. dict(geo_dim=7) for calibrated cameras
                            (TokenSet with ray features, see camera_geometry.camera_token_set).
        """
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.share_weights = share_weights
        self.camera_names = list(camera_names)

        modalities = [ModalitySpec(name="lidar", in_channels=lidar_channels, kind=lidar_kind, **(lidar_kwargs or {}))]
        modalities += [
            ModalitySpec(
                name=f"camera_{cam_id}",
                in_channels=camera_channels,
                kind="seq",
                num_prefix_tokens=camera_num_prefix_tokens,
                **(camera_spec_kwargs or {}),
            )
            for cam_id in self.camera_names
        ]
        if can_channels is not None:
            modalities.append(ModalitySpec(name="can", in_channels=can_channels, kind="seq"))

        self._registry = ModalityRegistry(modalities, dim)

        self.core = PerceiverCore(
            dim,
            num_latents=num_latents,
            num_heads=num_heads,
            depth=depth,
            num_self_attends_per_block=num_self_attends_per_block,
            share_weights=share_weights,
            dropout=dropout,
            cross_logit_scale_init=4.0,
            out_norm=True,
        )

    @property
    def latents(self) -> nn.Parameter:
        return self.core.latents

    @property
    def modality_encoders(self) -> nn.ModuleDict:
        return self._registry.modality_encoders

    def add_modality(self, spec: ModalitySpec) -> None:
        """Register an additional input modality after construction (e.g. radar)."""
        self._registry.add_modality(spec)

    def forward(
        self,
        lidar_bev: Tensor | TokenSet,
        camera_tokens: dict[str, Tensor | TokenSet],
        can_tokens: Tensor | None = None,
        cam_hw: dict[str, tuple[int, int]] | None = None,
    ) -> Tensor:
        """
        lidar_bev:     (B, C, H, W) -- raw BEV feature grid, e.g. from PointPillarBEV
        camera_tokens: {camera_id: (B, N_cam_i, C)} -- e.g. MultiCameraEncoder's
                       tokens_per_cam output. Every key must have been registered
                       via camera_names at construction (or add_modality after).
        can_tokens:    (B, 1, C) or None -- CANEncoder output; ego-state only,
                       never action-adjacent signals.
        cam_hw:        {camera_id: (H', W')} -- per-camera spatial hint, e.g. from
                       each camera's feat map shape. Optional; omit for a camera
                       to fall back to 1D positional encoding for its tokens.

        Returns:
            latents: (B, num_latents, dim)

        Call this once on a masked/context view and once on the full/target
        view (same weights, no stop-gradient) to get the pair the predictor
        and SIGReg loss operate on.
        """
        inputs: dict[str, Tensor | TokenSet] = {"lidar": lidar_bev}
        spatial_hints: dict[str, tuple[int, int]] = {}

        for cam_id, tokens in camera_tokens.items():
            name = f"camera_{cam_id}"
            if name not in self.modality_encoders:
                raise KeyError(
                    f"camera '{cam_id}' was not registered at construction "
                    f"(camera_names={self.camera_names}); add it via add_modality first."
                )
            inputs[name] = tokens
            if cam_hw is not None and cam_id in cam_hw:
                spatial_hints[name] = cam_hw[cam_id]

        if can_tokens is not None:
            if "can" not in self.modality_encoders:
                raise ValueError("CAN tokens were provided, but LatentFusion was built without a CAN modality")
            inputs["can"] = can_tokens

        tokens, key_mask = self._registry.encode_with_mask(inputs, spatial_hints)  # (B, N_total, dim)
        return self.core(tokens, key_mask)


def _smoke_test():
    B, dim = 2, 128
    camera_names = ["front_left", "front_center", "front_right"]

    fusion = LatentFusion(
        dim=dim,
        camera_names=camera_names,
        camera_channels=dim,
        lidar_channels=dim,
        can_channels=dim,
        num_latents=32,
        num_heads=8,
        depth=2,
        share_weights=True,
    )

    lidar_bev = torch.randn(B, dim, 32, 32)
    camera_tokens = {cam_id: torch.randn(B, 64, dim) for cam_id in camera_names}
    cam_hw = {cam_id: (8, 8) for cam_id in camera_names}
    can_tokens = torch.randn(B, 1, dim)

    latents = fusion(lidar_bev, camera_tokens, can_tokens, cam_hw=cam_hw)
    assert latents.shape == (B, 32, dim), latents.shape

    # can_tokens optional
    latents_no_can = fusion(lidar_bev, camera_tokens, can_tokens=None, cam_hw=cam_hw)
    assert latents_no_can.shape == (B, 32, dim)

    # Unregistered camera should raise, not silently drop.
    try:
        fusion(lidar_bev, {"unregistered_cam": torch.randn(B, 64, dim)})
        raise AssertionError("expected KeyError for unregistered camera")
    except KeyError:
        pass

    n_params = sum(p.numel() for p in fusion.parameters())
    print(f"LatentFusion smoke test passed. Params: {n_params:,}")


if __name__ == "__main__":
    _smoke_test()
