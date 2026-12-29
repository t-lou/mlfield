"""DETR V2: Deformable DETR (Zhu et al., ICLR 2021, arXiv:2010.04159), written from the paper and its
official code (github.com/fundamentalvision/Deformable-DETR). ``components.detection.detr`` (V1) is unchanged.

* ResNet backbone, C3 / C4 / C5 (strides 8 / 16 / 32) plus C6 (3x3 stride 2 convolution on C5), 256 channels.
* 6 encoder layers of multi-scale deformable self-attention, 6 decoder layers of query self-attention and
  multi-scale deformable cross-attention; 300 queries.
* ``box_refine``: every decoder layer refines the box of the previous one (the paper's "+ iterative box refinement").
* ``two_stage``: the encoder output proposes the queries (the paper's "++ two-stage"; needs ``box_refine`` here).
* Independent sigmoid class scores (focal loss, no "no object" class).

``tasks`` adds optional heads on the decoder queries: "seg" (instance masks: a query embedding times a
stride 4 pixel map built from C2 and the encoder's stride 8 output, as in Mask DINO) and "pose" (a keypoint
decoder with one query per joint and instance, in the manner of ED-Pose / GroupPose / DETRPose: attention
within a person and across persons, deformable cross-attention at the joint's current position, and layer by
layer refinement). ``pose_head="query"`` is the cheaper alternative, one MLP per decoder layer that reads all
17 keypoints from the detection query. "det" alone builds exactly the plain detector.

Images of different sizes are padded; ``padding_mask`` is True on padding. Boxes are (cx, cy, w, h) normalized
to the unpadded image. ``backbone_weights="imagenet"`` follows the paper (frozen BatchNorm, stem and layer1
frozen); ``"none"`` trains every backbone layer from random weights with GroupNorm instead, because a frozen
BatchNorm without pretrained statistics does not normalize anything.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.checkpoint import checkpoint
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.ops import FrozenBatchNorm2d

from components.vit.deformable_attention import MSDeformAttn, inverse_sigmoid

_PRIOR_BIAS = -math.log((1 - 0.01) / 0.01)  # initial foreground probability 0.01
TASKS = ("det", "seg", "pose")
NUM_KEYPOINTS = 17
_BACKBONE_CHANNELS = {
    "resnet18": (128, 256, 512),
    "resnet34": (128, 256, 512),
    "resnet50": (512, 1024, 2048),
    "resnet101": (512, 1024, 2048),
}


@dataclass(frozen=True)
class DetrV2Config:
    num_classes: int = 80
    backbone: str = "resnet50"
    backbone_weights: str = "imagenet"  # "imagenet" or "none"
    hidden_dim: int = 256
    num_heads: int = 8
    ffn_dim: int = 1024
    encoder_layers: int = 6
    decoder_layers: int = 6
    num_queries: int = 300
    num_levels: int = 4
    num_points: int = 4
    dropout: float = 0.1
    box_refine: bool = True
    two_stage: bool = True
    deformable_impl: str = "kernels"  # "kernels" (hub CUDA kernel) or "torch", see deformable_attention
    tasks: tuple[str, ...] = ("det",)  # "det" is required, "seg" and "pose" are optional
    pose_head: str = "decoder"  # "decoder" (one query per joint) or "query" (MLP on the detection query)
    keypoint_layers: int = 4  # layers of the pose decoder
    keypoint_queries: int = 100  # detection queries the pose decoder runs on (best person scores)

    def __post_init__(self):
        if self.pose_head not in ("decoder", "query"):
            raise ValueError(f"pose_head must be 'decoder' or 'query', got {self.pose_head!r}")
        unknown = sorted(set(self.tasks) - set(TASKS))
        if unknown or "det" not in self.tasks:
            raise ValueError(f'tasks must contain "det" and only {TASKS}, got {tuple(self.tasks)}')
        object.__setattr__(self, "tasks", tuple(task for task in TASKS if task in self.tasks))


class Backbone(nn.Module):
    """ResNet returning the C3, C4 and C5 feature maps, preceded by C2 if ``return_c2``."""

    def __init__(self, name: str, weights: str, load_pretrained: bool = True, return_c2: bool = False):
        super().__init__()
        if name not in _BACKBONE_CHANNELS:
            raise ValueError(f"backbone must be one of {tuple(_BACKBONE_CHANNELS)}, got {name!r}")
        if weights not in ("imagenet", "none"):
            raise ValueError(f"backbone_weights must be 'imagenet' or 'none', got {weights!r}")
        pretrained = weights == "imagenet"
        resnet = getattr(torchvision.models, name)(
            weights="IMAGENET1K_V1" if pretrained and load_pretrained else None,
            norm_layer=FrozenBatchNorm2d if pretrained else lambda channels: nn.GroupNorm(32, channels),
        )
        if pretrained:  # as in the paper: only layer2..4 are trained
            for parameter_name, parameter in resnet.named_parameters():
                if not parameter_name.startswith(("layer2", "layer3", "layer4")):
                    parameter.requires_grad_(False)
        layers = {"layer2": "c3", "layer3": "c4", "layer4": "c5"}
        if return_c2:
            layers = {"layer1": "c2", **layers}
        self.body = IntermediateLayerGetter(resnet, layers)
        self.num_channels = _BACKBONE_CHANNELS[name]

    def forward(self, images):
        return list(self.body(images).values())


class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        self.layers = nn.ModuleList(nn.Linear(dims[i], dims[i + 1]) for i in range(num_layers))

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        return self.layers[-1](x)


def position_embedding(mask, num_feats=128, temperature=10000.0):
    """Normalized 2D sine embedding (B, H*W, 2*num_feats) of the valid (unpadded) positions; mask (B, H, W)."""
    valid = ~mask
    y = valid.cumsum(1, dtype=torch.float32)
    x = valid.cumsum(2, dtype=torch.float32)
    y = (y - 0.5) / (y[:, -1:, :] + 1e-6) * 2 * math.pi
    x = (x - 0.5) / (x[:, :, -1:] + 1e-6) * 2 * math.pi
    dim_t = torch.arange(num_feats, dtype=torch.float32, device=mask.device)
    dim_t = temperature ** (2 * (dim_t // 2) / num_feats)
    x, y = x[..., None] / dim_t, y[..., None] / dim_t
    x = torch.stack((x[..., 0::2].sin(), x[..., 1::2].cos()), -1).flatten(-2)
    y = torch.stack((y[..., 0::2].sin(), y[..., 1::2].cos()), -1).flatten(-2)
    return torch.cat((y, x), -1).flatten(1, 2)


def box_position_embedding(boxes, num_feats=128, temperature=10000.0):
    """Sine embedding (..., 4*num_feats) of normalized boxes (two-stage query positions)."""
    dim_t = torch.arange(num_feats, dtype=torch.float32, device=boxes.device)
    dim_t = temperature ** (2 * (dim_t // 2) / num_feats)
    pos = boxes[..., None] * (2 * math.pi) / dim_t
    return torch.stack((pos[..., 0::2].sin(), pos[..., 1::2].cos()), -1).flatten(-3)


def encoder_reference_points(shapes, valid_ratios):
    """Centre of every token in padded-image coordinates of every level: (B, sum HW, levels, 2)."""
    points = []
    for level, (height, width) in enumerate(shapes):
        y = torch.arange(height, device=valid_ratios.device, dtype=torch.float32) + 0.5
        x = torch.arange(width, device=valid_ratios.device, dtype=torch.float32) + 0.5
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        x_norm = grid_x.reshape(1, -1) / (valid_ratios[:, level, 0:1] * width)
        y_norm = grid_y.reshape(1, -1) / (valid_ratios[:, level, 1:2] * height)
        points.append(torch.stack((x_norm, y_norm), -1))
    return torch.cat(points, 1)[:, :, None] * valid_ratios[:, None]


class EncoderLayer(nn.Module):
    def __init__(self, config: DetrV2Config):
        super().__init__()
        dim = config.hidden_dim
        self.self_attn = MSDeformAttn(
            dim, config.num_heads, config.num_levels, config.num_points, config.deformable_impl
        )
        self.linear1, self.linear2 = nn.Linear(dim, config.ffn_dim), nn.Linear(config.ffn_dim, dim)
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, src, pos, reference_points, shapes, padding_mask):
        attended = self.self_attn(src + pos, reference_points, src, shapes, padding_mask)
        src = self.norm1(src + self.dropout(attended))
        ffn = self.linear2(self.dropout(F.relu(self.linear1(src))))
        return self.norm2(src + self.dropout(ffn))


class DecoderLayer(nn.Module):
    def __init__(self, config: DetrV2Config):
        super().__init__()
        dim = config.hidden_dim
        self.self_attn = nn.MultiheadAttention(dim, config.num_heads, dropout=config.dropout, batch_first=True)
        self.cross_attn = MSDeformAttn(
            dim, config.num_heads, config.num_levels, config.num_points, config.deformable_impl
        )
        self.linear1, self.linear2 = nn.Linear(dim, config.ffn_dim), nn.Linear(config.ffn_dim, dim)
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, tgt, query_pos, reference_points, memory, shapes, padding_mask):
        q = tgt + query_pos
        attended = self.self_attn(q, q, tgt, need_weights=False)[0]
        tgt = self.norm2(tgt + self.dropout(attended))
        attended = self.cross_attn(tgt + query_pos, reference_points, memory, shapes, padding_mask)
        tgt = self.norm1(tgt + self.dropout(attended))
        ffn = self.linear2(self.dropout(F.relu(self.linear1(tgt))))
        return self.norm3(tgt + self.dropout(ffn))


class MaskHead(nn.Module):
    """Stride 4 pixel embeddings and per-query mask embeddings; a mask is their dot product."""

    def __init__(self, c2_channels: int, dim: int):
        super().__init__()
        self.lateral = nn.Sequential(nn.Conv2d(c2_channels, dim, 1, bias=False), nn.GroupNorm(32, dim))
        self.fuse = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.GroupNorm(32, dim),
            nn.ReLU(),
            nn.Conv2d(dim, dim, 1),
        )
        self.query_embed = MLP(dim, dim, dim, 3)
        self.bias = nn.Parameter(torch.zeros(1))

    def pixels(self, c2, encoder_map):
        lateral = self.lateral(c2)
        upsampled = F.interpolate(encoder_map, size=lateral.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(lateral + upsampled)


class KeypointLayer(nn.Module):
    """x (B, Q, K, D): joints of a person attend to each other, then to the same joint of other persons, then
    sample the image around their current position."""

    def __init__(self, config: DetrV2Config):
        super().__init__()
        dim = config.hidden_dim
        self.within_attn = nn.MultiheadAttention(dim, config.num_heads, dropout=config.dropout, batch_first=True)
        self.across_attn = nn.MultiheadAttention(dim, config.num_heads, dropout=config.dropout, batch_first=True)
        self.cross_attn = MSDeformAttn(
            dim, config.num_heads, config.num_levels, config.num_points, config.deformable_impl
        )
        self.linear1, self.linear2 = nn.Linear(dim, config.ffn_dim), nn.Linear(config.ffn_dim, dim)
        self.norm1, self.norm2, self.norm3, self.norm4 = (nn.LayerNorm(dim) for _ in range(4))
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, pos, points, memory, shapes, padding_mask):
        batch, queries, joints, dim = x.shape
        flat = x.flatten(0, 1)
        q = flat + pos.flatten(0, 1)
        x = self.norm1(flat + self.dropout(self.within_attn(q, q, flat, need_weights=False)[0]))
        x = x.view(batch, queries, joints, dim)
        flat = x.transpose(1, 2).flatten(0, 1)  # (B * K, Q, D)
        q = flat + pos.transpose(1, 2).flatten(0, 1)
        flat = self.norm2(flat + self.dropout(self.across_attn(q, q, flat, need_weights=False)[0]))
        x = flat.view(batch, joints, queries, dim).transpose(1, 2).flatten(1, 2)  # (B, Q * K, D)
        attended = self.cross_attn(x + pos.flatten(1, 2), points, memory, shapes, padding_mask)
        x = self.norm3(x + self.dropout(attended))
        ffn = self.linear2(self.dropout(F.relu(self.linear1(x))))
        return self.norm4(x + self.dropout(ffn)).view(batch, queries, joints, dim)


def _run_layer(layer: nn.Module, args: tuple, use_checkpoint: bool):
    return checkpoint(layer, *args, use_reentrant=False) if use_checkpoint else layer(*args)


class KeypointDecoder(nn.Module):
    """Keypoints of every detection query, refined from the query's box. Boxes are only read (detached), so the
    pose loss does not move them; the detection path is untouched."""

    def __init__(self, config: DetrV2Config):
        super().__init__()
        dim = config.hidden_dim
        self.joint_embed = nn.Embedding(NUM_KEYPOINTS, dim)
        self.initial_offsets = MLP(dim, dim, NUM_KEYPOINTS * 2, 3)
        self.point_pos = MLP(dim, dim, dim, 2)
        self.layers = nn.ModuleList(KeypointLayer(config) for _ in range(config.keypoint_layers))
        self.deltas = nn.ModuleList(MLP(dim, dim, 2, 3) for _ in range(config.keypoint_layers))
        self.visibility = nn.Linear(dim, 1)
        for module in self.layers.modules():
            if isinstance(module, MSDeformAttn):
                module._reset_parameters()
        for head in (self.initial_offsets, *self.deltas):  # start at the box centre, without a correction
            nn.init.zeros_(head.layers[-1].weight)
            nn.init.zeros_(head.layers[-1].bias)

    def forward(self, queries, boxes, memory, shapes, padding_mask, valid_ratios, use_checkpoint):
        """``queries`` (B, Q, D) and ``boxes`` (B, Q, 4) of the candidates; return (layers + 1, B, Q, K, 3): x, y normalized to the unpadded image and a visibility logit."""
        boxes = boxes.detach()[:, :, None]
        offsets = self.initial_offsets(queries).float().unflatten(-1, (NUM_KEYPOINTS, 2))
        x = queries[:, :, None] + self.joint_embed.weight
        points = boxes[..., :2] + offsets * boxes[..., 2:]
        outputs = [torch.cat((points, self.visibility(x).float()), -1)]
        points = points.detach().clamp(1e-4, 1 - 1e-4)
        for layer, delta in zip(self.layers, self.deltas):
            pos = self.point_pos(box_position_embedding(points, queries.shape[-1] // 2).to(queries.dtype))
            reference = points.flatten(1, 2)[:, :, None] * valid_ratios[:, None]
            args = (x, pos, reference, memory, shapes, padding_mask)
            x = _run_layer(layer, args, use_checkpoint)
            refined = (delta(x).float() + inverse_sigmoid(points)).sigmoid()
            outputs.append(torch.cat((refined, self.visibility(x).float()), -1))
            points = refined.detach()
        return torch.stack(outputs)


def _input_projections(channels, num_levels: int, dim: int) -> nn.ModuleList:
    """1x1 projections of the backbone levels, followed by strided 3x3 convolutions for the extra levels."""
    if num_levels < len(channels):
        raise ValueError(f"num_levels must be at least {len(channels)}")
    projections = [nn.Sequential(nn.Conv2d(c, dim, 1), nn.GroupNorm(32, dim)) for c in channels]
    in_channels = channels[-1]
    for _ in range(num_levels - len(channels)):
        projections.append(nn.Sequential(nn.Conv2d(in_channels, dim, 3, 2, 1), nn.GroupNorm(32, dim)))
        in_channels = dim
    return nn.ModuleList(projections)


class DetrV2(nn.Module):
    def __init__(self, config: DetrV2Config | None = None, load_pretrained: bool = True):
        """``load_pretrained=False``: build without downloading ImageNet weights (a checkpoint follows)."""
        super().__init__()
        config = config or DetrV2Config()
        if config.two_stage and not config.box_refine:
            raise ValueError("two_stage needs box_refine")
        if config.hidden_dim % 32:
            raise ValueError("hidden_dim must be a multiple of 32 (GroupNorm and sine embeddings)")
        self.config = config
        self.num_classes = config.num_classes
        dim = config.hidden_dim

        self.backbone = Backbone(config.backbone, config.backbone_weights, load_pretrained, "seg" in config.tasks)
        channels = self.backbone.num_channels
        self.input_proj = _input_projections(channels, config.num_levels, dim)

        self.level_embed = nn.Parameter(torch.empty(config.num_levels, dim))
        self.encoder = nn.ModuleList(EncoderLayer(config) for _ in range(config.encoder_layers))
        self.decoder = nn.ModuleList(DecoderLayer(config) for _ in range(config.decoder_layers))
        if config.two_stage:
            self.enc_output = nn.Linear(dim, dim)
            self.enc_output_norm = nn.LayerNorm(dim)
            self.pos_trans = nn.Linear(2 * dim, 2 * dim)
            self.pos_trans_norm = nn.LayerNorm(2 * dim)
        else:
            self.query_embed = nn.Embedding(config.num_queries, 2 * dim)
            self.reference_points = nn.Linear(dim, 2)

        # one head per decoder layer (+ one for the proposals); shared weights without box refinement
        num_heads = config.decoder_layers + int(config.two_stage)
        if config.box_refine:
            self.class_embed = nn.ModuleList(nn.Linear(dim, config.num_classes) for _ in range(num_heads))
            self.bbox_embed = nn.ModuleList(MLP(dim, dim, 4, 3) for _ in range(num_heads))
        else:
            class_head, box_head = nn.Linear(dim, config.num_classes), MLP(dim, dim, 4, 3)
            self.class_embed = nn.ModuleList([class_head] * num_heads)
            self.bbox_embed = nn.ModuleList([box_head] * num_heads)
        self.grad_checkpoint = False
        self._reset_parameters()
        # built last: for one seed the detector starts from the same weights whatever the task set is
        self._build_task_heads(channels, dim)

    def _build_task_heads(self, channels, dim: int) -> None:
        config = self.config
        if "seg" in config.tasks:
            self.mask_head = MaskHead(channels[0] // 2, dim)
        if "pose" in config.tasks and config.pose_head == "decoder":
            self.keypoint_decoder = KeypointDecoder(config)
        elif "pose" in config.tasks:
            self.keypoint_head = nn.ModuleList(
                MLP(dim, dim, NUM_KEYPOINTS * 3, 3) for _ in range(config.decoder_layers)
            )
            for head in self.keypoint_head:  # start with every keypoint at the box centre
                nn.init.zeros_(head.layers[-1].weight)
                nn.init.zeros_(head.layers[-1].bias)

    def task_parameters(self) -> list[list[nn.Parameter]]:
        """[detector], then one list per extra head (for separate gradient clipping)."""
        names = ("mask_head", "keypoint_decoder", "keypoint_head")
        heads = [getattr(self, name) for name in names if hasattr(self, name)]
        extra = {id(p) for head in heads for p in head.parameters()}
        detector = [p for p in self.parameters() if id(p) not in extra]
        return [detector, *(list(head.parameters()) for head in heads)]

    def _reset_parameters(self):
        transformer = [self.encoder, self.decoder]
        if self.config.two_stage:
            transformer += [self.enc_output, self.pos_trans]
        for module in transformer:
            for parameter in module.parameters():
                if parameter.dim() > 1:
                    nn.init.xavier_uniform_(parameter)
        for module in self.modules():
            if isinstance(module, MSDeformAttn):
                module._reset_parameters()
        nn.init.normal_(self.level_embed)
        if not self.config.two_stage:
            nn.init.xavier_uniform_(self.reference_points.weight)
            nn.init.zeros_(self.reference_points.bias)
        for projection in self.input_proj:
            nn.init.xavier_uniform_(projection[0].weight)
            nn.init.zeros_(projection[0].bias)
        self._reset_prediction_heads()

    def _reset_prediction_heads(self):
        for head in self.class_embed:
            nn.init.constant_(head.bias, _PRIOR_BIAS)
        for i, head in enumerate(self.bbox_embed):
            nn.init.zeros_(head.layers[-1].weight)
            nn.init.zeros_(head.layers[-1].bias)
            # small initial boxes: in the first layer only, and not with two-stage (the proposals have a size)
            if i == 0 and not self.config.two_stage:
                nn.init.constant_(head.layers[-1].bias.data[2:], -2.0)

    def _features(self, images, padding_mask):
        """Projected feature maps of all levels and their padding masks."""
        backbone_features = self.backbone(images)
        c2 = backbone_features.pop(0) if "seg" in self.config.tasks else None
        features = [proj(f) for proj, f in zip(self.input_proj, backbone_features)]
        previous = backbone_features[-1]
        for projection in self.input_proj[len(backbone_features) :]:
            previous = projection(previous)
            features.append(previous)
        masks = [F.interpolate(padding_mask[None].float(), size=f.shape[-2:])[0].bool() for f in features]
        return features, masks, c2

    def _proposals(self, memory, masks, shapes):
        """Two-stage: one box proposal per encoder token (inverse sigmoid; inf where the token is unusable)."""
        proposals = []
        for level, ((height, width), mask) in enumerate(zip(shapes, masks)):
            valid_height = (~mask[:, :, 0]).sum(1)
            valid_width = (~mask[:, 0, :]).sum(1)
            y = torch.arange(height, device=memory.device, dtype=torch.float32)
            x = torch.arange(width, device=memory.device, dtype=torch.float32)
            grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
            grid = torch.stack((grid_x, grid_y), -1)
            scale = torch.stack((valid_width, valid_height), -1)[:, None, None]
            centre = (grid[None] + 0.5) / scale
            size = torch.full_like(centre, 0.05 * 2.0**level)
            proposals.append(torch.cat((centre, size), -1).flatten(1, 2))
        proposals = torch.cat(proposals, 1)
        padding = torch.cat([m.flatten(1) for m in masks], 1)
        usable = ((proposals > 0.01) & (proposals < 0.99)).all(-1) & ~padding
        unact = torch.log(proposals / (1 - proposals)).masked_fill(~usable[..., None], float("inf"))
        output = self.enc_output_norm(self.enc_output(memory.masked_fill(~usable[..., None], 0.0)))
        return output, unact

    def _checkpointing(self) -> bool:
        return self.grad_checkpoint and self.training

    def _encode(self, src, pos, shapes, valid_ratios, flat_mask):
        encoder_points = encoder_reference_points(shapes, valid_ratios)
        memory = src
        for layer in self.encoder:
            memory = _run_layer(layer, (memory, pos, encoder_points, shapes, flat_mask), self._checkpointing())
        return memory

    def _two_stage_queries(self, memory, masks, shapes, dtype):
        """Queries from the best encoder proposals: (encoder outputs, query_pos, tgt, reference boxes)."""
        proposal_features, proposal_unact = self._proposals(memory, masks, shapes)
        enc_logits = self.class_embed[-1](proposal_features)
        enc_unact = self.bbox_embed[-1](proposal_features).float() + proposal_unact
        proposals = {"enc_logits": enc_logits, "enc_boxes": enc_unact.sigmoid()}
        if enc_logits.shape[1] < self.config.num_queries:
            raise ValueError("The image is too small for this number of queries")
        # as in the official code, the first class logit ranks the proposals: they are supervised as
        # class-agnostic objects (every target has class 0)
        top = enc_logits[..., 0].topk(self.config.num_queries, dim=1).indices
        reference = enc_unact.gather(1, top[..., None].expand(-1, -1, 4)).detach().sigmoid()
        embedding = box_position_embedding(reference, self.config.hidden_dim // 2).to(dtype)
        query_pos, tgt = self.pos_trans_norm(self.pos_trans(embedding)).chunk(2, -1)
        return proposals, query_pos, tgt, reference

    def _learned_queries(self, batch: int):
        query_pos, tgt = self.query_embed.weight.chunk(2, -1)
        query_pos, tgt = query_pos.expand(batch, -1, -1), tgt.expand(batch, -1, -1)
        return query_pos, tgt, self.reference_points(query_pos).float().sigmoid()

    def _decode(self, tgt, query_pos, reference, memory, shapes, flat_mask, valid_ratios, query_pose: bool):
        """Run the decoder layers with iterative box refinement.

        Returns the last queries and the per-layer lists (logits, boxes, keypoints, mask embeddings)."""
        all_logits, all_boxes, all_keypoints, all_mask_embed = [], [], [], []
        for i, layer in enumerate(self.decoder):
            if reference.shape[-1] == 4:
                points = reference[:, :, None] * torch.cat((valid_ratios, valid_ratios), -1)[:, None]
            else:
                points = reference[:, :, None] * valid_ratios[:, None]
            args = (tgt, query_pos, points, memory, shapes, flat_mask)
            tgt = _run_layer(layer, args, self._checkpointing())
            boxes = self._predict_boxes(i, tgt, reference)
            all_logits.append(self.class_embed[i](tgt))
            all_boxes.append(boxes)
            if query_pose:
                all_keypoints.append(self._query_keypoints(i, tgt, boxes))
            if "seg" in self.config.tasks:
                all_mask_embed.append(self.mask_head.query_embed(tgt))
            if self.config.box_refine:
                reference = boxes.detach()
        return tgt, (all_logits, all_boxes, all_keypoints, all_mask_embed)

    def _predict_boxes(self, i: int, tgt, reference):
        delta = self.bbox_embed[i](tgt).float()
        if reference.shape[-1] == 4:
            delta = delta + inverse_sigmoid(reference)
        else:
            delta = torch.cat((delta[..., :2] + inverse_sigmoid(reference), delta[..., 2:]), -1)
        return delta.sigmoid()

    def _query_keypoints(self, i: int, tgt, boxes):
        raw = self.keypoint_head[i](tgt).float().unflatten(-1, (NUM_KEYPOINTS, 3))
        box = boxes.detach()[:, :, None]  # keypoint losses do not move the box
        return torch.cat((box[..., :2] + raw[..., :2] * box[..., 2:], raw[..., 2:]), -1)

    def _decode_keypoints(self, tgt, logits, boxes, memory, shapes, flat_mask, valid_ratios) -> dict:
        # the best persons (class 0, the first COCO category), best first; all 300 x 17 keypoint queries
        # would take several times the memory
        count = min(self.config.keypoint_queries, tgt.shape[1])
        best = logits[..., 0].topk(count, dim=1).indices
        keypoints = self.keypoint_decoder(
            tgt.gather(1, best[..., None].expand(-1, -1, tgt.shape[-1])),
            boxes.gather(1, best[..., None].expand(-1, -1, 4)),
            memory,
            shapes,
            flat_mask,
            valid_ratios,
            self._checkpointing(),
        )
        return {"keypoint_queries": best, "keypoints": keypoints}

    def forward(self, images, padding_mask=None):
        """Return ``logits`` (L, B, Q, C) and ``boxes`` (L, B, Q, 4) of all decoder layers (the last one is the
        prediction) and, two-stage, ``enc_logits`` / ``enc_boxes`` of all encoder proposals.

        "pose" adds ``keypoint_queries`` (B, K), the queries the pose decoder ran on, and ``keypoints``
        (1 + keypoint_layers, B, K, 17, 3): x, y normalized like the boxes and a
        visibility logit, the last one is the prediction (``pose_head="query"``: (L, B, Q, 17, 3), one per
        decoder layer).
        "seg" adds ``pixel_embed`` (B, D, ceil(H/4), ceil(W/4)), ``mask_embed`` (L, B, Q, D) and ``mask_bias``;
        masks are only assembled for the queries that need one (``einsum("qd,dhw->qhw") + mask_bias``)."""
        if padding_mask is None:
            padding_mask = images.new_zeros((images.shape[0], *images.shape[-2:]), dtype=torch.bool)
        features, masks, c2 = self._features(images, padding_mask)
        shapes = [tuple(f.shape[-2:]) for f in features]
        src = torch.cat([f.flatten(2).transpose(1, 2) for f in features], 1)
        flat_mask = torch.cat([m.flatten(1) for m in masks], 1)
        pos = torch.cat(
            [position_embedding(m, self.config.hidden_dim // 2) + self.level_embed[i] for i, m in enumerate(masks)], 1
        ).to(src.dtype)
        valid_ratios = torch.stack(
            [torch.stack(((~m[:, 0, :]).float().mean(1), (~m[:, :, 0]).float().mean(1)), -1) for m in masks],
            1,
        )  # (B, levels, 2) as (width, height)

        memory = self._encode(src, pos, shapes, valid_ratios, flat_mask)

        output = {}
        if self.config.two_stage:
            proposals, query_pos, tgt, reference = self._two_stage_queries(memory, masks, shapes, src.dtype)
            output.update(proposals)
        else:
            query_pos, tgt, reference = self._learned_queries(images.shape[0])

        query_pose = "pose" in self.config.tasks and self.config.pose_head == "query"
        tgt, decoded = self._decode(tgt, query_pos, reference, memory, shapes, flat_mask, valid_ratios, query_pose)
        all_logits, all_boxes, all_keypoints, all_mask_embed = decoded
        output.update(logits=torch.stack(all_logits), boxes=torch.stack(all_boxes))
        if query_pose:
            output.update(keypoints=torch.stack(all_keypoints), keypoints_per_decoder_layer=True)
        elif "pose" in self.config.tasks:
            output.update(
                self._decode_keypoints(tgt, all_logits[-1], all_boxes[-1], memory, shapes, flat_mask, valid_ratios)
            )
        if all_mask_embed:
            height, width = shapes[0]
            encoder_map = memory[:, : height * width].transpose(1, 2).unflatten(-1, (height, width))
            output["pixel_embed"] = self.mask_head.pixels(c2, encoder_map)
            output["mask_embed"] = torch.stack(all_mask_embed)
            output["mask_bias"] = self.mask_head.bias
        return output


@torch.no_grad()
def decode_detr_v2(output, max_det=100, return_queries=False):
    """Per image ``(boxes xyxy normalized to the unpadded image, scores, labels)`` on the CPU; no NMS.
    ``return_queries`` appends the query index of every detection (to pick its mask and keypoints)."""
    logits, boxes = output["logits"][-1].float(), output["boxes"][-1].float()
    batch, _, num_classes = logits.shape
    scores, index = logits.sigmoid().flatten(1).topk(min(max_det, logits[0].numel()), dim=1)
    labels = index % num_classes
    queries = index // num_classes
    boxes = boxes.gather(1, queries[..., None].expand(-1, -1, 4))
    boxes = torch.cat((boxes[..., :2] - boxes[..., 2:] / 2, boxes[..., :2] + boxes[..., 2:] / 2), -1).clamp(0, 1)
    boxes, scores, labels = boxes.cpu(), scores.cpu(), labels.cpu()
    columns = (boxes, scores, labels, queries.cpu()) if return_queries else (boxes, scores, labels)
    return [tuple(column[i] for column in columns) for i in range(batch)]
