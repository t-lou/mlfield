"""Set loss of Deformable DETR: Hungarian matching, sigmoid focal loss, L1 and GIoU, on every decoder layer
and, two-stage, on the encoder proposals (as class-agnostic objects). Weights as in the official code.

The optional mask and keypoint terms supervise the queries that the detection matching assigned, so the
assignment and the detection loss are the same whatever the task set is."""

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torchvision.ops import box_convert, generalized_box_iou, sigmoid_focal_loss

COST_WEIGHTS = {"class": 2.0, "bbox": 5.0, "giou": 2.0}
LOSS_WEIGHTS = {"class": 2.0, "bbox": 5.0, "giou": 2.0}
FOCAL_ALPHA, FOCAL_GAMMA = 0.25, 2.0


def _xyxy(boxes):
    return box_convert(boxes, "cxcywh", "xyxy")


@torch.no_grad()
def match_sets(sets):
    """One-to-one assignment of several prediction sets with a single device -> host copy.

    Args:
        sets: list of (logits (B, Q, C), boxes (B, Q, 4) cxcywh, targets) with targets a list of
            ``{"labels": (n,), "boxes": (n, 4)}`` per image.

    Returns:
        per set a list of (prediction_indices, target_indices) per image.
    """
    costs = []
    for logits, boxes, targets in sets:
        prob, boxes = logits.float().sigmoid(), boxes.float()
        for i, target in enumerate(targets):
            p = prob[i][:, target["labels"]]
            positive = FOCAL_ALPHA * (1 - p) ** FOCAL_GAMMA * -(p + 1e-8).log()
            negative = (1 - FOCAL_ALPHA) * p**FOCAL_GAMMA * -(1 - p + 1e-8).log()
            costs.append(
                COST_WEIGHTS["class"] * (positive - negative)
                + COST_WEIGHTS["bbox"] * torch.cdist(boxes[i], target["boxes"], p=1)
                - COST_WEIGHTS["giou"] * generalized_box_iou(_xyxy(boxes[i]), _xyxy(target["boxes"]))
            )
    flat = torch.cat([c.flatten() for c in costs]).cpu()  # the only synchronization of the loss
    solved, offset = [], 0
    for cost in costs:
        values = flat[offset : offset + cost.numel()].view(cost.shape)
        offset += cost.numel()
        rows, columns = linear_sum_assignment(values.numpy())
        solved.append((torch.from_numpy(rows), torch.from_numpy(columns)))
    device = sets[0][0].device
    solved = iter(solved)
    return [
        [tuple(index.to(device, non_blocking=True) for index in next(solved)) for _ in targets]
        for _, _, targets in sets
    ]


def match(logits, boxes, targets):
    """``match_sets`` for one prediction set."""
    return match_sets([(logits, boxes, targets)])[0]


def set_loss(logits, boxes, targets, indices, num_boxes):
    """Weighted {"class", "bbox", "giou"} losses of one prediction set for a given assignment."""
    logits, boxes = logits.float(), boxes.float()
    batch = torch.cat([torch.full_like(rows, i) for i, (rows, _) in enumerate(indices)])
    query = torch.cat([rows for rows, _ in indices])
    labels = torch.cat([t["labels"][columns] for t, (_, columns) in zip(targets, indices)])
    wanted = torch.cat([t["boxes"][columns] for t, (_, columns) in zip(targets, indices)])

    onehot = torch.zeros_like(logits)
    onehot[batch, query, labels] = 1.0
    class_loss = sigmoid_focal_loss(logits, onehot, alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA, reduction="sum")
    predicted = boxes[batch, query]
    l1 = (predicted - wanted).abs().sum()
    giou = (1 - generalized_box_iou(_xyxy(predicted), _xyxy(wanted)).diagonal()).sum()
    return {
        "class": LOSS_WEIGHTS["class"] * class_loss / num_boxes,
        "bbox": LOSS_WEIGHTS["bbox"] * l1 / num_boxes,
        "giou": LOSS_WEIGHTS["giou"] * giou / num_boxes,
    }


MASK_WEIGHTS = {"mask_bce": 5.0, "mask_dice": 5.0}
POINT_RATIO, OVERSAMPLE, IMPORTANT = 16, 3, 0.75
KEYPOINT_WEIGHTS = {"kpt_l1": 10.0, "kpt_oks": 4.0, "kpt_vis": 1.0}
# COCO OKS constants (pycocotools), one per keypoint
OKS_SIGMAS = (
    0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072,
    0.062, 0.062, 0.107, 0.107, 0.087, 0.087, 0.089, 0.089,
)  # fmt: skip


def _sample(maps, points):
    """Bilinear values of maps (n, h, w) at points (n, P, 2) given as (x, y) in [0, 1]."""
    grid = 2 * points[:, :, None] - 1
    return F.grid_sample(maps[:, None], grid, align_corners=False)[:, 0, :, 0]


@torch.no_grad()
def uncertain_points(logits, num_points):
    """Points (n, P, 2) as in PointRend / Mask2Former: most are those of 3x as many random points whose logit is
    closest to 0 (the boundary), the rest are uniform."""
    n = len(logits)
    candidates = torch.rand(n, num_points * OVERSAMPLE, 2, device=logits.device)
    uncertain = int(num_points * IMPORTANT)
    index = (-_sample(logits, candidates).abs()).topk(uncertain, dim=1).indices
    chosen = candidates.gather(1, index[..., None].expand(-1, -1, 2))
    return torch.cat((chosen, torch.rand(n, num_points - uncertain, 2, device=logits.device)), 1)


def mask_loss(mask_embed, pixel_embed, bias, targets, indices, num_boxes):
    """BCE and dice of one decoder layer on sampled points of the unpadded stride 4 map, averaged per instance.

    ``mask_embed`` (B, Q, D), ``pixel_embed`` (B, D, H, W); ``targets[i]["masks"]`` (n, h, w) covers the top
    left (h, w) of the pixel map. A point for every 16 mask pixels (at least h), as in RF-DETR, so that
    background does not outweigh small objects. Instances that vanish at stride 4 are skipped.
    """
    pixel_embed = pixel_embed.float()
    bce = dice = mask_embed.sum() * 0 + pixel_embed.sum() * 0 + bias.sum() * 0  # keeps the head in the graph
    for i, (target, (rows, columns)) in enumerate(zip(targets, indices)):
        wanted = target["masks"][columns].float()
        visible = wanted.flatten(1).any(1)
        if not visible.any():
            continue
        height, width = wanted.shape[-2:]
        logits = mask_embed[i, rows[visible]].float() @ pixel_embed[i, :, :height, :width].flatten(1)
        logits = logits.view(-1, height, width) + bias.float()
        points = uncertain_points(logits.detach(), max(height, height * width // POINT_RATIO))
        predicted, wanted = _sample(logits, points), _sample(wanted[visible], points)
        bce = bce + F.binary_cross_entropy_with_logits(predicted, wanted, reduction="none").mean(1).sum()
        probability = predicted.sigmoid()
        overlap = 2 * (probability * wanted).sum(1) + 1
        dice = dice + (1 - overlap / (probability.sum(1) + wanted.sum(1) + 1)).sum()
    return {
        "mask_bce": MASK_WEIGHTS["mask_bce"] * bce / num_boxes,
        "mask_dice": MASK_WEIGHTS["mask_dice"] * dice / num_boxes,
    }


def keypoint_loss(keypoints, targets, indices, person_class):
    """L1, OKS and visibility losses of one keypoint layer on the matched persons with annotated keypoints.

    All are means over a person's keypoints, averaged over persons. (ED-Pose and DETRPose sum the L1 over the
    keypoints; next to detection that outweighs the box losses in the shared encoder and slowed detection here.) ``targets[i]["keypoint_scale"]`` (n, 2) is sqrt(segment area) in
    units of the image width and height, which makes the OKS the one of pycocotools.
    """
    predicted, wanted, scales = [], [], []
    for i, (target, (rows, columns)) in enumerate(zip(targets, indices)):
        points = target["keypoints"][columns]
        keep = (target["labels"][columns] == person_class) & (points[..., 2] > 0).any(1)
        predicted.append(keypoints[i, rows[keep]].float())
        wanted.append(points[keep])
        scales.append(target["keypoint_scale"][columns][keep])
    predicted, wanted, scales = torch.cat(predicted), torch.cat(wanted), torch.cat(scales)
    if len(wanted) == 0:
        zero = keypoints.sum() * 0
        return {name: zero for name in KEYPOINT_WEIGHTS}
    annotated = (wanted[..., 2] > 0).float()
    difference = predicted[..., :2] - wanted[..., :2]
    l1 = (difference.abs().sum(-1) * annotated).sum(1) / annotated.sum(1)
    sigmas = predicted.new_tensor(OKS_SIGMAS)
    relative = difference / scales[:, None].clamp(min=1e-6)
    exponent = relative.pow(2).sum(-1) / (2 * (2 * sigmas) ** 2)
    oks = ((1 - torch.exp(-exponent)) * annotated).sum(1) / annotated.sum(1)
    visibility = F.binary_cross_entropy_with_logits(predicted[..., 2], annotated, reduction="none")
    values = {"kpt_l1": l1, "kpt_oks": oks, "kpt_vis": visibility.mean(1)}
    return {name: KEYPOINT_WEIGHTS[name] * value.mean() for name, value in values.items()}


def _among(indices, selected, num_queries):
    """Matched pairs re-indexed to ``selected`` (B, K) queries; pairs of other queries are dropped."""
    result = []
    for (rows, columns), chosen in zip(indices, selected):
        position = torch.full((num_queries,), -1, device=chosen.device, dtype=torch.long)
        position[chosen] = torch.arange(len(chosen), device=chosen.device)
        rows = position[rows]
        result.append((rows[rows >= 0], columns[rows >= 0]))
    return result


def detr_v2_loss(output, targets, person_class=0, mask_weight=1.0, keypoint_weight=1.0):
    """Return ``(total, parts)``; parts are the detached last-layer losses, "aux" and "encoder" and, for the
    extra tasks, their weighted terms summed over their layers."""
    num_boxes = max(sum(len(t["labels"]) for t in targets), 1)
    sets = [(logits, boxes, targets) for logits, boxes in zip(output["logits"], output["boxes"])]
    two_stage = "enc_logits" in output
    if two_stage:
        binary = [{"labels": torch.zeros_like(t["labels"]), "boxes": t["boxes"]} for t in targets]
        sets.append((output["enc_logits"], output["enc_boxes"], binary))
    assignments = match_sets(sets)
    losses = [set_loss(*one, indices, num_boxes) for one, indices in zip(sets, assignments)]

    total = sum(sum(loss.values()) for loss in losses)
    layers = losses[: len(output["logits"])]
    parts = {name: value.detach() for name, value in layers[-1].items()}
    parts["aux"] = sum(sum(loss.values()) for loss in layers[:-1]).detach() if len(layers) > 1 else total.new_zeros(())
    if two_stage:
        parts["encoder"] = sum(losses[-1].values()).detach()

    extra = []  # (weight, terms) per layer and task
    decoder_assignments = assignments[: len(output["logits"])]
    if "mask_embed" in output:
        for embed, indices in zip(output["mask_embed"], decoder_assignments):
            terms = mask_loss(embed, output["pixel_embed"], output["mask_bias"], targets, indices, num_boxes)
            extra.append((mask_weight, terms))
    if "keypoints" in output:
        layers_of_pose = len(output["keypoints"])
        # the keypoint decoder's layers all belong to the queries of the final detection
        per_layer = output.get("keypoints_per_decoder_layer", False)
        last = decoder_assignments[-1]
        if "keypoint_queries" in output:
            last = _among(last, output["keypoint_queries"], output["logits"].shape[2])
        assigned = decoder_assignments if per_layer else [last] * layers_of_pose
        for keypoints, indices in zip(output["keypoints"], assigned):
            terms = keypoint_loss(keypoints, targets, indices, person_class)
            extra.append((keypoint_weight, terms))
    for weight, terms in extra:
        for name, value in terms.items():
            total = total + weight * value
            parts[name] = parts.get(name, 0) + (weight * value).detach()
    return total, parts
