"""Set loss of Deformable DETR: Hungarian matching, sigmoid focal loss, L1 and GIoU, on every decoder layer
and, two-stage, on the encoder proposals (as class-agnostic objects). Weights as in the official code."""

import torch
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


def detr_v2_loss(output, targets):
    """Return ``(total, parts)``; parts are the detached last-layer losses, "aux" and "encoder"."""
    num_boxes = max(sum(len(t["labels"]) for t in targets), 1)
    sets = [(logits, boxes, targets) for logits, boxes in zip(output["logits"], output["boxes"])]
    two_stage = "enc_logits" in output
    if two_stage:
        binary = [{"labels": torch.zeros_like(t["labels"]), "boxes": t["boxes"]} for t in targets]
        sets.append((output["enc_logits"], output["enc_boxes"], binary))
    losses = [set_loss(*one, indices, num_boxes) for one, indices in zip(sets, match_sets(sets))]

    total = sum(sum(loss.values()) for loss in losses)
    layers = losses[: len(output["logits"])]
    parts = {name: value.detach() for name, value in layers[-1].items()}
    parts["aux"] = sum(sum(loss.values()) for loss in layers[:-1]).detach() if len(layers) > 1 else total.new_zeros(())
    if two_stage:
        parts["encoder"] = sum(losses[-1].values()).detach()
    return total, parts
