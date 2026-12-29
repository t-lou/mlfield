"""Turns a body plan (lengths and directions, no coordinates) into the skeleton that ``build_figure`` draws.

A small model cannot place joints in space reliably: it forgets joints, or the height does not add up. Here it only
states a main chain from the base upwards or rearwards and what grows out of it; every position is computed, so the
parts are always connected.
"""

import numpy as np
from experiments.scene_generation import schemas as S

# (side, front, up) of one step in each direction; "side" is mirrored for the other copy of a pair
_DIRECTIONS = {
    "up": (0, 0, 1), "down": (0, 0, -1), "forward": (0, 1, 0), "back": (0, -1, 0), "out": (1, 0, 0),
    "up_forward": (0, 1, 1), "up_back": (0, -1, 1), "down_forward": (0, 1, -1), "down_back": (0, -1, -1),
    "up_out": (1, 0, 1), "down_out": (0.35, 0, -1),
}  # fmt: skip


def _step(segment: S.Segment, sign: float = 1.0, turn: float = 0.0) -> np.ndarray:
    side, front, up = _DIRECTIONS[segment.direction]
    step = np.array([side * sign, front, up], float)
    c, s = np.cos(turn), np.sin(turn)
    step[:2] = c * step[0] - s * step[1], s * step[0] + c * step[1]
    return step / np.linalg.norm(step) * segment.length


class _Skeleton:
    """Collects the joints, limbs and blobs of the figure that is being built."""

    def __init__(self):
        self.joints: list[S.Joint] = []
        self.limbs: list[S.Limb] = []
        self.blobs: list[S.Blob] = []

    def joint(self, point) -> str:
        side, front, up = (float(np.clip(v, -20, 20)) for v in point)
        self.joints.append(S.Joint.model_construct(name=f"j{len(self.joints)}", side=side, front=front, up=up))
        return self.joints[-1].name

    def limb(self, start: str, end: str, start_radius: float, end_radius: float, material: str) -> None:
        self.limbs.append(
            S.Limb.model_construct(
                start=start,
                end=end,
                start_radius=start_radius,
                end_radius=end_radius,
                material=material,
                mirror=False,
            )  # fmt: skip
        )

    def chain(self, start, segments, sign=1.0, turn=0.0) -> list[tuple[np.ndarray, float]]:
        """(point, radius) along the new chain of limbs."""
        points = [(np.asarray(start, float), segments[0].radius)]
        previous = self.joint(start)
        for i, segment in enumerate(segments):
            end = points[-1][0] + _step(segment, sign, turn)
            following = segments[i + 1].radius if i + 1 < len(segments) else segment.end_radius
            name = self.joint(end)
            self.limb(previous, name, segment.radius, following, segment.material)
            points.append((end, following))
            previous = name
        return points

    def add_blob(self, blob, centre) -> None:
        self.blobs.append(
            S.Blob.model_construct(
                at=self.joint(centre),
                shape=blob.shape,
                width=blob.width,
                depth=blob.depth,
                height=blob.height,
                material=blob.material,
                mirror=False,
            )  # fmt: skip
        )

    def drop_to_ground(self) -> None:
        lowest = min(
            [
                j.up - max([limb.start_radius for limb in self.limbs if limb.start == j.name], default=0)
                for j in self.joints
            ]
        )
        for j in self.joints:
            j.up -= lowest


def _along(points, at: float) -> tuple[np.ndarray, float]:
    """Point and radius at the fraction ``at`` of a chain."""
    lengths = [np.linalg.norm(b[0] - a[0]) for a, b in zip(points, points[1:])]
    remaining = at * sum(lengths)
    for (a, ra), (b, rb), length in zip(points, points[1:], lengths):
        if remaining <= length + 1e-9:
            t = remaining / max(length, 1e-9)
            return a + (b - a) * t, ra + (rb - ra) * t
        remaining -= length
    return points[-1]


def _branch_starts(branch, root: np.ndarray, radius: float) -> list[tuple[np.ndarray, float, float]]:
    """(start point, side sign, turn) of every copy of a branch."""
    if branch.side == "pair":  # a mirrored pair starts at the two flanks
        return [(root + (sign * radius * 0.8, 0, 0), sign, 0.0) for sign in (1.0, -1.0)]
    if branch.side == "around":
        return [(root, 1.0, 2 * np.pi * i / branch.count) for i in range(branch.count)]
    sign, turn = {"right": (1.0, 0.0), "left": (-1.0, 0.0)}.get(branch.side, (1.0, 0.0))
    return [(root, sign, turn)]


def body_figure(body: S.Body) -> S.Figure:
    skeleton = _Skeleton()
    trunk = skeleton.chain((0, 0, 0), body.trunk)

    copies: dict[str, list[list]] = {"trunk": [trunk]}
    for branch in body.branches:
        root, radius = _along(trunk, branch.at)
        for start, sign, turn in _branch_starts(branch, root, radius):
            if np.linalg.norm(start - root) > 1e-3:  # the link from the trunk to the flank
                first = branch.segments[0]
                skeleton.limb(skeleton.joint(root), skeleton.joint(start), first.radius, first.radius, first.material)
            copies.setdefault(branch.name, []).append(skeleton.chain(start, branch.segments, sign, turn))
    for blob in body.blobs:
        for points in copies.get(blob.on) or copies["trunk"]:
            centre, _ = _along(points, blob.at)
            skeleton.add_blob(blob, centre)
    skeleton.drop_to_ground()
    return S.Figure.model_construct(joints=skeleton.joints, limbs=skeleton.limbs, blobs=skeleton.blobs)
