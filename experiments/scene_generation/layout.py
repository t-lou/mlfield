"""Places instances from the plan's relations. Deterministic for a seed; the LLM never supplies coordinates.

Every hard relation is checked again after placement, so the quality report states which ones hold.
"""

from dataclasses import dataclass, field

import numpy as np
from experiments.scene_generation import schemas as S

WALL_THICKNESS = 0.15


@dataclass
class Instance:
    id: str
    object_id: str
    size: np.ndarray  # footprint and height of this instance
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    yaw: float = 0.0
    scale: np.ndarray = field(default_factory=lambda: np.ones(3))
    variant: int = 0

    def half_extent(self) -> np.ndarray:
        """Half size of the axis-aligned footprint after rotation."""
        a = np.radians(self.yaw)
        w, d = self.size[:2] / 2
        return np.array([abs(np.cos(a)) * w + abs(np.sin(a)) * d, abs(np.sin(a)) * w + abs(np.cos(a)) * d])


@dataclass
class Strip:
    """A flat long feature (path) through the scene."""

    object_id: str
    points: np.ndarray  # (N, 2) centreline
    width: float

    def x_at(self, y: float) -> float:
        return float(np.interp(y, self.points[:, 1], self.points[:, 0]))

    def distance(self, p) -> float:
        a, b = self.points[:-1], self.points[1:]
        ab = b - a
        t = np.clip(((p[:2] - a) * ab).sum(1) / (ab * ab).sum(1), 0, 1)
        return float(np.linalg.norm(a + t[:, None] * ab - p[:2], axis=1).min())


@dataclass
class Layout:
    instances: list[Instance]
    strips: list[Strip]
    extent: tuple[float, float]  # ground width, depth
    wall_openings: dict[str, list[tuple]] = field(default_factory=dict)  # wall -> (along, z, width, height)
    relations: list[dict] = field(default_factory=list)  # {relation, subject, target, satisfied, hard}
    warnings: list[str] = field(default_factory=list)


def contact_distance(a_half, b_half, direction) -> float:
    """Distance between the centres of two footprints that just touch, ``b`` lying in ``direction`` from ``a``."""
    u = np.abs(np.asarray(direction, float))
    u = u / max(np.linalg.norm(u), 1e-9)
    reach = np.asarray(a_half, float) + np.asarray(b_half, float)
    return float(min(reach[i] / u[i] for i in range(2) if u[i] > 1e-9))


def _overlap(a: Instance, b: Instance) -> float:
    d = a.half_extent() + b.half_extent() - np.abs(a.position[:2] - b.position[:2])
    return float(np.prod(np.clip(d, 0, None)))


class Solver:
    def __init__(self, plan: S.ScenePlan, seed: int, max_instances: int, height_at=None):
        """``height_at(object_id, instance, xy)``: top surface of a placed instance under a point, or None."""
        self.plan = plan
        self.rng = np.random.default_rng(seed)
        self.max_instances = max_instances
        self.height_at = height_at
        self.objects = {o.id: o for o in plan.objects}
        self.placed: dict[str, list[Instance]] = {}
        self.strips: dict[str, Strip] = {}
        self.fixed: list[Instance] = []
        indoor = plan.environment.setting == "indoor"
        self.walls = plan.environment.wall_sides
        w, d, _ = plan.environment.size
        if indoor:
            self.extent = (float(np.clip(w, 3, 30)), float(np.clip(d, 3, 30)))
        else:
            span = max((max(o.size[:2]) for o in plan.objects if o.kind == "solid"), default=4)
            self.extent = (max(float(np.clip(w, 8, 80)), span * 4), max(float(np.clip(d, 8, 80)), span * 4))
        self.indoor = indoor
        self.out = Layout([], [], self.extent)

    # ------------------------------------------------------------------ helpers
    def _relations_of(self, object_id: str) -> list[S.Relation]:
        return [r for r in self.plan.relations if r.subject == object_id and r.relation != "facing"]

    def _order(self) -> list[S.ObjectPlan]:
        """Targets before subjects; among the free ones the largest first (it anchors the scene)."""
        pending = [o for o in self.plan.objects if o.kind == "solid"]
        pending.sort(key=lambda o: (o.quantity, -float(np.prod(o.size))))
        done, out = set(self.strips), []
        while pending:
            ready = [
                o
                for o in pending
                if all(r.target in done or r.target not in self.objects for r in self._relations_of(o.id))
            ]
            pick = ready[0] if ready else pending[0]  # a cycle: break it at the largest object
            if not ready:
                self.out.warnings.append(f"cyclic relations at '{pick.id}'")
            pending.remove(pick)
            out.append(pick)
            done.add(pick.id)
        return out

    def _inside_ground(self, inst: Instance) -> bool:
        half = np.array(self.extent) / 2 - (WALL_THICKNESS if self.indoor else 0)
        return bool(np.all(np.abs(inst.position[:2]) + inst.half_extent() <= half + 1e-6))

    def _cost(self, inst: Instance, ignore: set[str], avoid_strips: bool) -> float:
        cost = sum(_overlap(inst, other) for other in self.fixed if other.object_id not in ignore)
        if avoid_strips:
            for strip in self.strips.values():
                gap = strip.distance(inst.position) - strip.width / 2 - float(inst.half_extent().min())
                cost += max(0.0, -gap) * 10
        if not self._inside_ground(inst):
            cost += 5.0
        return cost

    def _best(self, inst: Instance, sample, ignore: set[str] = frozenset(), avoid_strips=True, tries=60) -> None:
        best = None
        for attempt in range(tries):
            position, yaw = sample(attempt)
            inst.position, inst.yaw = position, yaw
            cost = self._cost(inst, ignore, avoid_strips)
            if best is None or cost < best[0] - 1e-9:
                best = (cost, position, yaw)
            if cost <= 1e-9:
                break
        _, inst.position, inst.yaw = best

    # ------------------------------------------------------------------ strips
    def _make_strips(self) -> None:
        strips = [o for o in self.plan.objects if o.kind == "ground_strip"]
        for i, obj in enumerate(strips):
            width = float(np.clip(min(obj.size[:2]), 0.3, self.extent[0] / 4))
            # runs front to back, to one side so that the middle stays free for the main object
            side = -1 if i % 2 else 1
            x0 = side * self.extent[0] * 0.2
            y = np.linspace(-self.extent[1] / 2, self.extent[1] / 2, 33)
            phase = self.rng.uniform(0, 2 * np.pi)
            x = x0 + width * 0.45 * np.sin(2 * np.pi * y / self.extent[1] * 1.3 + phase)
            strip = Strip(obj.id, np.c_[x, y], width)
            self.strips[obj.id] = strip
            self.out.strips.append(strip)

    # ------------------------------------------------------------------ solids
    def _turn(self, obj: S.ObjectPlan, spread: float) -> float:
        return self._jitter(spread) if obj.vary else 0.0  # manufactured things stand straight

    def _jitter(self, spread: float) -> float:
        return self.rng.uniform(-spread, spread)

    def _place(self, obj: S.ObjectPlan, inst: Instance, number: int, count: int) -> None:
        relations = self._relations_of(obj.id)
        rel = relations[0] if relations else None

        if rel and rel.relation == "on_wall" or (self.indoor and rel and rel.target in ("left", "right", "back")):
            self._on_wall(inst, rel.target if rel.target in ("left", "right", "back") else "back", number, count)
            return
        if rel and rel.target in self.strips:
            self._place_at_strip(rel, inst, number, count)
            return

        targets = self.placed.get(rel.target, []) if rel else []
        if not targets:  # no relation: anchor in the middle, then free space
            self._place_free(obj, inst, count)
            return

        if not rel:
            raise AssertionError("unreachable: without relations there are no targets")
        target = targets[number % len(targets)]
        if rel.relation in ("on", "above"):
            self._place_on(obj, rel, inst, target, count)
        elif rel.relation == "inside":
            self._place_inside(obj, rel, inst, target, number)
        elif rel.relation == "under":
            inst.position = np.array([target.position[0], target.position[1], 0.0])
            inst.yaw = self._turn(obj, 10)
        elif rel.relation == "around":
            self._place_around(obj, rel, inst, target, number, count)
        else:
            self._place_beside(obj, rel, inst, target, number, count)

    def _place_at_strip(self, rel: S.Relation, inst: Instance, number: int, count: int) -> None:
        """Across / on a path or river, or else beside it."""
        rng, jitter = self.rng, self._jitter
        strip = self.strips[rel.target]
        # towards the camera, so that the main object beside the path does not hide what spans it
        front = -self.extent[1] * 0.2 if rel.relation == "across" else 0.0
        y = front + jitter(self.extent[1] * 0.06) + (number - (count - 1) / 2) * inst.size[1] * 1.5
        if rel.relation in ("across", "on", "above"):
            slope = (strip.x_at(y + 0.2) - strip.x_at(y - 0.2)) / 0.4
            needed = strip.width * 1.4
            if inst.size[0] < needed:
                factor = needed / inst.size[0]
                inst.scale[0] *= factor
                inst.size[0] *= factor
                self.out.warnings.append(f"'{inst.id}' stretched by {factor:.2f} to span '{rel.target}'")
            inst.position = np.array([strip.x_at(y), y, 0.0])
            inst.yaw = float(-np.degrees(np.arctan(slope)))
            return
        # beside the strip: the middle of the scene is preferred
        side = -1.0 if strip.points[:, 0].mean() > 0 else 1.0
        obj = self.objects[inst.object_id]

        def beside(attempt):
            yy = jitter(self.extent[1] * (0.1 + attempt / 200)) if attempt or count > 1 else 0.0
            gap = strip.width / 2 + inst.size[0] / 2 + 0.6 + rng.uniform(0, 0.05 * attempt)
            return np.array([strip.x_at(yy) + side * gap, yy, 0.0]), self._turn(obj, 12)

        self._best(inst, beside)

    def _place_free(self, obj: S.ObjectPlan, inst: Instance, count: int) -> None:
        rng, jitter = self.rng, self._jitter
        half = np.array(self.extent) / 2

        def free(attempt):
            if attempt == 0 and not self.fixed:
                return np.zeros(3), self._turn(obj, 8)
            if count == 1 and not obj.vary and self.fixed:
                anchor = self.fixed[0]
                d = np.array([(1, 0), (-1, 0), (0, -1), (0, 1)][attempt % 4], float)
                dist = contact_distance(anchor.half_extent(), inst.size[:2] / 2, d) + 0.1 + 0.05 * attempt
                return np.array([*(anchor.position[:2] + d * dist), 0.0]), self._turn(obj, 8)
            reach = min(1.0, 0.25 + attempt / 50)
            p = np.array([jitter(half[0] * reach), jitter(half[1] * reach), 0.0])
            return p, float(rng.uniform(0, 360)) if obj.vary and count > 2 else self._turn(obj, 15)

        self._best(inst, free)

    def _place_on(self, obj: S.ObjectPlan, rel: S.Relation, inst: Instance, target: Instance, count: int) -> None:
        rng = self.rng
        t_half, own = target.half_extent(), inst.size[:2] / 2

        def on_top(attempt):
            room = np.clip(t_half - own, 0, None) * 0.8
            offset = np.zeros(2) if attempt == 0 and count == 1 else rng.uniform(-1, 1, 2) * room
            return np.array([*(target.position[:2] + offset), 0.0]), self._turn(obj, 10)

        self._best(inst, on_top, ignore={o.object_id for o in self.fixed} - {obj.id}, avoid_strips=False)
        z = self.height_at(target, inst.position[:2]) if self.height_at else None
        z = target.position[2] + target.size[2] if z is None else z
        inst.position[2] = z + (0.5 if rel.relation == "above" else 0.0)

    def _place_inside(self, obj: S.ObjectPlan, rel: S.Relation, inst: Instance, target: Instance, number: int) -> None:
        t_half, own = target.half_extent(), inst.size[:2] / 2
        inst.position = target.position.copy()
        inst.position[2] += max((target.size[2] - inst.size[2]) / 2, 0)
        inst.yaw = self._turn(obj, 10)
        # several things inside one container share its length instead of standing in each other
        inside = [r.subject for r in self.plan.relations if r.relation == "inside" and r.target == rel.target]
        total = sum(self.objects[s].quantity for s in inside)
        slot = sum(self.objects[s].quantity for s in inside[: inside.index(obj.id)]) + number
        if total > 1:
            axis = int(np.argmax(t_half))
            room = max(t_half[axis] - own[axis], 0) * 0.9
            inst.position[axis] += (slot / (total - 1) * 2 - 1) * min(room, t_half[axis] * 0.45)

    def _place_around(
        self, obj: S.ObjectPlan, rel: S.Relation, inst: Instance, target: Instance, number: int, count: int
    ) -> None:
        rng, jitter = self.rng, self._jitter
        t_half, own = target.half_extent(), inst.size[:2] / 2
        ring = float(np.linalg.norm(t_half)) + float(own.max())
        tall = inst.size[2] > max(1.5, 0.8 * target.size[2])  # could hide the target
        # leave the camera side open for tall things, so they do not hide the object in the middle
        arc = (np.radians(-35), np.radians(215)) if tall else (0.0, 2 * np.pi)
        gap = 0.8 if tall else 0.05
        seats = count <= 6 and not tall  # a small set may tuck under the edge of its target

        def facing_target(p):  # the front (-Y) towards what it surrounds
            if obj.vary:
                return float(rng.uniform(0, 360))
            d = target.position[:2] - p
            return float(np.degrees(np.arctan2(d[0], -d[1])))

        def around(attempt):
            if seats and count == 1:  # one companion: at the front, or else another side, at the edge
                normal = np.array([(0, -1), (1, 0), (-1, 0), (0, 1)][attempt % 4], float)
                turned = own[::-1] if normal[0] else own
                tuck = min(0.3 * inst.size[1], 0.12) if inst.size[2] < 0.85 * target.size[2] else -0.04
                dist = contact_distance(t_half, turned, normal) - tuck
                yaw = float(np.degrees(np.arctan2(-normal[0], normal[1])))
                return np.array([*(target.position[:2] + normal * dist), 0.0]), yaw
            if seats:
                angle = 2 * np.pi * number / count + (jitter(0.1) if attempt else 0)
                if count == 4:  # one per side reads best
                    side = number
                    normal = np.array([(0, -1), (1, 0), (0, 1), (-1, 0)][side], float)
                    along = np.abs(normal[::-1])
                    # a seat turned towards the target shows it its depth
                    dist = abs(normal @ t_half) + inst.size[1] / 2 * 1.05 - min(0.12, own.min() * 0.5)
                    p = target.position[:2] + normal * (dist + attempt * 0.02) + along * jitter(0.05)
                    return np.array([*p, 0.0]), float(np.degrees(np.arctan2(-normal[0], normal[1])))
            else:
                span = arc[1] - arc[0]
                angle = arc[0] + span * (number + 0.5) / count + jitter(span / count * 0.45)
            radius = ring + gap + rng.uniform(0, 0.4 + attempt * 0.05) * (1 if tall else 0.2)
            p = target.position[:2] + radius * np.array([np.cos(angle), np.sin(angle)])
            return np.array([*p, 0.0]), facing_target(p)

        self._best(inst, around, ignore={rel.target} if seats else set())

    def _place_beside(
        self, obj: S.ObjectPlan, rel: S.Relation, inst: Instance, target: Instance, number: int, count: int
    ) -> None:
        rng, jitter = self.rng, self._jitter
        t_half, own = target.half_extent(), inst.size[:2] / 2
        direction = {"left_of": (-1, 0), "right_of": (1, 0), "in_front_of": (0, -1), "behind": (0, 1)}.get(rel.relation)

        def beside(attempt):
            if direction:
                d = np.array(direction, float)
            else:  # next_to, along: either side, then front / back
                d = np.array([(1, 0), (-1, 0), (0, 1), (0, -1)][(attempt // 4) % 4], float)
            across = np.abs(d[::-1])
            # close by: "next to" means within reach, not somewhere in that direction
            dist = contact_distance(t_half, own, d) + 0.08 + rng.uniform(0, attempt * 0.04)
            slide = across * jitter(0.2 + attempt * 0.03) + across * (number - (count - 1) / 2) * 1.2 * own.max() * 2
            return np.array([*(target.position[:2] + d * dist + slide), 0.0]), self._turn(obj, 10)

        self._best(inst, beside)

    def _on_wall(self, inst: Instance, wall: str, number: int, count: int) -> None:
        w, d = self.extent
        if wall not in self.walls and self.walls:
            wall = self.walls[0]
        length = d if wall in ("left", "right") else w
        along = (number + 0.5) / count * length - length / 2
        height = inst.size[2]
        z = max(0.0, min(1.0, self.plan.environment.size[2] - height - 0.2))
        if height > 1.8:  # door-like: starts at the floor
            z = 0.0
        depth = inst.size[1]
        inset = WALL_THICKNESS / 2
        if wall == "left":
            inst.position, inst.yaw = np.array([-w / 2 + inset, along, z]), 90.0
        elif wall == "right":
            inst.position, inst.yaw = np.array([w / 2 - inset, along, z]), -90.0
        else:
            inst.position, inst.yaw = np.array([along, d / 2 - inset, z]), 0.0
        if depth <= 0.4:  # thin things (windows, doors) get an opening; thick ones hang in front of the wall
            self.out.wall_openings.setdefault(wall, []).append((along, z, inst.size[0], height))
        else:
            normal = {"left": (1, 0), "right": (-1, 0), "back": (0, -1)}[wall]
            inst.position[:2] += np.array(normal) * depth / 2

    # ------------------------------------------------------------------ driver
    def solve(self) -> Layout:
        self._make_strips()
        total = 0
        for obj in self._order():
            count = min(obj.quantity, self.max_instances - total)
            if count < obj.quantity:
                self.out.warnings.append(f"'{obj.id}': only {max(count, 0)} of {obj.quantity} placed (instance limit)")
            self.placed[obj.id] = []
            for number in range(max(count, 0)):
                scale = float(self.rng.uniform(0.82, 1.15)) if obj.vary and count > 1 else 1.0
                inst = Instance(f"{obj.id}_{number + 1}", obj.id, np.array(obj.size, float) * scale)
                inst.scale = np.full(3, scale)
                inst.variant = number
                self._place(obj, inst, number, count)
                self.placed[obj.id].append(inst)
                self.fixed.append(inst)
                self.out.instances.append(inst)
                total += 1
        self.out.relations = [self._check(r) for r in self.plan.relations]
        return self.out

    def _check(self, r: S.Relation) -> dict:
        """True / False, or None where this solver has no test for the relation."""
        subjects = self.placed.get(r.subject, [])
        satisfied = None
        if r.relation == "on_wall" and r.target in ("left", "right", "back"):
            satisfied = self._on_wall_holds(r.target, subjects)
        elif r.target in self.strips and subjects:
            satisfied = self._strip_holds(r, subjects)
        elif r.target in ("ground", "floor") and subjects and r.relation == "on":
            satisfied = all(abs(s.position[2]) <= 1e-6 for s in subjects)
        elif subjects and self.placed.get(r.target):
            results = [_relation_holds(r.relation, s, _nearest(self.placed[r.target], s)) for s in subjects]
            satisfied = None if results[0] is None else bool(all(results))
        elif r.relation != "facing":
            satisfied = False
        if r.relation == "facing" and subjects and self.placed.get(r.target):
            for s in subjects:  # turn the front (-Y) towards the nearest target
                d = _nearest(self.placed[r.target], s).position[:2] - s.position[:2]
                s.yaw = float(np.degrees(np.arctan2(d[0], -d[1])))
            satisfied = True
        return {**r.model_dump(), "satisfied": satisfied}

    def _on_wall_holds(self, wall: str, subjects: list) -> bool:
        axis, sign = {"left": (0, -1), "right": (0, 1), "back": (1, 1)}[wall]
        return bool(subjects) and all(
            sign * s.position[axis] > self.extent[axis] / 2 - s.size[1] - WALL_THICKNESS for s in subjects
        )

    def _strip_holds(self, r: S.Relation, subjects: list) -> bool:
        strip = self.strips[r.target]
        if r.relation in ("across", "on", "above"):
            return all(strip.distance(s.position) < strip.width / 4 and s.size[0] >= strip.width for s in subjects)
        return all(strip.distance(s.position) >= strip.width / 2 for s in subjects)


def _nearest(targets: list, subject: Instance) -> Instance:
    return min(targets, key=lambda t: np.linalg.norm(t.position[:2] - subject.position[:2]))


def _inside(s: Instance, t: Instance, d: np.ndarray) -> bool:
    return bool(
        np.all(np.abs(d[:2]) + s.half_extent() <= t.half_extent() + 1e-6)
        and s.position[2] >= t.position[2] - 1e-6
        and s.position[2] + s.size[2] <= t.position[2] + t.size[2] + 1e-6
    )


def _near(s: Instance, t: Instance, d: np.ndarray) -> bool:
    return bool(np.linalg.norm(d[:2]) <= np.linalg.norm(s.half_extent() + t.half_extent()) + 3.0)


# relation -> test on (subject, target, offset from target to subject)
_RELATION_TESTS = {
    "on": lambda s, t, d: bool(np.all(np.abs(d[:2]) <= t.half_extent() + 1e-6) and d[2] > 0),
    "above": lambda s, t, d: d[2] > 0,
    "inside": _inside,
    "under": lambda s, t, d: bool(d[2] <= 1e-6 and np.all(np.abs(d[:2]) <= s.half_extent() + t.half_extent() + 1e-6)),
    "left_of": lambda s, t, d: d[0] < 0,
    "right_of": lambda s, t, d: d[0] > 0,
    "in_front_of": lambda s, t, d: d[1] < 0,
    "behind": lambda s, t, d: d[1] > 0,
    "around": _near,
    "next_to": _near,
    "along": _near,
}


def _relation_holds(relation: str, s: Instance, t: Instance):
    """True / False, or None for a relation without a test."""
    test = _RELATION_TESTS.get(relation)
    return None if test is None else test(s, t, s.position - t.position)


def solve(plan: S.ScenePlan, seed: int = 0, max_instances: int = 40, height_at=None) -> Layout:
    return Solver(plan, seed, max_instances, height_at).solve()
