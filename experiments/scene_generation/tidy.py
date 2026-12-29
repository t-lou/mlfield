"""Deterministic corrections of a plan before it is used. A small model often states relations that contradict each
other or the description; each rule here relies only on the words of the description and on the planned sizes."""

import re

import numpy as np
from experiments.scene_generation import schemas as S

_SUPPORT_WORDS = re.compile(r"\b(?:on|onto|upon|atop|above|over|top|stacked|mounted)\b", re.IGNORECASE)
_BESIDE = ("next_to", "left_of", "right_of", "in_front_of", "behind", "around")


def _fix_shapes(plan: S.ScenePlan, description: str, shell_names: list[str], notes: list[str]) -> None:
    for o in plan.objects:
        width, depth, height = o.size
        if depth > height >= width and re.search(r"\b(?:tall|standing|upright)\b", o.description, re.IGNORECASE):
            o.size = (width, height, depth)
            notes.append(f"'{o.id}' is described as tall: depth and height were swapped")
        if o.build == "shell" and height < 0.05 * max(width, depth):
            o.build = "assembled"  # a flat thing has no outline to loft
    wanted = {S.slug(n) for n in shell_names}
    for o in plan.objects:
        if any(w in o.id or w in S.slug(o.name) for w in wanted):  # "car" also finds "car_1"
            o.build = "shell"
        if o.build == "shell" and o.size[1] > o.size[0]:  # the long side faces the viewer
            o.size = (o.size[1], o.size[0], o.size[2])


def _fix_relations(plan: S.ScenePlan, description: str, notes: list[str]) -> list[S.Relation]:
    """The relations without contradictions; some are reworded or turned around."""
    objects = {o.id: o for o in plan.objects}
    beside = {frozenset((r.subject, r.target)) for r in plan.relations if r.relation in _BESIDE}
    kept: list[S.Relation] = []
    for r in plan.relations:
        subject, target = objects.get(r.subject), objects.get(r.target)
        if r.relation in ("on", "above") and subject and target and target.kind == "solid":
            if frozenset((r.subject, r.target)) in beside:
                notes.append(f"'{r.subject} {r.relation} {r.target}' contradicts another relation and was dropped")
                continue
            _check_support(r, subject, target, description, notes)
        elif r.relation in ("around", "next_to") and subject and target:
            single = subject.quantity == 1 and target.quantity == 1
            area = subject.size[0] * subject.size[1], target.size[0] * target.size[1]
            if single and area[0] > 1.5 * area[1]:  # the larger thing stays put, the smaller one goes to it
                r.subject, r.target = r.target, r.subject
        kept.append(r)
    return kept


def _check_support(r: S.Relation, subject, target, description: str, notes: list[str]) -> None:
    """A bulky object is only put on another one if the text says so."""
    bulky = subject.size[2] > 0.4 * target.size[2] and (
        subject.size[0] * subject.size[1] > 0.12 * target.size[0] * target.size[1]
    )
    if bulky and not _SUPPORT_WORDS.search(description):
        r.relation = "next_to"
        notes.append(f"the text does not put '{r.subject}' on '{r.target}': placed next to it")


def tidy(plan: S.ScenePlan, description: str, shell_names: list[str] = ()) -> tuple[S.ScenePlan, list[str]]:
    plan = plan.model_copy(deep=True)
    notes: list[str] = []
    _drop_extras(plan, notes)
    _merge_identical(plan, notes)
    _fix_shapes(plan, description, shell_names, notes)
    kept = _fix_relations(plan, description, notes)
    unique = {}
    for r in kept:  # one placement per pair; a swap can create a second one
        unique.setdefault(frozenset((r.subject, r.target)), r)
    plan.relations = list(unique.values())
    _in_front_of(plan, description, notes)
    return plan, notes


def _remove(plan: S.ScenePlan, gone: str) -> None:
    plan.objects = [o for o in plan.objects if o.id != gone]
    plan.relations = [r for r in plan.relations if gone not in (r.subject, r.target)]


def _drop_extras(plan: S.ScenePlan, notes: list[str]) -> None:
    """Entries that are not objects of their own: the surroundings, the inside of another object, and flat things the
    text never named."""
    floor_and_height = np.array(plan.environment.size, float)
    for o in list(plan.objects):
        if len(plan.objects) == 1:
            return
        if np.all(np.abs(np.array(o.size) / floor_and_height - 1) < 0.1):
            notes.append(f"'{o.id}' is the surroundings, not an object, and was left out")
        elif not o.explicit and o.size[2] <= 0.05:
            notes.append(f"'{o.id}' is not named in the text and was left out")
        else:
            host = next((h for r in plan.relations if r.subject == o.id and r.relation == "inside"
                         for h in plan.objects if h.id == r.target), None)  # fmt: skip
            if host is None or not np.all(np.array(o.size) >= 0.8 * np.array(host.size)):
                continue
            host.description = f"{host.description}. Inside it: {o.description}"[:600]
            notes.append(f"'{o.id}' is as large as '{host.id}' around it: it is part of that object")
        _remove(plan, o.id)


def _merge_identical(plan: S.ScenePlan, notes: list[str]) -> None:
    first: dict[tuple, S.ObjectPlan] = {}
    for o in list(plan.objects):
        kept = first.setdefault((o.name, o.description, tuple(o.size), o.build), o)
        if kept is o:
            continue
        kept.quantity += o.quantity
        for r in plan.relations:
            r.subject = kept.id if r.subject == o.id else r.subject
            r.target = kept.id if r.target == o.id else r.target
        plan.objects = [x for x in plan.objects if x.id != o.id]
        plan.relations = [r for r in plan.relations if r.subject != r.target]
        notes.append(f"'{o.id}' is the same as '{kept.id}': counted there")


def _in_front_of(plan: S.ScenePlan, description: str, notes: list[str]) -> None:
    """ "A in front of B" in the text decides where B goes, whatever the plan says."""
    before, found, after = description.lower().partition(" in front of ")
    if not found:
        return

    def named(text):
        return [o for o in plan.objects if re.search(rf"\b{re.escape(o.name.lower())}(?:s|es)?\b", text)]

    near, far = named(before), named(after)
    if len(near) != 1 or len(far) != 1 or near == far:
        return
    pair = {near[0].id, far[0].id}
    plan.relations = [r for r in plan.relations if {r.subject, r.target} != pair]
    plan.relations.append(S.Relation(subject=far[0].id, relation="behind", target=near[0].id, hard=True))
    notes.append(f"'{far[0].id}' goes behind '{near[0].id}', as the text says")
