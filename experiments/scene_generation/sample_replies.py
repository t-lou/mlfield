"""HAND-WRITTEN stand-ins for model answers, used by the tests and to try the engine without a model.

They show what the pipeline builds from good answers. They say nothing about how well a real model answers.
``SCENES[name] = (description, replies)``; replies are keyed like ``ScriptedBackend`` expects.
"""


def obj(ident, size, build="assembled", **extra):
    return {"id": ident, "name": ident, "description": ident, "size": size, "build": build, **extra}


def plan(objects, relations=(), size=(6, 5, 3), ground="ground", walls="paint"):
    return {
        "summary": "scene",
        "environment": {"size": size, "ground": ground, "walls": walls},
        "objects": objects,
        "relations": [{"subject": s, "relation": r, "target": t} for s, r, t in relations],
    }


def part(name, shape, size, material, to="", side="top", arrange="one", **extra):
    width, depth, height = size
    return {
        "name": name, "shape": shape, "width": width, "depth": depth, "height": height, "material": material,
        "attach_to": to, "side": side, "arrange": arrange, **extra,
    }  # fmt: skip


def joint(name, side, front, up):
    return {"name": name, "side": side, "front": front, "up": up}


def limb(start, end, start_radius, end_radius, material, mirror=False):
    return {"start": start, "end": end, "start_radius": start_radius, "end_radius": end_radius,
            "material": material, "mirror": mirror}  # fmt: skip


def blob(at, shape, size, material, mirror=False):
    width, depth, height = size
    return {"at": at, "shape": shape, "width": width, "depth": depth, "height": height, "material": material,
            "mirror": mirror}  # fmt: skip


def scene(plan_reply, materials, **objects):
    colors = [
        {"name": name, "color": color, "color2": [c * 0.75 for c in color], "pattern": pattern}
        for name, (color, pattern) in materials.items()
    ]
    return {
        "planner": plan_reply,
        "art": {"style": "plain, moderately realistic"},
        "materials": {"materials": colors},
        **{key.replace("__", ":"): value for key, value in objects.items()},
    }


WOOD = ((0.55, 0.36, 0.2), "grain")
LEG = (0.05, 0.05, 0.43)

STOOL = {"parts": [
    part("seat", "cylinder", (0.38, 0.38, 0.05), "oak"),
    part("legs", "cylinder", LEG, "oak", "seat", "bottom", "corners"),
]}  # fmt: skip
TABLE = {"parts": [
    part("top", "box", (1.2, 0.8, 0.05), "oak"),
    part("legs", "box", (0.07, 0.07, 0.7), "oak", "top", "bottom", "corners"),
    part("aprons", "box", (1.0, 0.03, 0.08), "oak", "top", "bottom", "front_back"),
]}  # fmt: skip
CHAIR = {"parts": [
    part("seat", "box", (0.45, 0.45, 0.05), "oak"),
    part("legs", "box", (0.045, 0.045, 0.42), "oak", "seat", "bottom", "corners"),
    part("posts", "box", (0.045, 0.045, 0.45), "oak", "seat", "top", "left_right", align="back"),
    part("rail", "box", (0.45, 0.03, 0.12), "oak", "seat", "top", align="back"),
    part("top_rail", "box", (0.45, 0.04, 0.08), "oak", "posts", "top"),
]}  # fmt: skip
LAMP = {"parts": [
    part("foot", "cylinder", (0.18, 0.18, 0.04), "brass"),
    part("stem", "cylinder", (0.03, 0.03, 0.3), "brass", "foot", "top"),
    part("shade", "cone", (0.3, 0.3, 0.2), "linen", "stem", "top"),
]}  # fmt: skip
WINDOW = {"parts": [
    part("frame", "box", (1.2, 0.06, 1.1), "paint_white"),
    part("panes", "box", (0.5, 0.02, 0.95), "glass", "frame", "front", "left_right"),
    part("sill", "box", (1.3, 0.14, 0.05), "paint_white", "frame", "bottom"),
]}  # fmt: skip

CABIN = {"parts": [
    part("walls", "box", (4, 3, 2.4), "planks"),
    part("base", "box", (4.2, 3.2, 0.3), "stone", "walls", "bottom"),
    part("roof", "wedge", (4.5, 3.5, 1.3), "shingles", "walls", "top"),
    part("door", "box", (0.9, 0.08, 1.8), "dark_wood", "walls", "front", align="bottom"),
    part("window_left", "box", (0.8, 0.06, 0.7), "glass", "walls", "front", align="left"),
    part("window_right", "box", (0.8, 0.06, 0.7), "glass", "walls", "front", align="right"),
]}  # fmt: skip
PINE = {"parts": [
    part("trunk", "cylinder", (0.35, 0.35, 1.2), "bark"),
    part("lower", "cone", (2.4, 2.4, 2.0), "needles", "trunk", "top"),
    part("middle", "cone", (1.8, 1.8, 1.7), "needles", "lower", "top"),
    part("tip", "cone", (1.2, 1.2, 1.4), "needles", "middle", "top"),
]}  # fmt: skip
BRIDGE = {"parts": [
    part("deck", "box", (2.6, 1.2, 0.15), "planks"),
    part("posts", "box", (0.1, 0.1, 0.7), "dark_wood", "deck", "top", "corners"),
    part("rails", "box", (2.6, 0.08, 0.08), "dark_wood", "deck", "top", "front_back"),
    part("supports", "box", (0.2, 1.2, 0.3), "stone", "deck", "bottom", "left_right"),
]}  # fmt: skip

DEVICE = {
    "joints": [
        joint("base", 0, 0, 0.05), joint("foot_r", 0.42, -0.2, 0.1), joint("bend_r", 0.5, -0.25, 0.75),
        joint("foot_c", 0, 0.48, 0.1), joint("bend_c", 0, 0.56, 0.75), joint("top", 0, 0, 1.25),
        joint("core", 0, 0, 0.7),
    ],
    "limbs": [
        limb("foot_r", "bend_r", 0.04, 0.035, "iron", True), limb("bend_r", "top", 0.035, 0.03, "iron", True),
        limb("foot_c", "bend_c", 0.04, 0.035, "iron"), limb("bend_c", "top", 0.035, 0.03, "iron"),
        limb("top", "core", 0.008, 0.008, "brass"),
    ],
    "blobs": [
        blob("base", "cylinder", (1.2, 1.2, 0.12), "iron"), blob("core", "sphere", (0.34, 0.34, 0.34), "brass"),
        blob("core", "ring", (0.46, 0.46, 0.05), "iron"), blob("top", "sphere", (0.14, 0.14, 0.1), "brass"),
    ],
}  # fmt: skip

PERSON = {
    "joints": [
        joint("pelvis", 0, 0, 0.95), joint("chest", 0, 0, 1.38), joint("neck", 0, 0, 1.5), joint("head", 0, 0, 1.65),
        joint("shoulder", 0.19, 0, 1.42), joint("elbow", 0.3, 0, 1.12), joint("wrist", 0.35, 0.05, 0.86),
        joint("hip", 0.1, 0, 0.93), joint("knee", 0.12, 0.01, 0.52), joint("ankle", 0.13, 0, 0.08),
        joint("toe", 0.14, 0.16, 0.04),
    ],
    "limbs": [
        limb("pelvis", "chest", 0.13, 0.16, "shirt"), limb("chest", "neck", 0.1, 0.05, "shirt"),
        limb("neck", "head", 0.05, 0.05, "skin"), limb("chest", "shoulder", 0.09, 0.07, "shirt", True),
        limb("shoulder", "elbow", 0.06, 0.045, "shirt", True), limb("elbow", "wrist", 0.045, 0.03, "skin", True),
        limb("pelvis", "hip", 0.11, 0.09, "trousers", True), limb("hip", "knee", 0.09, 0.06, "trousers", True),
        limb("knee", "ankle", 0.06, 0.045, "trousers", True), limb("ankle", "toe", 0.05, 0.04, "leather", True),
    ],
    "blobs": [blob("head", "sphere", (0.19, 0.21, 0.25), "skin"), blob("wrist", "sphere", (0.07, 0.05, 0.13), "skin",
                                                                        True)],
}  # fmt: skip


def segment(length, radius, end_radius, direction, material):
    return {"length": length, "radius": radius, "end_radius": end_radius, "direction": direction,
            "material": material}  # fmt: skip


def branch(name, at, side, *segments, count=4):
    return {"name": name, "at": at, "side": side, "count": count, "segments": list(segments)}


def mass(on, at, shape, size, material):
    width, depth, height = size
    return {"on": on, "at": at, "shape": shape, "width": width, "depth": depth, "height": height, "material": material}


# bodies without coordinates (build "organic")
PERSON_BODY = {
    "trunk": [segment(0.45, 0.14, 0.17, "up", "shirt"), segment(0.1, 0.06, 0.05, "up", "skin"),
              segment(0.18, 0.05, 0.05, "up", "skin")],
    "branches": [
        branch("leg", 0.02, "pair", segment(0.43, 0.09, 0.06, "down", "trousers"),
               segment(0.43, 0.06, 0.045, "down", "trousers"), segment(0.14, 0.045, 0.035, "forward", "leather")),
        branch("arm", 0.58, "pair", segment(0.32, 0.055, 0.04, "down_out", "shirt"),
               segment(0.28, 0.04, 0.028, "down", "skin")),
    ],
    "blobs": [mass("trunk", 1.0, "sphere", (0.2, 0.21, 0.25), "skin")],
}  # fmt: skip
TRIPOD_BODY = {
    "trunk": [segment(1.2, 0.04, 0.03, "up", "iron")],
    "branches": [branch("foot", 0.3, "around", segment(0.5, 0.035, 0.03, "down_out", "iron"), count=3)],
    "blobs": [mass("trunk", 1.0, "sphere", (0.34, 0.34, 0.34), "brass")],
}  # fmt: skip


def station(at, bottom, top, width, top_width):
    return {"at": at, "bottom": bottom, "top": top, "width": width, "top_width": top_width}


def zone(material, at, up, faces="all", see_through=False):
    return {"material": material, "at_from": at[0], "at_to": at[1], "up_from": up[0], "up_to": up[1], "faces": faces,
            "see_through": see_through}  # fmt: skip


def fitting(name, shape, at, up, side, size, material, arch=False, inside=False):
    length, thickness, height = size
    return {"name": name, "shape": shape, "at": at, "up": up, "side": side, "length": length,
            "thickness": thickness, "height": height, "material": material, "arch": arch,
            "inside": inside}  # fmt: skip


# a lofted outline (build "shell"): a small hatchback, 4.3 x 1.8 x 1.45 m
HATCHBACK = {
    "material": "lacquer",
    "roundness": 0.45,
    "stations": [
        station(0.0, 0.2, 0.46, 0.8, 0.66),
        station(0.06, 0.16, 0.54, 0.95, 0.8),
        station(0.2, 0.14, 0.6, 1.0, 0.86),
        station(0.31, 0.14, 0.65, 1.0, 0.88),
        station(0.46, 0.14, 0.96, 1.0, 0.7),
        station(0.62, 0.14, 1.0, 1.0, 0.7),
        station(0.8, 0.15, 0.95, 0.99, 0.69),
        station(0.95, 0.19, 0.7, 0.95, 0.72),
        station(1.0, 0.24, 0.62, 0.86, 0.7),
    ],
    "zones": [
        zone("trim", (0.0, 1.0), (0.0, 0.24)),
        zone("glass", (0.34, 0.83), (0.66, 0.91), "sides", True),
        zone("trim", (0.565, 0.59), (0.66, 0.91), "sides"),
        zone("glass", (0.32, 0.45), (0.66, 0.97), "top_and_ends", True),
        zone("glass", (0.84, 0.95), (0.68, 0.93), "top_and_ends", True),
        zone("lamp_front", (0.0, 0.035), (0.37, 0.49)),
        zone("lamp_back", (0.965, 1.0), (0.5, 0.62)),
    ],
    "fittings": [
        fitting("tyre", "cylinder", 0.19, 0.23, "both", (0.66, 0.24, 0.66), "rubber", arch=True),
        fitting("rim", "cylinder", 0.19, 0.23, "both", (0.42, 0.29, 0.42), "alloy"),
        fitting("tyre_back", "cylinder", 0.8, 0.23, "both", (0.66, 0.24, 0.66), "rubber", arch=True),
        fitting("rim_back", "cylinder", 0.8, 0.23, "both", (0.42, 0.29, 0.42), "alloy"),
        fitting("mirror", "box", 0.34, 0.67, "both", (0.14, 0.2, 0.11), "lacquer"),
        fitting("seat", "box", 0.48, 0.45, "both", (0.45, 0.5, 0.3), "cloth", inside=True),
        fitting("seat_back", "box", 0.53, 0.68, "both", (0.12, 0.45, 0.5), "cloth", inside=True),
        fitting("rear_bench", "box", 0.66, 0.45, "centre", (0.45, 1.3, 0.3), "cloth", inside=True),
        fitting("rear_back", "box", 0.72, 0.65, "centre", (0.12, 1.3, 0.45), "cloth", inside=True),
        fitting("dashboard", "box", 0.36, 0.56, "centre", (0.2, 1.4, 0.16), "trim", inside=True),
    ],
}

SCENES = {
    "hatchback": (
        "a small red hatchback",
        scene(
            plan([obj("hatchback", [4.3, 1.8, 1.45], build="shell")]),
            {
                "lacquer": ((0.6, 0.06, 0.05), "solid"),
                "glass": ((0.1, 0.14, 0.18), "solid"),
                "trim": ((0.08, 0.08, 0.09), "solid"),
                "rubber": ((0.04, 0.04, 0.04), "solid"),
                "alloy": ((0.7, 0.72, 0.75), "solid"),
                "lamp_front": ((0.95, 0.93, 0.8), "solid"),
                "lamp_back": ((0.8, 0.05, 0.03), "solid"),
                "cloth": ((0.35, 0.34, 0.33), "noise"),
            },
            shell__hatchback=HATCHBACK,
        ),
    ),
    "stool_table": (
        "a wooden stool and a table around it",
        scene(
            plan([obj("table", [1.2, 0.8, 0.75]), obj("stool", [0.4, 0.4, 0.48])], [("stool", "next_to", "table")]),
            {"oak": WOOD},
            blueprint__table=TABLE,
            blueprint__stool=STOOL,
        ),
    ),
    "room": (
        "A room with a wooden table, four chairs, a lamp on the table and a window on the left wall",
        scene(
            plan(
                [
                    obj("table", [1.4, 0.9, 0.75]),
                    obj("chair", [0.45, 0.45, 0.95], quantity=4),
                    obj("lamp", [0.3, 0.3, 0.5]),
                    obj("window", [1.3, 0.14, 1.15]),
                ],
                [("chair", "around", "table"), ("lamp", "on", "table"), ("window", "on_wall", "left")],
                ground="floorboards",
            ),
            {
                "oak": WOOD, "brass": ((0.75, 0.58, 0.22), "noise"), "linen": ((0.9, 0.85, 0.72), "noise"),
                "paint_white": ((0.92, 0.92, 0.9), "solid"), "glass": ((0.55, 0.72, 0.82), "solid"),
                "floorboards": ((0.45, 0.3, 0.18), "grain"), "paint": ((0.82, 0.79, 0.72), "noise"),
            },
            blueprint__table=TABLE,
            blueprint__chair=CHAIR,
            blueprint__lamp=LAMP,
            blueprint__window=WINDOW,
        ),
    ),
    "outdoor": (
        "A small wooden cabin next to a river, surrounded by pine trees, with a little bridge across the river",
        scene(
            plan(
                [
                    obj("river", [2.5, 20, 0.1], kind="ground_strip", depth=0.5),
                    obj("cabin", [4.5, 3.5, 4.0]),
                    obj("bridge", [3.5, 1.2, 1.15]),
                    obj("pine", [2.4, 2.4, 5.0], quantity=7, vary=True),
                ],
                [("cabin", "next_to", "river"), ("bridge", "across", "river"), ("pine", "around", "cabin")],
                size=(20, 20, 3),
                ground="grass",
            ),
            {
                "grass": ((0.3, 0.45, 0.15), "cells"), "river": ((0.15, 0.35, 0.5), "noise"),
                "planks": ((0.45, 0.3, 0.17), "grain"), "stone": ((0.5, 0.49, 0.46), "cells"),
                "shingles": ((0.3, 0.2, 0.15), "bricks"), "dark_wood": ((0.28, 0.17, 0.09), "grain"),
                "glass": ((0.55, 0.72, 0.82), "solid"), "bark": ((0.3, 0.2, 0.12), "grain"),
                "needles": ((0.1, 0.3, 0.15), "noise"),
            },
            blueprint__cabin=CABIN,
            blueprint__pine=PINE,
            blueprint__bridge=BRIDGE,
        ),
    ),
    "device": (
        "A strange mechanical device with a circular base, three curved supports and a suspended sphere",
        scene(
            plan([obj("device", [1.2, 1.2, 1.32], "organic")]),
            {"iron": ((0.3, 0.29, 0.28), "noise"), "brass": ((0.78, 0.6, 0.22), "noise")},
            body__device=TRIPOD_BODY,
        ),
    ),
    "person": (
        "a person standing",
        scene(
            plan([obj("person", [0.8, 0.35, 1.78], "organic")]),
            {
                "skin": ((0.8, 0.6, 0.47), "solid"), "shirt": ((0.2, 0.36, 0.6), "noise"),
                "trousers": ((0.2, 0.2, 0.24), "noise"), "leather": ((0.25, 0.14, 0.08), "noise"),
            },
            body__person=PERSON_BODY,
        ),
    ),
}  # fmt: skip
