"""Typed contracts between the agents. The same models give the JSON schema that constrains the LLM's answer.

Conventions used everywhere: meters, Z up, angles in degrees. World: the camera looks towards +Y, so left is -X and
back is +Y. Object frame: origin at the centre of the base, the front faces -Y, the long / spanning axis is +X.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator

Vec3 = tuple[float, float, float]


def _clip(length: int):
    """Over-long strings are shortened, not rejected: the grammar cannot enforce lengths (see ``llm.py``)."""
    return BeforeValidator(lambda v: v[:length] if isinstance(v, str) else v)


Name = Annotated[str, _clip(40), Field(min_length=1, max_length=40)]
Text = Annotated[str, _clip(300), Field(max_length=300)]
Size = Annotated[float, Field(gt=0, le=200)]
Color = tuple[float, float, float]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


def slug(name: str) -> str:
    """Identifier usable in file names, whatever the model wrote."""
    out = "".join(c if c.isascii() and c.isalnum() else "_" for c in name.strip().lower()).strip("_")
    return out[:40] or "item"


# ------------------------------------------------------------------------------------------------ scenario
RELATIONS = (
    "on", "under", "inside", "next_to", "left_of", "right_of", "in_front_of", "behind",
    "around", "across", "along", "on_wall", "above", "facing",
)  # fmt: skip


class ObjectPlan(Strict):
    id: Name
    name: Name
    description: Text
    quantity: int = Field(1, ge=1, le=40)
    size: Vec3  # width (x), depth (y), height (z) of one instance
    kind: Literal["solid", "ground_strip"] = "solid"  # ground_strip: flat long feature lying in the ground
    depth: float = Field(0, ge=0, le=5)  # ground_strip: how far it is sunk into the ground (0: flat on it)
    # "organic": bodies, plants, curved or free forms, built from a skeleton; "assembled": constructed from solids
    build: Literal["shell", "assembled", "organic"]
    attributes: list[Text] = Field(default_factory=list, max_length=10)
    vary: bool = False  # copies differ in size (natural things); false for manufactured sets
    explicit: bool = True  # named by the user (hard) or inferred (soft)

    @field_validator("id")
    @classmethod
    def _slug(cls, v):
        return slug(v)

    @field_validator("size")
    @classmethod
    def _positive(cls, v):
        if not all(0.01 <= x <= 200 for x in v):
            raise ValueError("every size component must be between 0.01 and 200 meters")
        return v


class Relation(Strict):
    subject: Name
    relation: Literal[RELATIONS]
    target: Name  # an object id, or "left"/"right"/"back" for on_wall
    hard: bool = True


class Environment(Strict):
    # decided from the words of the description (``environment.py``), not by the model
    setting: Literal["studio", "ground", "indoor"] = "studio"
    wall_sides: list[Literal["back", "left", "right"]] = Field(default_factory=list)
    size: Vec3 = (20.0, 20.0, 3.0)  # floor width and depth; indoor: wall height
    ground: Name = "ground"  # material name of ground / floor
    walls: Name = "wall"  # material name of the walls (indoor)
    time_of_day: Name = "day"


class ScenePlan(Strict):
    summary: Text
    environment: Environment
    objects: list[ObjectPlan] = Field(min_length=1, max_length=12)
    relations: list[Relation] = Field(default_factory=list, max_length=30)
    soft_assumptions: list[Text] = Field(default_factory=list, max_length=10)
    free_parameters: list[Text] = Field(default_factory=list, max_length=10)


class Finding(Strict):
    target: Name  # object id or "scene"
    problem: Text
    correction: Text  # what to change, concretely


class Review(Strict):
    approved: bool
    findings: list[Finding] = Field(default_factory=list, max_length=8)


# ------------------------------------------------------------------------------------------------ art direction
class Lighting(Strict):
    sun_azimuth: float = Field(225, ge=0, le=360)
    sun_elevation: float = Field(35, ge=3, le=89)
    sun_color: Color = (1.0, 0.93, 0.82)
    sun_strength: float = Field(1.0, ge=0.1, le=2.0)
    ambient_color: Color = (0.45, 0.52, 0.65)
    sky_color: Color = (0.62, 0.74, 0.9)


class ArtDirection(Strict):
    style: Text
    detail_priorities: list[Text] = Field(default_factory=list, max_length=8)
    acceptable_simplifications: list[Text] = Field(default_factory=list, max_length=8)
    palette: list[Text] = Field(default_factory=list, max_length=8)
    lighting: Lighting = Field(default_factory=Lighting)


# ------------------------------------------------------------------------------------------------ objects
Side = Literal["top", "bottom", "left", "right", "front", "back", "inside"]


class Part(Strict):
    """One solid. All fields that decide the shape are required, so the grammar makes the model state them."""

    name: Name
    shape: Literal["box", "cylinder", "cone", "sphere", "ring", "wedge", "foliage"]
    width: Size  # left to right (x)
    depth: Size  # front to back (y)
    height: Size  # bottom to top (z)
    material: Name
    attach_to: str  # name of an earlier part, "" for the first
    side: Side
    arrange: Literal["one", "corners", "left_right", "front_back", "row", "ring"]
    count: int = Field(1, ge=1, le=60)  # row, ring
    axis: Literal["x", "y", "z"] | None = None  # cylinder axis; inferred only when omitted
    align: Literal["center", "left", "right", "front", "back", "top", "bottom"] = "center"


class Blueprint(Strict):
    parts: list[Part] = Field(min_length=1, max_length=24)


class Joint(Strict):
    name: Name
    side: float = Field(ge=-20, le=20)  # to the right
    front: float = Field(ge=-20, le=20)  # towards the viewer
    up: float = Field(ge=-1, le=40)  # above the ground


class Limb(Strict):
    start: Name
    end: Name
    start_radius: float = Field(gt=0, le=5)
    end_radius: float = Field(gt=0, le=5)
    material: Name
    mirror: bool  # repeat on the other side


class Blob(Strict):
    at: Name  # joint
    shape: Literal["sphere", "box", "cylinder", "cone", "ring", "foliage"]
    width: Size
    depth: Size
    height: Size
    material: Name
    mirror: bool = False


class Figure(Strict):
    joints: list[Joint] = Field(min_length=2, max_length=40)
    limbs: list[Limb] = Field(min_length=1, max_length=30)
    blobs: list[Blob] = Field(default_factory=list, max_length=20)


Share = Annotated[float, Field(ge=0, le=1)]

Direction = Literal[
    "up", "down", "forward", "back", "out", "up_forward", "up_back", "down_forward", "down_back", "up_out", "down_out"
]


class Segment(Strict):
    length: float = Field(gt=0, le=40)
    radius: float = Field(gt=0, le=5)  # thickness at its start
    end_radius: float = Field(gt=0, le=5)
    direction: Direction
    material: Name


class Branch(Strict):
    name: Name
    at: Share  # where it leaves the trunk, 0 = the first end
    side: Literal["pair", "around", "centre", "left", "right"]
    count: int = Field(4, ge=2, le=12)  # around only
    segments: list[Segment] = Field(min_length=1, max_length=5)


class Mass(Strict):
    on: str  # "trunk" or a branch name
    at: Share
    shape: Literal["sphere", "box", "cylinder", "cone", "ring", "foliage"]
    width: Size
    depth: Size
    height: Size
    material: Name


class Body(Strict):
    """A body or plant described without coordinates (see ``body.py``)."""

    trunk: list[Segment] = Field(min_length=1, max_length=8)
    branches: list[Branch] = Field(default_factory=list, max_length=8)
    blobs: list[Mass] = Field(default_factory=list, max_length=12)


class Station(Strict):
    """A cross-section. Heights are shares of the object's height, widths shares of its width."""

    at: Share  # position along the length, 0 = front end
    bottom: Share
    top: Share
    width: Share  # at half height
    top_width: Share  # at the top


class Zone(Strict):
    material: Name
    at_from: Share
    at_to: Share
    up_from: Share
    up_to: Share
    faces: Literal["all", "sides", "top_and_ends"]
    see_through: bool = False


class Fitting(Strict):
    name: Name
    shape: Literal["box", "cylinder", "cone", "sphere", "ring"]
    at: Share
    up: Share  # height of its centre
    side: Literal["both", "centre", "left", "right"]
    length: Size  # along the body, meters
    thickness: Size  # across the body
    height: Size
    material: Name
    arch: bool = False  # the underside is recessed round it
    inside: bool = False  # within the body (a pair sits left and right of the middle), not on its surface


class Shell(Strict):
    material: Name
    roundness: Share  # of the cross-section: 0 boxy, 1 elliptical
    stations: list[Station] = Field(min_length=4, max_length=16)
    zones: list[Zone] = Field(default_factory=list, max_length=10)
    fittings: list[Fitting] = Field(default_factory=list, max_length=16)


class MaterialSpec(Strict):
    name: Name
    color: Color
    color2: Color
    roughness: float = Field(0.7, ge=0, le=1)
    metallic: float = Field(0, ge=0, le=1)
    pattern: Literal["solid", "noise", "grain", "bricks", "cells", "stripes"] = "noise"
    scale: float = Field(0.3, gt=0, le=20)
    bump: float = Field(0.3, ge=0, le=1)
    opacity: float = Field(1, ge=0.1, le=1)
    emission: float = Field(0, ge=0, le=3)

    @field_validator("color", "color2")
    @classmethod
    def _unit(cls, v):
        if max(v) > 1:  # models often answer in 0..255
            v = tuple(c / 255 for c in v)
        return tuple(min(1.0, max(0.0, c)) for c in v)


class Materials(Strict):
    materials: list[MaterialSpec] = Field(min_length=1, max_length=30)
