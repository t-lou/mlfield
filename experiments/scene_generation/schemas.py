"""Typed contracts between the agents. The same models give the JSON schema that constrains the LLM's answer.

Conventions used everywhere: meters, Z up, angles in degrees. World: the camera looks towards +Y, so left is -X and
back is +Y. Object frame: origin at the centre of the base, the front faces -Y, the long / spanning axis is +X.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Vec3 = tuple[float, float, float]
Name = Annotated[str, Field(min_length=1, max_length=40)]
Text = Annotated[str, Field(max_length=300)]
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
    setting: Literal["indoor", "outdoor"] = "outdoor"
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


# ------------------------------------------------------------------------------------------------ recipes
class Attach(Strict):
    """Place a part against a side of another one; ``position`` then is an offset from that contact point."""

    to: Name
    side: Literal["top", "bottom", "left", "right", "front", "back"] = "top"


class Repeat(Strict):
    kind: Literal["linear", "radial", "grid", "mirror"]
    count: int = Field(2, ge=1, le=200)  # linear, radial
    step: Vec3 = (0, 0, 0)  # linear: offset between copies; grid: spacing per axis
    counts: tuple[int, int, int] = (1, 1, 1)  # grid
    radius: float = Field(0, ge=0, le=100)  # radial
    axes: Literal["x", "y", "xy"] = "x"  # mirror
    jitter: float = Field(0, ge=0, le=5)  # random position offset (m)
    turn_jitter: float = Field(0, ge=0, le=180)  # random rotation about Z (deg)
    size_jitter: float = Field(0, ge=0, le=0.6)  # random relative scale
    missing: float = Field(0, ge=0, le=0.8)  # fraction of copies left out (damage, irregularity)

    @field_validator("counts")
    @classmethod
    def _counts(cls, v):
        if not all(1 <= c <= 50 for c in v) or v[0] * v[1] * v[2] > 400:
            raise ValueError("grid counts must be 1..50 each and at most 400 copies")
        return v


class Cut(Strict):
    """A hole subtracted from a solid; position relative to the part's centre."""

    shape: Literal["box", "cylinder", "ellipsoid"] = "box"
    size: Vec3
    position: Vec3 = (0, 0, 0)
    rotation: Vec3 = (0, 0, 0)


class PartBase(Strict):
    name: Name
    material: Name
    position: Vec3 = (0, 0, 0)
    rotation: Vec3 = (0, 0, 0)
    attach: Attach | None = None
    repeat: Repeat | None = None
    roughen: float = Field(0, ge=0, le=1)  # surface noise amplitude in meters
    taper: float = Field(1, ge=0, le=3)  # XY scale at the top relative to the bottom
    twist: float = Field(0, ge=-720, le=720)  # degrees from bottom to top
    bend: float = Field(0, ge=-180, le=180)  # degrees, bends +Z towards +X
    detached: bool = False  # true if it intentionally touches nothing


class Box(PartBase):
    shape: Literal["box"]
    size: Vec3
    bevel: float = Field(0, ge=0, le=1)
    cuts: list[Cut] = Field(default_factory=list, max_length=8)


class Cylinder(PartBase):
    shape: Literal["cylinder"]
    radius: Size
    height: Size
    top_radius: float | None = Field(None, ge=0, le=100)
    axis: Literal["x", "y", "z"] = "z"
    segments: int = Field(16, ge=3, le=64)
    cuts: list[Cut] = Field(default_factory=list, max_length=8)


class Ellipsoid(PartBase):
    shape: Literal["ellipsoid"]
    size: Vec3
    cuts: list[Cut] = Field(default_factory=list, max_length=8)


class Torus(PartBase):
    shape: Literal["torus"]
    radius: Size
    tube_radius: Size
    axis: Literal["x", "y", "z"] = "z"


class Prism(PartBase):
    """Outline extruded by ``depth`` along ``axis``. axis y: points are (x, z); x: (y, z); z: (x, y)."""

    shape: Literal["prism"]
    points: list[tuple[float, float]] = Field(min_length=3, max_length=16)
    depth: Size
    axis: Literal["x", "y", "z"] = "y"
    cuts: list[Cut] = Field(default_factory=list, max_length=8)


class Revolve(PartBase):
    shape: Literal["revolve"]
    profile: list[tuple[float, float]] = Field(min_length=2, max_length=16)  # (radius, z) bottom to top
    segments: int = Field(20, ge=6, le=48)


class Tube(PartBase):
    shape: Literal["tube"]
    path: list[Vec3] = Field(min_length=2, max_length=12)
    radius: Size
    end_radius: float | None = Field(None, gt=0, le=20)
    smooth: bool = True


class Opening(Strict):
    x: float  # hole centre relative to the panel centre
    z: float
    width: Size
    height: Size


class Panel(PartBase):
    """Upright wall-like slab with rectangular openings. facing y: spans X; facing x: spans Y."""

    shape: Literal["panel"]
    width: Size
    height: Size
    thickness: Size
    facing: Literal["x", "y"] = "y"
    openings: list[Opening] = Field(default_factory=list, max_length=12)


class Branching(PartBase):
    """Recursive branches growing upwards from ``position``."""

    shape: Literal["branching"]
    height: Size
    radius: Size
    levels: int = Field(2, ge=1, le=3)
    branches: int = Field(8, ge=2, le=24)
    angle: float = Field(65, ge=5, le=130)
    length_ratio: float = Field(0.45, ge=0.15, le=0.9)
    start: float = Field(0.25, ge=0, le=0.9)
    upward: float = Field(0.15, ge=-1, le=1)
    leaf_material: str | None = None
    leaf_shape: Literal["blade", "needle", "disc"] = "blade"
    leaf_size: float = Field(0.15, gt=0, le=2)
    leaves_per_tip: int = Field(12, ge=0, le=60)


class Foliage(PartBase):
    """Cloud of small cards in an ellipsoid volume (leaves, tufts, fuzz)."""

    shape: Literal["foliage"]
    size: Vec3
    count: int = Field(200, ge=1, le=3000)
    leaf_size: float = Field(0.15, gt=0, le=2)
    leaf_shape: Literal["blade", "needle", "disc"] = "blade"


Part = Annotated[
    Box | Cylinder | Ellipsoid | Torus | Prism | Revolve | Tube | Panel | Branching | Foliage,
    Field(discriminator="shape"),
]


class Recipe(Strict):
    parts: list[Part] = Field(min_length=1, max_length=40)


class Component(Strict):
    name: Name
    description: Text
    size: Vec3
    position: Vec3 = (0, 0, 0)  # centre of the component's base in the object frame
    attach: Attach | None = None
    repeat: Repeat | None = None
    decompose: bool = False  # too complex to build directly: break it down further
    essential: bool = True

    @field_validator("name")
    @classmethod
    def _slug(cls, v):
        return slug(v)


class Architecture(Strict):
    components: list[Component] = Field(min_length=1, max_length=12)


class Edit(Strict):
    action: Literal["replace", "add", "remove"]
    name: Name  # the part to replace or remove, or the name of the new part
    part: Part | None = None


class Patch(Strict):
    edits: list[Edit] = Field(min_length=1, max_length=8)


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
