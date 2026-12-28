"""Pipeline tests with scripted replies (hand-written stand-ins, not model output). No model needed.

The Blender test runs only where Blender or the ``bpy`` wheel is available.
"""

import json
import re
from pathlib import Path

import numpy as np
import pytest
from components.geometry.blender import export_bundle, find_blender
from components.geometry.export import read_ply
from components.geometry.mesh import merge
from experiments.scene_generation import checks, generate, prompts
from experiments.scene_generation import schemas as S
from experiments.scene_generation.blueprint import build_blueprint, build_figure, stand_and_scale
from experiments.scene_generation.body import body_figure
from experiments.scene_generation.config import SceneConfig
from experiments.scene_generation.environment import environment_from
from experiments.scene_generation.layout import solve
from experiments.scene_generation.llm import AgentRunner, ScriptedBackend
from experiments.scene_generation.pipeline import Pipeline
from experiments.scene_generation.sample_replies import (
    HATCHBACK,
    PERSON,
    PERSON_BODY,
    SCENES,
    blob,
    joint,
    limb,
    obj,
    part,
)
from experiments.scene_generation.shell import Outline, build_shell
from experiments.scene_generation.tidy import tidy


def replies(name="stool_table") -> dict:
    return json.loads(json.dumps(SCENES[name][1]))


def config(**limits) -> SceneConfig:
    cfg = SceneConfig()
    cfg.llm.backend = "scripted"
    cfg.render.width, cfg.render.height, cfg.render.blender = 160, 100, "off"
    for key, value in limits.items():
        setattr(cfg.limits, key, value)
    return cfg


def run(tmp_path, data, cfg=None, text=SCENES["stool_table"][0]):
    backend = ScriptedBackend(data)
    report = Pipeline(cfg or config(), tmp_path, backend).run(text)
    return report, backend


def blueprint(*parts):
    return S.Blueprint.model_validate({"parts": list(parts)})


def bounds(parts, name):
    return next(p.mesh for p in parts if p.name == name).bounds()


# ------------------------------------------------------------------ schemas and object building
def test_schema_rejects_bad_values_and_clips_long_strings():
    with pytest.raises(ValueError):
        blueprint(part("a", "castle", (1, 1, 1), "m"))
    with pytest.raises(ValueError):
        S.ObjectPlan(id="x", name="x", description="", size=(0, 1, 1), build="assembled")
    long = S.ObjectPlan(id="x" * 90, name="y" * 90, description="z" * 900, size=(1, 1, 1), build="assembled")
    assert len(long.id) == 40 and len(long.description) == 300
    assert S.MaterialSpec(name="m", color=(255, 0, 0), color2=(0, 0, 0)).color == (1.0, 0.0, 0.0)


def test_agent_runner_uses_json_grammar_and_validates_scene_schema(tmp_path):
    class RecordingBackend(ScriptedBackend):
        def generate(self, prompt, **kwargs):
            self.response_format = kwargs["response_format"]
            return super().generate(prompt, **kwargs)

    backend = RecordingBackend({"reviewer": {"approved": True, "findings": []}})
    result = AgentRunner(backend, tmp_path / "calls.jsonl", config()).ask("reviewer", "Review the scene.", S.Review)

    assert result.approved
    response_format = backend.response_format
    assert response_format["type"] == "json_object"
    assert "findings" in response_format["schema"]["properties"]
    assert "$defs" in response_format["schema"]

    def contains_size_bound(value):
        if isinstance(value, dict):
            return bool({"minLength", "maxLength", "minItems", "maxItems"} & value.keys()) or any(
                contains_size_bound(item) for item in value.values()
            )
        if isinstance(value, list):
            return any(contains_size_bound(item) for item in value)
        return False

    assert not contains_size_bound(response_format["schema"])


def test_legs_go_under_the_corners_and_stay_upright():
    parts, notes = build_blueprint(S.Blueprint.model_validate(SCENES["stool_table"][1]["blueprint:table"]))
    top, legs = bounds(parts, "top"), bounds(parts, "legs")
    assert not notes and legs[1][2] == pytest.approx(top[0][2], abs=0.01)
    assert np.allclose(legs[1][:2], top[1][:2], atol=1e-6) and np.allclose(legs[0][:2], top[0][:2], atol=1e-6)
    stood, _ = stand_and_scale(parts, (1.2, 0.8, 0.75), uniform=False)
    whole = [p.mesh.bounds() for p in stood]
    assert min(b[0][2] for b in whole) == pytest.approx(0) and max(b[1][2] for b in whole) == pytest.approx(0.75)
    assert checks.floating_parts(stood, 0.03) == []


@pytest.mark.parametrize("size", [(0.05, 0.05, 0.6), (0.6, 0.05, 0.05), (0.05, 0.6, 0.05), (0.5, 0.5, 0.04)])
def test_a_round_part_gets_its_direction_from_its_extents(size):
    parts, _ = build_blueprint(blueprint(part("a", "cylinder", size, "m")))
    mesh = parts[0].mesh
    assert np.allclose(mesh.size(), size, rtol=0.02)
    axis = int(np.argmax(size)) if max(size) > 2 * min(size) and sorted(size)[1] == min(size) else 2
    end = mesh.vertices[np.isclose(mesh.vertices[:, axis], mesh.vertices[:, axis].max())]
    assert len(end) > 20  # a flat cap at the end of the axis


def test_cylinder_axis_can_be_stated_when_dimensions_are_ambiguous():
    parts, _ = build_blueprint(blueprint(part("wheel", "cylinder", (0.65, 0.65, 0.45), "rubber", axis="x")))
    mesh = parts[0].mesh
    cap = mesh.vertices[np.isclose(mesh.vertices[:, 0], mesh.vertices[:, 0].min())]
    assert len(cap) > 20


def test_bad_blueprint_proportions_are_retried_before_scaling(tmp_path):
    backend = ScriptedBackend(
        {
            "blueprint:item": [
                {"parts": [part("body", "box", (1, 1, 4), "m")]},
                {"parts": [part("body", "box", (1, 1, 1), "m")]},
            ]
        }
    )
    pipeline = Pipeline(config(), tmp_path, backend)
    obj = S.ObjectPlan(id="item", name="item", description="item", size=(1, 1, 1), build="assembled")
    built = pipeline.build_object(obj, S.ArtDirection(style="plain"))

    assert backend.calls == ["blueprint:item", "blueprint:item"]
    assert np.allclose(merge([p.mesh for p in built]).size(), (1, 1, 1))
    records = [json.loads(line) for line in (tmp_path / "logs" / "llm_calls.jsonl").read_text().splitlines()]
    assert "reduce height (z)" in records[0]["error"]


def test_backrest_sits_on_the_back_edge_and_unknown_parents_are_reported():
    seat = part("seat", "box", (0.5, 0.5, 0.05), "m")
    parts, notes = build_blueprint(blueprint(seat, part("back", "box", (0.5, 0.04, 0.5), "m", "sofa", align="back")))
    assert bounds(parts, "back")[1][1] == pytest.approx(0.25) and "does not exist" in notes[0]
    with pytest.raises(ValueError, match="unique"):
        build_blueprint(blueprint(seat, seat))


def test_figure_is_mirrored_connected_and_upright():
    parts, notes = build_figure(S.Figure.model_validate(PERSON))
    whole = stand_and_scale(parts, (0.8, 0.35, 1.78), uniform=True)[0]
    low = np.min([p.mesh.bounds()[0] for p in whole], axis=0)
    high = np.max([p.mesh.bounds()[1] for p in whole], axis=0)
    assert not notes and high[2] - low[2] == pytest.approx(1.78) and high[0] == pytest.approx(-low[0], abs=0.01)
    assert low[1] < -0.1  # the feet point towards the viewer


def test_a_loose_piece_of_a_figure_is_linked():
    figure = S.Figure.model_validate(
        {
            "joints": [joint("a", 0, 0, 0), joint("b", 0, 0, 0.5), joint("c", 1, 0, 1)],
            "limbs": [limb("a", "b", 0.05, 0.05, "m")],
            "blobs": [blob("c", "sphere", (0.2, 0.2, 0.2), "m")],
        }
    )
    parts, notes = build_figure(figure)
    assert any(p.name.startswith("link") for p in parts) and notes
    assert checks.floating_parts(parts, 0.02) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a wooden stool and a table around it", ("studio", [])),
        ("a person standing", ("studio", [])),
        ("a cabin next to a river", ("ground", [])),
        ("a chair in a room", ("indoor", ["back", "left", "right"])),
        ("a window on the left wall", ("indoor", ["left"])),
        ("a tree with mushrooms", ("studio", [])),
    ],
)
def test_ground_and_walls_only_when_the_text_names_them(text, expected):
    assert environment_from(text) == expected


# ------------------------------------------------------------------ layout
def plan(objects, relations=(), **env):
    return S.ScenePlan.model_validate(
        {
            "summary": "s",
            "environment": env,
            "objects": [{"name": o["id"], "description": "", "build": "assembled", **o} for o in objects],
            "relations": [{"subject": s, "relation": r, "target": t} for s, r, t in relations],
        }
    )


def test_layout_satisfies_hard_relations_for_several_seeds():
    p = plan(
        [
            {"id": "path", "size": (2, 20, 0.1), "kind": "ground_strip"},
            {"id": "big", "size": (4, 4, 4)},
            {"id": "span", "size": (1.5, 1, 1)},
            {"id": "tall", "size": (2, 2, 5), "quantity": 6},
        ],
        [("big", "next_to", "path"), ("span", "across", "path"), ("tall", "around", "big")],
        setting="ground",
    )
    for seed in range(8):
        layout = solve(p, seed)
        assert [r["satisfied"] for r in layout.relations] == [True, True, True], seed
        assert len(layout.instances) == 8


def test_seats_face_the_table_and_manufactured_things_stand_straight():
    p = plan(
        [{"id": "t", "size": (1.4, 0.9, 0.75)}, {"id": "seat", "size": (0.5, 0.45, 0.9), "quantity": 4}],
        [("seat", "around", "t")],
    )
    layout = solve(p)
    assert layout.instances[0].yaw == 0
    for seat in layout.instances[1:]:
        front = np.array([np.sin(np.radians(seat.yaw)), -np.cos(np.radians(seat.yaw))])
        assert front @ -seat.position[:2] > 0.9 * np.linalg.norm(seat.position[:2])


@pytest.mark.parametrize("relation", ["inside", "under"])
def test_containment_and_under_relations_place_and_validate_in_three_dimensions(relation):
    p = plan(
        [{"id": "container", "size": (2, 2, 2)}, {"id": "item", "size": (0.5, 0.5, 0.5)}],
        [("item", relation, "container")],
    )
    layout = solve(p)
    assert layout.relations[0]["satisfied"] is True
    item = next(instance for instance in layout.instances if instance.object_id == "item")
    container = next(instance for instance in layout.instances if instance.object_id == "container")
    if relation == "inside":
        assert item.position[2] > container.position[2]
    else:
        assert item.position[2] <= container.position[2]


def test_plan_rejects_unplaced_scene_objects():
    pipeline = Pipeline(config(), Path("."), ScriptedBackend({}))
    unplaced = S.ScenePlan.model_validate(
        {
            "summary": "scene",
            "environment": {},
            "objects": [
                {"id": "table", "name": "table", "description": "", "size": (1, 1, 1), "build": "assembled"},
                {"id": "lamp", "name": "lamp", "description": "", "size": (1, 1, 1), "build": "assembled"},
            ],
        }
    )
    with pytest.raises(ValueError, match="placement relations"):
        pipeline._check_plan(unplaced)
    unplaced.relations = [S.Relation(subject="lamp", relation="next_to", target="table")]
    pipeline._check_plan(unplaced)
    unplaced.relations = [S.Relation(subject="LAMP", relation="next_to", target="TABLE")]
    pipeline._check_plan(unplaced)

    unplaced.relations = [S.Relation(subject="lamp", relation="on_wall", target="table")]
    with pytest.raises(ValueError, match="on_wall target"):
        pipeline._check_plan(unplaced)


def test_ground_relation_is_a_valid_scene_anchor():
    plan = S.ScenePlan.model_validate(
        {
            "summary": "scene",
            "environment": {},
            "objects": [{"id": "lamp", "name": "lamp", "description": "", "size": (1, 1, 1), "build": "assembled"}],
            "relations": [{"subject": "lamp", "relation": "on", "target": "ground"}],
        }
    )
    Pipeline(config(), Path("."), ScriptedBackend({}))._check_plan(plan)
    assert solve(plan).relations[0]["satisfied"]


def test_unsatisfiable_relation_is_reported_not_hidden():
    p = plan(
        [{"id": "a", "size": (1, 1, 1)}, {"id": "b", "size": (1, 1, 1)}],
        [("b", "right_of", "a"), ("b", "left_of", "a")],
    )
    assert False in [r["satisfied"] for r in solve(p).relations]


# ------------------------------------------------------------------ bodies and repairs of typical small-model answers
def test_a_body_plan_needs_no_coordinates_and_stands_on_the_ground():
    parts, notes = build_figure(body_figure(S.Body.model_validate(PERSON_BODY)))
    whole = merge([p.mesh for p in parts])
    low, high = whole.bounds()
    assert low[2] == pytest.approx(0, abs=0.02) and 1.6 < high[2] - low[2] < 2.0
    assert high[0] == pytest.approx(-low[0], abs=0.01) and not notes


def test_table_supports_a_model_put_on_the_sides_go_underneath():
    """Recorded from Qwen3.5-4B: two identical entries of four legs, on the left and right face of the top."""
    top = part("top", "box", (1.2, 0.8, 0.05), "m", side="bottom")
    legs = [
        part(n, "cylinder", (0.15, 0.15, 0.7), "m", "top", s, "corners")
        for n, s in (("leg1", "left"), ("leg2", "right"))
    ]
    parts, notes = build_blueprint(blueprint(top, *legs))
    assert [p.name for p in parts] == ["top", "leg1"] and len(notes) == 3
    assert bounds(parts, "leg1")[1][2] < bounds(parts, "top")[1][2]


def test_entries_that_are_not_objects_leave_the_plan():
    """Recorded from Qwen3.5-4B: the inside of a thing and an invented floor line listed as objects."""
    objects = [obj("car", [4.6, 1.8, 1.45]), obj("interior", [4.6, 1.8, 1.45]), obj("line", [4.6, 3, 0.01])]
    objects[2]["explicit"] = False
    result, notes = tidy(plan(objects, [("interior", "inside", "car"), ("car", "on", "line")]), "a car with an inside")
    assert [o.id for o in result.objects] == ["car"] and result.relations == [] and len(notes) >= 2


def test_copies_are_merged_tall_things_stand_and_in_front_of_is_obeyed():
    trees = [{**obj(f"tree_{i}", [2, 10, 4]), "name": "tree", "description": "a tall pine"} for i in (1, 2)]
    result, _ = tidy(
        plan([obj("cabin", [5, 8, 3]), *trees], [("cabin", "next_to", "tree_1")]), "a cabin in front of some trees"
    )
    assert [(o.id, o.quantity, o.size) for o in result.objects][1] == ("tree_1", 2, (2.0, 4.0, 10.0))
    assert [(r.subject, r.relation, r.target) for r in result.relations] == [("tree_1", "behind", "cabin")]


# ------------------------------------------------------------------ lofted outline
SIZE = (4.3, 1.8, 1.45)


def test_outline_surface_is_closed_faces_outwards_and_keeps_the_side_view():
    mesh = Outline(S.Shell.model_validate(HATCHBACK), SIZE).surface()
    edges = np.sort(np.concatenate([mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]]]), axis=1)
    assert set(np.unique(edges, axis=0, return_counts=True)[1]) == {2}
    a, b, c = mesh.vertices[mesh.faces].transpose(1, 0, 2)
    assert np.einsum("nj,nj->", a, np.cross(b, c)) > 0
    top = [mesh.vertices[np.abs(mesh.vertices[:, 0] - x) < 0.05, 2].max() for x in (-1.6, 0.4)]
    assert top[1] > top[0] + 0.4  # the cabin stands above the bonnet


def test_painting_cuts_straight_edges_and_fittings_stay_where_they_belong():
    parts, _ = build_shell(S.Shell.model_validate(HATCHBACK), SIZE)
    glass = next(p for p in parts if p.material == "glass")
    low, high = glass.mesh.bounds()
    assert glass.see_through and low[2] >= 0.66 * SIZE[2] - 1e-6 and high[2] <= 0.91 * SIZE[2] + 1e-6
    tyre, rim = bounds(parts, "tyre"), bounds(parts, "rim")
    assert abs(tyre[0][2]) < 0.02 and rim[1][1] > tyre[1][1]  # on the ground; the rim is visible
    assert bounds(parts, "seat")[1][1] < SIZE[1] / 2 - 0.1  # inside the walls


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"top": 0.1, "bottom": 0.2}, "above bottom"),
        ({"bottom": 0.1, "top": 0.9, "width": 1, "top_width": 1}, "plain block"),
    ],
)
def test_useless_outlines_are_rejected_with_a_reason(change, reason):
    data = {**HATCHBACK, "stations": [{**s, **change} for s in HATCHBACK["stations"]]}
    with pytest.raises(ValueError, match=reason):
        Outline(S.Shell.model_validate(data), SIZE)


# ------------------------------------------------------------------ plan corrections and placement
@pytest.mark.parametrize(
    "text, relations, expected",
    [
        ("a stool and a table around it", [("stool", "on", "table"), ("stool", "next_to", "table")], "next_to"),
        ("a stool and a table", [("stool", "on", "table")], "next_to"),
        ("a stool on a table", [("stool", "on", "table")], "on"),
    ],
)
def test_a_relation_the_text_does_not_support_is_corrected(text, relations, expected):
    result, notes = tidy(plan([obj("table", [1.2, 0.8, 0.75]), obj("stool", [0.4, 0.4, 0.48])], relations), text)
    assert [r.relation for r in result.relations] == [expected] and bool(notes) == (expected != "on")


def test_shell_can_be_requested_by_part_of_a_name():
    result, _ = tidy(plan([obj("car_1", [1.8, 4.5, 1.45])]), "a car", ["car"])
    assert result.objects[0].build == "shell" and result.objects[0].size == (4.5, 1.8, 1.45)


@pytest.mark.parametrize("relation", ["around", "next_to"])
def test_a_single_companion_stands_close_to_its_partner(relation):
    objects = [obj("table", [1.2, 0.8, 0.75]), obj("stool", [0.4, 0.4, 0.48])]
    scene = plan(objects, [("stool", relation, "table")])
    lay = solve(scene, 0)
    stool, table = (next(i for i in lay.instances if i.object_id == n) for n in ("stool", "table"))
    offset = np.abs(stool.position[:2] - table.position[:2])
    assert np.max(offset - (np.array([1.2, 0.8]) + 0.4) / 2) < 0.15


# ------------------------------------------------------------------ pipeline
@pytest.mark.parametrize("name", SCENES)
def test_scenarios_end_to_end(tmp_path, name):
    report, backend = run(tmp_path, replies(name), text=SCENES[name][0])
    measured = report["measured"]
    assert report["status"] == "passed", (measured["geometry_errors"], report["notes"])
    assert measured["instances_placed"] == measured["objects_requested"]
    assert len([c for c in backend.calls if c.startswith(("blueprint", "body", "shell"))]) == len(
        measured["objects_requested"]
    )
    mesh, colors = read_ply(tmp_path / "scene.ply")
    assert len(mesh.faces) >= measured["triangles"] and colors is not None and np.isfinite(mesh.vertices).all()
    for f in ("preview.png", "scene.json", "scene.obj", "bundle/bundle.json", "quality_report.json"):
        assert (tmp_path / f).stat().st_size > 100, f


def test_nothing_but_the_objects_is_exported_without_a_named_environment(tmp_path):
    run(tmp_path, replies())
    bundle = json.loads((tmp_path / "bundle" / "bundle.json").read_text())
    assert sorted(o["id"] for o in bundle["objects"]) == ["stool_1", "table_1"]


def test_resume_reuses_everything_and_one_object_can_be_regenerated(tmp_path):
    first, _ = run(tmp_path, replies())
    second, backend = run(tmp_path, replies())
    assert backend.calls == [] and second["measured"]["triangles"] == first["measured"]["triangles"]
    pipeline = Pipeline(config(), tmp_path, backend := ScriptedBackend(replies()))
    pipeline.store.forget("stool")
    pipeline.run(SCENES["stool_table"][0])
    assert backend.calls == ["blueprint:stool"]
    with pytest.raises(ValueError):
        pipeline.store.forget("nothing")


def test_a_changed_description_is_planned_again(tmp_path):
    run(tmp_path, replies())
    _, backend = run(tmp_path, replies(), text="another scene")
    assert "planner" in backend.calls


def test_invalid_answer_is_retried_with_the_reason(tmp_path):
    data = replies()
    data["blueprint:stool"] = ["no json here", data["blueprint:stool"]]
    report, _ = run(tmp_path, data)
    assert report["status"] == "passed"
    log = [json.loads(x) for x in (tmp_path / "logs" / "llm_calls.jsonl").read_text().splitlines()]
    bad = [c for c in log if c["target"] == "stool"]
    assert not bad[0]["ok"] and "rejected" in bad[1]["prompt"]


def test_an_object_without_a_valid_answer_is_reported_and_not_replaced(tmp_path):
    data = replies()
    data["blueprint:stool"] = "```python\nimport os\n```"
    report, _ = run(tmp_path, data)
    assert report["status"] == "failed"
    assert report["measured"]["objects_without_valid_answer"] == ["stool"]


def test_plan_revision_must_keep_what_the_user_named(tmp_path):
    data = replies("room")
    good = data["planner"]
    data["reviewer"] = {"approved": False, "findings": [{"target": "lamp", "problem": "p", "correction": "c"}]}
    dropped = json.loads(json.dumps(good))
    dropped["objects"] = [o for o in dropped["objects"] if o["id"] != "lamp"]
    dropped["relations"] = [r for r in dropped["relations"] if r["subject"] != "lamp"]
    data["revise"] = dropped
    result = Pipeline(config(), tmp_path, ScriptedBackend(data)).plan("a room")
    assert "lamp" in [o.id for o in result.objects]

    data = replies("room")
    data["reviewer"] = {"approved": False, "findings": [{"target": "scene", "problem": "p", "correction": "c"}]}
    added = json.loads(json.dumps(data["planner"]))
    added["objects"].append(
        {"id": "unrequested", "name": "unrequested", "description": "", "size": [1, 1, 1], "build": "assembled"}
    )
    added["relations"].append({"subject": "unrequested", "relation": "next_to", "target": "table"})
    data["revise"] = added
    result = Pipeline(config(), tmp_path / "addition", ScriptedBackend(data)).plan("a room")
    assert "unrequested" not in [o.id for o in result.objects]


def test_plan_revision_cannot_replace_a_hard_relation_with_a_different_placement(tmp_path):
    data = replies("room")
    original = next(relation for relation in data["planner"]["relations"] if relation.get("hard", True))
    data["reviewer"] = {"approved": False, "findings": [{"target": "scene", "problem": "p", "correction": "c"}]}
    revised = json.loads(json.dumps(data["planner"]))
    replaced = next(relation for relation in revised["relations"] if relation == original)
    replaced["relation"] = "inside" if original["relation"] != "inside" else "next_to"
    data["revise"] = revised

    result = Pipeline(config(), tmp_path, ScriptedBackend(data)).plan("a room")

    assert any(
        (r.subject, r.relation, r.target) == (original["subject"], original["relation"], original["target"])
        for r in result.relations
    )


def test_call_limit_stops_the_run_and_says_so(tmp_path):
    report, _ = run(tmp_path, replies("outdoor"), config(max_llm_calls=4), SCENES["outdoor"][0])
    assert report["stopped"] and report["status"] == "failed" and report["model_calls"] == 4


def test_visual_review_uses_the_vision_backend_only(tmp_path):
    class Vision(ScriptedBackend):
        def generate(self, prompt, images=None, **kw):
            assert images and Path(images[0]).read_bytes().startswith(b"\x89PNG")
            return super().generate(prompt, **kw)

    vision = Vision({"vision": {"approved": True, "findings": []}})
    report = Pipeline(config(), tmp_path, ScriptedBackend(replies()), vision).run(SCENES["stool_table"][0])
    assert vision.calls == ["vision"] and report["recognizability"].startswith("model-reviewed")


def test_prompts_carry_no_object_knowledge():
    source = Path(prompts.__file__).read_text().lower()
    words = r"cabin|house|tree|chair|stool|table|bridge|river|lamp|window|car|person|human|roof"
    assert re.findall(rf"\b({words})s?\b", source) == []


def test_command_line(tmp_path, capsys):
    reply_file = tmp_path / "replies.json"
    reply_file.write_text(json.dumps(replies()))
    args = ["generate", "--backend", "scripted", "--replies", str(reply_file), "--prompt", SCENES["stool_table"][0]]
    args += ["--output", str(tmp_path / "out"), "--path-config", str(tmp_path / "c.yaml"), "--width", "160"]
    args += ["--set", "render.blender=off", "--set", "render.height=100"]
    assert generate.main(args) == 0 and "[passed]" in capsys.readouterr().out
    assert generate.main(args[:5] + ["--output", str(tmp_path / "new"), "--path-config", str(tmp_path / "c.yaml")]) == 2
    assert generate.main(["hardware"]) == 0 and "qwen3.5-4b" in capsys.readouterr().out


@pytest.mark.skipif(find_blender() is None, reason="neither Blender nor bpy available")
def test_blender_writes_an_editable_file_with_hierarchy(tmp_path):
    run(tmp_path, replies())
    export_bundle(tmp_path / "bundle", tmp_path / "scene.blend", glb=tmp_path / "scene.glb")
    assert (tmp_path / "scene.blend").stat().st_size > 10_000 and (tmp_path / "scene.glb").stat().st_size > 10_000


def test_blend_without_blender_fails_before_any_model_call(tmp_path, monkeypatch):
    monkeypatch.setattr("experiments.scene_generation.pipeline.find_blender", lambda: None)
    cfg = config()
    cfg.render.blender = "require"
    backend = ScriptedBackend(replies())
    with pytest.raises(RuntimeError, match="Blender was not found"):
        Pipeline(cfg, tmp_path, backend).run("a stool")
    assert backend.calls == []


def test_failed_blender_export_keeps_the_report(tmp_path, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr("experiments.scene_generation.pipeline.find_blender", lambda: ["blender"])
    monkeypatch.setattr("experiments.scene_generation.pipeline.export_bundle", broken)
    cfg = config()
    cfg.render.blender = "require"
    run(tmp_path, replies(), cfg)
    assert (tmp_path / "quality_report.json").is_file() and (tmp_path / "scene.ply").is_file()
