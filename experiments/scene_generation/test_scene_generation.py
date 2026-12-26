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
from experiments.scene_generation import checks, generate, prompts
from experiments.scene_generation import schemas as S
from experiments.scene_generation.config import SceneConfig
from experiments.scene_generation.layout import solve
from experiments.scene_generation.llm import AgentRunner, ScriptedBackend
from experiments.scene_generation.pipeline import Pipeline
from experiments.scene_generation.recipe import build_recipe

FIXTURES = Path(__file__).parent / "fixtures"
SCENARIOS = ("a_indoor", "b_outdoor", "c_device")


def replies(name="c_device") -> dict:
    return json.loads((FIXTURES / f"{name}.json").read_text())


def config(**limits) -> SceneConfig:
    cfg = SceneConfig()
    cfg.llm.backend = "scripted"
    cfg.render.width, cfg.render.height, cfg.render.blender = 160, 100, "off"
    for key, value in limits.items():
        setattr(cfg.limits, key, value)
    return cfg


def run(tmp_path, data, cfg=None, text="a device"):
    backend = ScriptedBackend(data)
    report = Pipeline(cfg or config(), tmp_path, backend).run(text)
    return report, backend


def box(name="a", size=(1, 1, 1), position=(0, 0, 0.5), **kw):
    return {"shape": "box", "name": name, "material": "iron", "size": size, "position": position, **kw}


def recipe(*parts):
    return S.Recipe.model_validate({"parts": list(parts)})


# ------------------------------------------------------------------ schemas and recipes
def test_schema_rejects_unknown_fields_and_bad_values():
    with pytest.raises(ValueError):
        recipe(box(radius=2))
    with pytest.raises(ValueError):
        recipe({"shape": "castle", "name": "a", "material": "m"})
    with pytest.raises(ValueError):
        S.ObjectPlan(id="x", name="x", description="", size=(0, 1, 1))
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


def test_attach_places_a_part_flush_on_another():
    parts = build_recipe(recipe(box("low"), box("high", (0.5, 0.5, 0.5), (0, 0, 0), attach={"to": "low"})))
    assert parts[1].mesh.bounds()[0][2] == pytest.approx(1.0)


def test_attach_to_a_later_part_and_exceeded_budget_are_rejected():
    with pytest.raises(ValueError, match="earlier part"):
        build_recipe(recipe(box("a", attach={"to": "b"}), box("b")))
    with pytest.raises(ValueError, match="budget"):
        build_recipe(recipe(box(repeat={"kind": "linear", "count": 100, "step": (2, 0, 0)})), max_faces=500)


def test_repeat_is_reproducible_for_a_seed():
    r = recipe(box(repeat={"kind": "linear", "count": 20, "step": (1.2, 0, 0), "jitter": 0.3, "missing": 0.3}))
    a, b, c = (build_recipe(r, seed)[0].mesh for seed in (1, 1, 2))
    assert np.array_equal(a.vertices, b.vertices) and not np.array_equal(a.vertices, c.vertices)
    assert len(a.faces) < 20 * 12


def test_checks_find_wrong_size_and_floating_parts():
    parts = build_recipe(recipe(box("a"), box("b", position=(5, 0, 0.5))))
    codes = {f["code"] for f in checks.check_component(parts, (1, 1, 1), 1000)}
    assert codes == {"dimensions", "floating_parts"}
    assert checks.fit_scale((1, 1, 1), (2, 1, 1)).tolist() == [2, 1, 1]
    assert checks.fit_scale((1, 1, 1), (9, 1, 1)) is None  # would distort: keep and report


# ------------------------------------------------------------------ layout
def plan(objects, relations=(), **env):
    return S.ScenePlan.model_validate(
        {
            "summary": "s",
            "environment": env,
            "objects": [{"name": o["id"], "description": "", **o} for o in objects],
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
    )
    for seed in range(8):
        layout = solve(p, seed)
        assert [r["satisfied"] for r in layout.relations] == [True, True, True], seed
        assert len(layout.instances) == 8


def test_unsatisfiable_relation_is_reported_not_hidden():
    p = plan(
        [{"id": "a", "size": (1, 1, 1)}, {"id": "b", "size": (1, 1, 1)}],
        [("b", "right_of", "a"), ("b", "left_of", "a")],
    )
    assert False in [r["satisfied"] for r in solve(p).relations]


# ------------------------------------------------------------------ pipeline
@pytest.mark.parametrize("name", SCENARIOS)
def test_scenarios_end_to_end(tmp_path, name):
    cfg = config()
    report, _ = run(tmp_path, replies(name), cfg, (FIXTURES / f"{name}.txt").read_text())
    measured = report["measured"]
    assert measured["hard_relations"]["violated"] == [] and measured["objects_not_built"] == []
    assert measured["instances_placed"] == measured["objects_requested"]
    assert measured["missing_components"] == {}
    mesh, colors = read_ply(tmp_path / "scene.ply")
    assert len(mesh.faces) >= measured["triangles"] and colors is not None
    assert np.isfinite(mesh.vertices).all()
    for f in ("preview.png", "scene.json", "scene.obj", "bundle/bundle.json", "quality_report.json"):
        assert (tmp_path / f).stat().st_size > 100, f
    assert report["recognizability"].startswith("not evaluated")
    calls = [json.loads(x) for x in (tmp_path / "logs" / "llm_calls.jsonl").read_text().splitlines()]
    assert all({"agent", "prompt", "raw", "parsed", "ok", "attempt"} <= set(c) for c in calls)


def test_resume_reuses_everything_and_one_component_can_be_regenerated(tmp_path):
    first, _ = run(tmp_path, replies())
    second, backend = run(tmp_path, replies())
    assert backend.calls == [] and second["measured"]["triangles"] == first["measured"]["triangles"]
    pipeline = Pipeline(config(), tmp_path, backend := ScriptedBackend(replies()))
    pipeline.store.forget("device/sphere")
    pipeline.run("a device")
    assert backend.calls == ["geometry:device/sphere"]
    with pytest.raises(ValueError):
        pipeline.store.forget("device/nothing")


def test_a_changed_description_is_planned_again(tmp_path):
    run(tmp_path, replies())
    _, backend = run(tmp_path, replies(), text="another device")
    assert "planner" in backend.calls


def test_invalid_answer_is_retried_with_the_reason(tmp_path):
    data = replies()
    data["geometry:device/base"] = ["no json here", data["geometry:device/base"]]
    report, _ = run(tmp_path, data)
    assert report["status"] == "passed"
    log = [json.loads(x) for x in (tmp_path / "logs" / "llm_calls.jsonl").read_text().splitlines()]
    bad = [c for c in log if c["target"] == "device/base"]
    assert not bad[0]["ok"] and "rejected" in bad[1]["prompt"]


def test_a_component_that_cannot_be_built_is_reported_and_not_replaced(tmp_path):
    data = replies()
    data["geometry:device/sphere"] = "```python\nimport os\n```"
    report, _ = run(tmp_path, data)
    assert report["status"] == "partial"
    assert report["measured"]["missing_components"] == {"device": ["sphere"]}
    bundle = json.loads((tmp_path / "bundle" / "bundle.json").read_text())
    assert not any(p["component"] == "sphere" for o in bundle["objects"] for p in o["parts"])


def test_repair_patches_one_part_and_keeps_the_others(tmp_path):
    data = replies()
    good = data["geometry:device/sphere"]
    broken = json.loads(json.dumps(good))
    broken["parts"][1]["position"] = [3, 0, 0.33]  # the ring floats away
    data["geometry:device/sphere"] = broken
    fix = {"action": "replace", "name": "equator", "part": good["parts"][1]}
    data["repair:device/sphere"] = {"edits": [fix]}
    report, _ = run(tmp_path, data)
    assert report["status"] == "passed"
    stored = json.loads((tmp_path / "artifacts/objects/device/components/sphere.json").read_text())["data"]
    assert stored["findings"] == [] and stored["repairs"][0]["improved"]
    assert [p["name"] for p in stored["recipe"]["parts"]] == [p["name"] for p in good["parts"]]


def test_useless_repairs_stop_instead_of_looping(tmp_path):
    data = replies()
    broken = data["geometry:device/sphere"]
    broken["parts"][1]["position"] = [3, 0, 0.33]
    data["repair:device/sphere"] = {"edits": [{"action": "replace", "name": "equator", "part": broken["parts"][1]}]}
    cfg = config()
    cfg.rounds.repairs, cfg.rounds.critiques = 10, 0
    report, backend = run(tmp_path, data, cfg)
    assert backend.calls.count("repair:device/sphere") == 1  # same problem again -> stop
    assert report["status"] == "partial" and report["measured"]["geometry_errors"]


def test_plan_revision_must_keep_what_the_user_named(tmp_path):
    data = replies("a_indoor")
    good = data["planner"]
    data["reviewer"] = {"approved": False, "findings": [{"target": "lamp", "problem": "p", "correction": "c"}]}
    dropped = json.loads(json.dumps(good))
    dropped["objects"] = [o for o in dropped["objects"] if o["id"] != "lamp"]
    dropped["relations"] = [r for r in dropped["relations"] if r["subject"] != "lamp"]
    data["revise"] = dropped
    result = Pipeline(config(), tmp_path, ScriptedBackend(data)).plan("a room")
    assert "lamp" in [o.id for o in result.objects]


def test_call_limit_stops_the_run_and_says_so(tmp_path):
    report, _ = run(tmp_path, replies("b_outdoor"), config(max_llm_calls=8), "outdoor")
    assert report["stopped"] and report["status"] == "failed" and report["model_calls"] == 8


def test_visual_review_uses_the_vision_backend_only(tmp_path):
    class Vision(ScriptedBackend):
        def generate(self, prompt, images=None, **kw):
            assert images and Path(images[0]).read_bytes().startswith(b"\x89PNG")
            return super().generate(prompt, **kw)

    vision = Vision({"vision": {"approved": True, "findings": []}})
    report = Pipeline(config(), tmp_path, ScriptedBackend(replies()), vision).run("a device")
    assert vision.calls == ["vision"] and report["recognizability"].startswith("model-reviewed")


def test_prompts_carry_no_object_knowledge():
    source = Path(prompts.__file__).read_text().lower()
    words = r"cabin|house|tree|chair|table|bridge|river|lamp|window|car|sphere|roof|leaf pine"
    assert re.findall(rf"\b({words})s?\b", source) == []


def test_command_line(tmp_path, capsys):
    args = ["generate", "--backend", "scripted", "--replies", str(FIXTURES / "c_device.json"), "--prompt", "a device"]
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
        Pipeline(cfg, tmp_path, backend).run("a device")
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
