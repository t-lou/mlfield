"""The staged pipeline. Each stage stores its result with a hash of its inputs, so a run can be resumed, and a
single object or component can be rebuilt by deleting its artifact."""

import copy
import hashlib
import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from components.geometry.blender import export_bundle, find_blender
from components.geometry.materials import Material
from components.geometry.mesh import merge
from components.utils.logger import logger
from experiments.scene_generation import checks, prompts
from experiments.scene_generation import schemas as S
from experiments.scene_generation import world as W
from experiments.scene_generation.blueprint import build_blueprint, build_figure, stand_and_scale
from experiments.scene_generation.body import body_figure
from experiments.scene_generation.config import SceneConfig
from experiments.scene_generation.environment import environment_from
from experiments.scene_generation.layout import solve
from experiments.scene_generation.llm import AgentError, AgentRunner, BudgetExceeded
from experiments.scene_generation.shell import build_shell
from experiments.scene_generation.tidy import tidy

PLAN_FORMAT = 7  # stored plans of another format are planned again
OBJECT_FORMAT = 3  # invalidate geometry built before size / placement validation
ENVIRONMENT_TARGETS = {"ground", "floor", "walls", "environment"}


class ArtifactStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.reused: list[str] = []

    def path(self, name: str) -> Path:
        return self.root / f"{name}.json"

    @staticmethod
    def digest(*inputs) -> str:
        return hashlib.sha256(json.dumps(inputs, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def load(self, name: str, digest: str):
        try:
            data = json.loads(self.path(name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if data.get("inputs") != digest:
            return None
        self.reused.append(name)
        return data["data"]

    def save(self, name: str, digest: str, data) -> None:
        path = self.path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"inputs": digest, "data": data}, indent=1), encoding="utf-8")
        tmp.replace(path)  # an interrupted run never leaves a half-written artifact

    def cached(self, name: str, inputs: list, make):
        digest = self.digest(*inputs)
        data = self.load(name, digest)
        if data is None:
            data = make()
            self.save(name, digest, data)
        return data

    def forget(self, object_id: str) -> None:
        path = self.path(f"objects/{object_id}")
        if not path.is_file():
            raise ValueError(f"no stored object '{object_id}'")
        path.unlink()


def _requirement_check(plan: dict, check_plan):
    """A check for a revised plan: what the user named and the hard relations of ``plan`` have to survive."""
    hard = {o["id"] for o in plan["objects"] if o["explicit"]}
    original_ids = {o["id"] for o in plan["objects"]}
    hard_relations = {(r["subject"], r["relation"], r["target"]) for r in plan["relations"] if r.get("hard", True)}

    def keeps_requirements(new: S.ScenePlan):
        check_plan(new)
        if lost := hard - {o.id for o in new.objects}:
            raise ValueError(f"objects named by the user were removed: {', '.join(sorted(lost))}")
        if added := {o.id for o in new.objects} - original_ids:
            raise ValueError(
                f"reviewer added unsupported objects: {', '.join(sorted(added))}; revise only the existing objects"
            )
        revised_hard_relations = {(r.subject, r.relation, r.target) for r in new.relations if r.hard}
        if changed := hard_relations - revised_hard_relations:
            descriptions = [f"{subject} {relation} {target}" for subject, relation, target in changed]
            raise ValueError(
                f"reviewer changed existing hard placement relations: {', '.join(descriptions)}; "
                "preserve them in the revised plan"
            )

    return keeps_requirements


def _check_buildable(parts: list, size, organic: bool, max_faces: int) -> None:
    """Raise with a message for the model if the parts do not make up the planned object."""
    triangles = sum(len(p.mesh.faces) for p in parts)
    if triangles > max_faces:
        raise ValueError(f"{triangles} triangles are too many: use fewer copies")
    whole = merge([p.mesh for p in parts])
    actual = whole.size()
    if np.any(actual < 1e-3):
        raise ValueError("the generated geometry is empty or degenerate")
    factors = np.asarray(size, float) / actual
    if not organic and (np.any(factors < 0.5) or np.any(factors > 2) or factors.max() / factors.min() > 2):
        corrections = _dimension_corrections(parts, whole, size, actual, factors)
        raise ValueError(
            f"generated dimensions {np.round(actual, 2).tolist()} m differ too much from planned "
            f"{list(size)} m; {'; '.join(corrections) or 'match the planned proportions'}; "
            "change the relevant parts or their arrangement, not the final object scale"
        )


def _dimension_corrections(parts: list, whole, size, actual, factors) -> list[str]:
    axes = ("width (x)", "depth (y)", "height (z)")
    corrections = []
    low, high = whole.bounds()
    centre = (low + high) / 2
    half_wanted = np.asarray(size, float) / 2
    for index, (axis, built_extent, wanted_extent, factor) in enumerate(zip(axes, actual, size, factors)):
        if factor > 2:
            corrections.append(
                f"add or extend parts along {axis} from {built_extent:.2f} m toward {wanted_extent:.2f} m"
            )
        elif factor < 0.5:
            outside = _parts_outside(parts, index, centre, half_wanted)
            detail = f" (parts outside the envelope: {', '.join(outside[:6])})" if outside else ""
            corrections.append(f"reduce {axis} from {built_extent:.2f} m toward {wanted_extent:.2f} m{detail}")
    return corrections


def _parts_outside(parts: list, index: int, centre, half_wanted) -> list[str]:
    outside = []
    for part in parts:
        part_low, part_high = part.mesh.bounds()
        if (
            part_low[index] - centre[index] < -half_wanted[index] - 1e-3
            or part_high[index] - centre[index] > half_wanted[index] + 1e-3
        ):
            outside.append(part.name)
    return outside


def _material_uses(plan, object_parts: dict) -> dict[str, set]:
    """material name -> what it is used by."""
    use: dict[str, set] = {}
    for object_id, variants in object_parts.items():
        for part in variants[0]:
            use.setdefault(part.material, set()).add(object_id)
    if plan.environment.setting != "studio":
        use.setdefault(plan.environment.ground, set()).add("ground of the scene")
    if plan.environment.wall_sides:
        use.setdefault(plan.environment.walls, set()).add("walls of the room")
    for o in plan.objects:
        if o.kind == "ground_strip":
            use.setdefault(o.id, set()).add(o.id)
    return use


def _make_see_through(found: dict, object_parts: dict) -> None:
    """What one can look through, whatever the model said."""
    for variants in object_parts.values():
        for part in variants[0]:
            if part.see_through:
                found[part.material] = replace(found[part.material], opacity=min(found[part.material].opacity, 0.35))


class Pipeline:
    def __init__(self, config: SceneConfig, out: Path, backend, vision_backend=None):
        self.cfg = config
        self.out = Path(out)
        self.store = ArtifactStore(self.out / "artifacts")
        self.agents = AgentRunner(backend, self.out / "logs" / "llm_calls.jsonl", config, vision_backend)
        self.notes: list[str] = []  # everything the user should know that is not an outright failure

    def note(self, text: str) -> None:
        if text not in self.notes:  # objects are assembled again from their artifacts after a review
            logger.warning(text)
            self.notes.append(text)

    def _geometry_log(self, record: dict) -> None:
        path = self.out / "logs" / "geometry.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")

    # ------------------------------------------------------------------ planning
    def plan(self, description: str) -> S.ScenePlan:
        limit = self.cfg.limits.max_objects

        def first():
            prompt = prompts.planner(description, limit)
            return self.agents.ask("planner", prompt, S.ScenePlan, check=self._check_plan).model_dump()

        current = self.store.cached("01_plan", [PLAN_FORMAT, description, limit], first)
        for round_no in range(1, self.cfg.rounds.plan_reviews + 1):

            def review(plan=current):
                return self._review_plan(description, plan, limit)

            current = self.store.cached(f"02_review_{round_no}", [PLAN_FORMAT, description, current], review)["plan"]
        return self._finish_plan(description, current)

    def _review_plan(self, description: str, plan: dict, limit: int) -> dict:
        """One reviewer round: the findings and the plan, revised if the reviewer did not approve."""
        try:
            verdict = self.agents.ask("reviewer", prompts.reviewer(description, plan), S.Review)
            result = {"review": verdict.model_dump(), "plan": plan}
            if verdict.findings and not verdict.approved:
                findings = [f.model_dump() for f in verdict.findings]
                revised = self.agents.ask(
                    "revise",
                    prompts.revise(description, plan, findings, limit),
                    S.ScenePlan,
                    check=_requirement_check(plan, self._check_plan),
                )
                result["plan"] = revised.model_dump()
            return result
        except AgentError as e:
            self.note(f"plan review skipped: {e}")
            return {"review": None, "plan": plan}

    def _finish_plan(self, description: str, current: dict) -> S.ScenePlan:
        """What the code decides about the reviewed plan: setting, walls and repairs."""
        plan = S.ScenePlan.model_validate(current)
        has_strips = any(o.kind == "ground_strip" for o in plan.objects)
        env = plan.environment
        env.setting, env.wall_sides = environment_from(description, self.cfg.environment, has_strips)
        if env.setting != "indoor":  # without a wall there is nothing to hang on
            plan.relations = [r for r in plan.relations if r.target not in ("left", "right", "back")]
        plan, notes = tidy(plan, description, self.cfg.shell_objects)
        for text in notes:
            self.note(text)
        return plan

    def _check_plan(self, plan: S.ScenePlan) -> None:
        ids = [o.id for o in plan.objects]
        if len(set(ids)) != len(ids):
            raise ValueError("object ids must be unique")
        if reserved := {"ground", "floor", "walls", "environment"} & set(ids):
            raise ValueError(f"do not list the environment as an object: {', '.join(reserved)}")
        if len(ids) > self.cfg.limits.max_objects:
            raise ValueError(f"at most {self.cfg.limits.max_objects} objects")
        for r in plan.relations:
            r.subject = S.slug(r.subject)
            if r.target not in ("left", "right", "back"):
                r.target = S.slug(r.target)
            if r.relation == "on_wall" and r.target not in ("left", "right", "back"):
                raise ValueError("on_wall target must be left, right or back")
            if r.subject not in ids:
                raise ValueError(f"relation subject '{r.subject}' is not an object id")
            if r.target not in ids and r.target not in ({"left", "right", "back"} | ENVIRONMENT_TARGETS):
                raise ValueError(f"relation target '{r.target}' is not an object id")
        related = {r.subject for r in plan.relations if r.relation != "facing"}
        if len(ids) > 1 and len(set(ids) - related) > 1:
            unplaced = sorted(set(ids) - related)
            raise ValueError(
                f"objects need placement relations so they are not laid out as unrelated scene anchors: "
                f"{', '.join(unplaced)}"
            )

    def art(self, description: str, plan: S.ScenePlan) -> S.ArtDirection:
        def make():
            try:
                return self.agents.ask("art", prompts.art(description, plan.model_dump()), S.ArtDirection).model_dump()
            except AgentError as e:
                self.note(f"art direction failed, using neutral defaults: {e}")
                return S.ArtDirection(style="neutral, moderately realistic").model_dump()

        return S.ArtDirection.model_validate(self.store.cached("03_art", [description, plan.model_dump()], make))

    # ------------------------------------------------------------------ objects
    def build_object(self, obj: S.ObjectPlan, art: S.ArtDirection, findings: list | None = None):
        """One model call describes the whole object; the positions of its parts are computed from that."""
        organic = obj.build == "organic"
        agent, schema, prompt, build = {
            "organic": ("body", S.Body, prompts.body, lambda answer, seed: build_figure(body_figure(answer), seed)),
            "assembled": ("blueprint", S.Blueprint, prompts.blueprint, build_blueprint),
            "shell": ("shell", S.Shell, prompts.shell, lambda answer, seed: build_shell(answer, obj.size, seed)),
        }[obj.build]
        name = f"objects/{obj.id}"

        def make():
            def buildable(answer):
                parts, _ = build(answer, self.cfg.seed)
                _check_buildable(parts, obj.size, organic, self.cfg.limits.max_faces_object)

            text = prompt(obj.model_dump(), art.style, self.cfg.quality, findings)
            return self.agents.ask(agent, text, schema, target=obj.id, check=buildable).model_dump()

        inputs = [OBJECT_FORMAT, obj.model_dump(), art.style, self.cfg.quality, self.cfg.seed]
        if findings:  # a requested correction replaces the stored answer, under the same inputs
            data = make()
            self.store.save(name, self.store.digest(*inputs), data)
        else:
            try:
                data = self.store.cached(name, inputs, make)
            except AgentError as e:
                if obj.build != "shell":
                    raise
                self.note(f"{obj.id}: no usable outline, building it from parts instead ({e})")
                return self.build_object(obj.model_copy(update={"build": "assembled"}), art, findings)
        parts, notes = build(schema.model_validate(data), self.cfg.seed)
        parts, proportion = stand_and_scale(parts, obj.size, uniform=organic)
        for text in [*notes, *([proportion] if proportion else [])]:
            self.note(f"{obj.id}: {text}")
        self._geometry_log({"object": obj.id, "method": agent, "answer": data,
                            "statistics": checks.object_statistics(parts)})  # fmt: skip
        return parts

    # ------------------------------------------------------------------ materials
    def materials(self, plan, art, object_parts: dict) -> dict[str, Material]:
        use = _material_uses(plan, object_parts)
        described = {o.id: f"{o.name}: {o.description}" for o in plan.objects}
        names = sorted(use)
        context = [{"material": n, "used_by": sorted(described.get(u, u) for u in use[n])} for n in names]

        def make():
            return self._ask_materials(names, context, art)

        data = self.store.cached("05_materials", [context, art.model_dump()], make)
        found = {n: Material(**data[n]) if n in data else Material(n) for n in names}
        _make_see_through(found, object_parts)
        return found

    def _ask_materials(self, names: list[str], context: list[dict], art) -> dict[str, dict]:
        found: dict[str, dict] = {}
        for start in range(0, len(names), 12):  # small batches fit the answer budget
            batch = names[start : start + 12]

            def complete(m: S.Materials, batch=batch):
                if missing := set(batch) - {x.name for x in m.materials}:
                    raise ValueError(f"materials missing: {', '.join(sorted(missing))}")

            prompt = prompts.materials(batch, context[start : start + 12], art.style, art.palette)
            try:
                answer = self.agents.ask("materials", prompt, S.Materials, check=complete)
                found.update({m.name: m.model_dump() for m in answer.materials if m.name in batch})
            except AgentError as e:
                self.note(f"materials {', '.join(batch)} are left grey: {e}")
        return found

    # ------------------------------------------------------------------ assembly
    def _assemble(self, plan, art, object_parts: dict, materials):
        """object_parts: id -> list of variants (parts)."""
        placed_plan = copy.deepcopy(plan)
        for o in placed_plan.objects:  # the layout works with the sizes that were actually built
            if o.id in object_parts:
                o.size = tuple(float(v) for v in merge([p.mesh for p in object_parts[o.id][0]]).size())
        missing = {o.id for o in plan.objects if o.kind == "solid" and o.id not in object_parts}
        placed_plan.objects = [o for o in placed_plan.objects if o.id not in missing]

        def height_at(instance, xy):
            variants = object_parts[instance.object_id]
            parts = variants[instance.variant % len(variants)]
            return W.support_height(W.instance_node(instance, "", parts), xy)

        if not placed_plan.objects:
            raise RuntimeError("no object could be built; see logs/llm_calls.jsonl")
        layout = solve(placed_plan, self.cfg.seed, self.cfg.limits.max_instances, height_at)
        nodes = W.environment_nodes(plan, layout, self.cfg.seed)
        for instance in layout.instances:
            variants = object_parts[instance.object_id]
            v = instance.variant % len(variants)
            nodes.append(W.instance_node(instance, f"{instance.object_id}@{v}", variants[v]))
        light = W.make_light(art, plan.environment.setting == "indoor")
        camera = W.frame_camera(plan, layout, nodes, self.cfg.render.width / self.cfg.render.height)
        return layout, nodes, camera, light

    # ------------------------------------------------------------------ run
    def run(self, description: str) -> dict:
        self._require_blender()
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "description.txt").write_text(description + "\n", encoding="utf-8")
        plan = self.plan(description)
        art = self.art(description, plan)
        object_parts, missing, stopped = self._build_objects(plan, art)
        try:
            materials = self.materials(plan, art, object_parts)
        except BudgetExceeded as e:
            stopped = str(e)
            self.note(f"materials are left grey: {e}")
            materials = {}
        scene_view = self._render_scene(plan, art, object_parts, materials)
        visual = None
        if self.agents.vision_backend is not None and self.cfg.rounds.visual and not stopped:
            visual, scene_view = self._visual_review(description, plan, art, object_parts, materials, scene_view)
        layout, nodes, camera, light, visibility = scene_view
        if self.cfg.render.object_previews:
            self._object_previews(object_parts, materials, light)
        statistics = W.write_outputs(
            self.out, nodes, materials, camera, light, self.cfg.seed, self.cfg.limits.max_faces_scene
        )
        blender = self._blender()
        self._write_scene(description, plan, art, materials, layout)
        quality = self._quality(plan, layout, missing, object_parts, statistics, visibility, visual, blender, stopped)
        (self.out / "quality_report.json").write_text(json.dumps(quality, indent=1), encoding="utf-8")
        return quality

    def _require_blender(self) -> None:
        if self.cfg.render.blender == "require" and find_blender() is None:  # fail before any model call
            raise RuntimeError(
                "a .blend was requested (render.blender=require) but Blender was not found: set BLENDER_PATH, "
                "or use a directory as --output and run the 'blender' command on it later"
            )

    def _build_objects(self, plan, art) -> tuple[dict, list[str], str | None]:
        """(parts per object, ids that could not be built, why the run stopped early)."""
        object_parts, missing = {}, []
        stopped = None
        for obj in plan.objects:
            if obj.kind != "solid":
                continue
            try:
                object_parts[obj.id] = [self.build_object(obj, art)]
            except AgentError as e:
                self.note(f"{obj.id}: not built ({e})")
                missing.append(obj.id)
            except BudgetExceeded as e:
                stopped = str(e)
                self.note(f"stopped while building '{obj.id}': {e}")
                break
        return object_parts, missing, stopped

    def _render_scene(self, plan, art, object_parts: dict, materials: dict) -> tuple:
        """(layout, nodes, camera, light, visibility) of the assembled and previewed scene."""
        layout, nodes, camera, light = self._assemble(plan, art, object_parts, materials)
        visibility = W.render_preview(
            self.out / "preview.png", nodes, materials, camera, light, self.cfg.render, self.cfg.seed
        )
        return layout, nodes, camera, light, visibility

    def _visual_review(
        self, description: str, plan, art, object_parts: dict, materials: dict, scene_view: tuple
    ) -> tuple[list, tuple]:
        """Rounds of looking at the preview and rebuilding what has findings (``object_parts`` is updated)."""
        visual = []
        for round_no in range(1, self.cfg.rounds.visual + 1):
            prompt = prompts.visual([o.name for o in plan.objects], description)
            try:
                review = self.agents.ask("vision", prompt, S.Review, images=[self.out / "preview.png"])
                shutil.copy(self.out / "preview.png", self.out / f"preview_before_visual_{round_no}.png")
                visual.append(review.model_dump())
                changed = self._rebuild_reviewed(plan, art, object_parts, review)
            except (AgentError, BudgetExceeded) as e:
                self.note(f"visual review stopped: {e}")
                break
            if not changed:
                break
            scene_view = self._render_scene(plan, art, object_parts, materials)
        return visual, scene_view

    def _rebuild_reviewed(self, plan, art, object_parts: dict, review) -> bool:
        changed = False
        for obj in plan.objects:
            mine = [f for f in review.findings if S.slug(f.target) in (obj.id, S.slug(obj.name))]
            if review.approved or not mine or obj.id not in object_parts:
                continue
            object_parts[obj.id] = [self.build_object(obj, art, [f.model_dump() for f in mine])]
            changed = True
        return changed

    def _write_scene(self, description: str, plan, art, materials: dict, layout) -> None:
        scene = {
            "description": description,
            "plan": plan.model_dump(),
            "art_direction": art.model_dump(),
            "config": asdict(self.cfg),
            "materials": {n: asdict(m) for n, m in materials.items()},
            "layout": {
                "extent": layout.extent,
                "instances": [
                    {
                        "id": i.id,
                        "object": i.object_id,
                        "position": np.round(i.position, 3).tolist(),
                        "yaw": round(float(i.yaw), 1),
                        "scale": np.round(i.scale, 3).tolist(),
                    }
                    for i in layout.instances
                ],
            },
        }
        (self.out / "scene.json").write_text(json.dumps(scene, indent=1), encoding="utf-8")

    def _object_previews(self, object_parts, materials, light) -> None:
        for object_id, variants in object_parts.items():
            node = W.Node(object_id, object_id, object_id, variants[0])
            whole = merge([p.mesh for p in variants[0]])
            low, high = whole.bounds()
            centre, radius = (low + high) / 2, float(np.linalg.norm(high - low)) / 2
            camera = W.Camera(tuple(centre + radius * np.array((-1.3, -2.6, 1.1))), tuple(centre), 40)
            settings = copy.copy(self.cfg.render)
            settings.width, settings.height = 480, 360
            W.render_preview(
                self.out / "previews" / f"{object_id}.png", [node], materials, camera, light, settings, self.cfg.seed
            )

    def _blender(self) -> dict:
        mode = self.cfg.render.blender
        if mode == "off":
            return {"status": "off"}
        if find_blender() is None:
            return {"status": "not found"}
        try:
            export_bundle(
                self.out / "bundle",
                self.out / "scene.blend",
                render=self.out / "preview_blender.png",
                engine=self.cfg.render.blender_engine,
                samples=self.cfg.render.blender_samples,
                size=(self.cfg.render.width, self.cfg.render.height),
                log=self.out / "logs" / "blender.log",
            )
        except RuntimeError as e:
            self.note(f"Blender export failed: {str(e)[:500]}")
            return {"status": "failed"}
        return {"status": "ok"}

    def _quality(self, plan, layout, missing, object_parts, statistics, visibility, visual, blender, stopped) -> dict:
        requested = {o.id: o.quantity for o in plan.objects if o.kind == "solid"}
        placed = {k: sum(i.object_id == k for i in layout.instances) for k in requested}
        hard = [r for r in layout.relations if r["hard"] and r["relation"] != "facing"]
        failed = [r for r in hard if r["satisfied"] is False]
        hidden = [i.id for i in layout.instances if visibility.get(i.id, 0) < 0.0005]  # less than 0.05 % of the image
        not_built = sorted(set(requested) - set(object_parts))
        floating = {}
        for k, variants in object_parts.items():
            size = merge([p.mesh for p in variants[0]]).size()
            if loose := checks.floating_parts(variants[0], max(0.03, 0.02 * float(size.max()))):
                floating[k] = loose
        geometry_errors = [f"{k}: parts float in the air: {', '.join(v[:6])}" for k, v in floating.items()]
        # one or two parts for a whole object is a placeholder, not a model of it
        primitive = [k for k, v in object_parts.items() if len(v[0]) < 2 and sum(len(p.mesh.faces) for p in v[0]) < 100]
        explicit_lost = [o.id for o in plan.objects if o.explicit and o.id in not_built]
        if explicit_lost or stopped and not object_parts:
            status = "failed"
        elif (
            geometry_errors
            or failed
            or not_built
            or primitive
            or stopped
            or any(placed[k] < requested[k] for k in requested)
        ):
            status = "partial"
        else:
            status = "passed"
        return {
            "status": status,
            "status_meaning": "passed = every measured check below holds; it does not say that the scene looks good",
            "measured": {
                "objects_requested": requested,
                "instances_placed": placed,
                "objects_not_built": not_built,
                "objects_without_valid_answer": missing,
                "placeholder_like_objects": primitive,
                "geometry_errors": geometry_errors,
                "hard_relations": {"total": len(hard), "violated": failed},
                "relations": layout.relations,
                "instances_hardly_visible": hidden,
                "visible_fraction": visibility,
                **statistics,
            },
            "model_judgement": {
                "note": "opinions of the model, not measurements",
                "visual_review": visual,
            },
            "recognizability": "model-reviewed from renders"
            if visual is not None
            else "not evaluated (no vision model)",
            "blender": blender,
            "stopped": stopped,
            "notes": self.notes + layout.warnings,
            "model_calls": self.agents.calls,
            "reused_artifacts": sorted(set(self.store.reused)),
        }
