"""The staged pipeline. Each stage stores its result with a hash of its inputs, so a run can be resumed, and a
single object or component can be rebuilt by deleting its artifact."""

import copy
import hashlib
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
from components.geometry.blender import export_bundle, find_blender
from components.geometry.materials import Material
from components.geometry.mesh import merge
from components.utils.logger import logger
from experiments.scene_generation import checks, prompts
from experiments.scene_generation import schemas as S
from experiments.scene_generation import world as W
from experiments.scene_generation.config import SceneConfig
from experiments.scene_generation.layout import solve
from experiments.scene_generation.llm import AgentError, AgentRunner, BudgetExceeded
from experiments.scene_generation.recipe import BuiltPart, assemble_components, build_recipe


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

    def forget(self, target: str) -> None:
        """``object_id`` or ``object_id/component``."""
        obj, _, component = target.partition("/")
        folder = self.root / "objects" / obj
        if not component:
            if not folder.exists():
                raise ValueError(f"no stored object '{obj}'")
            shutil.rmtree(folder)
            return
        hits = list(folder.glob(f"components/{component}.json")) + list(folder.glob(f"components/*.{component}.json"))
        if not hits:
            raise ValueError(f"no stored component '{target}'")
        for hit in hits:
            hit.unlink()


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

        current = self.store.cached("01_plan", [description, limit], first)
        for round_no in range(1, self.cfg.rounds.plan_reviews + 1):

            def review(plan=current):
                try:
                    verdict = self.agents.ask("reviewer", prompts.reviewer(description, plan), S.Review)
                    result = {"review": verdict.model_dump(), "plan": plan}
                    if verdict.findings and not verdict.approved:
                        findings = [f.model_dump() for f in verdict.findings]
                        hard = {o["id"] for o in plan["objects"] if o["explicit"]}

                        def keeps_requirements(new: S.ScenePlan):
                            self._check_plan(new)
                            if lost := hard - {o.id for o in new.objects}:
                                raise ValueError(f"objects named by the user were removed: {', '.join(sorted(lost))}")

                        revised = self.agents.ask(
                            "revise",
                            prompts.revise(description, plan, findings, limit),
                            S.ScenePlan,
                            check=keeps_requirements,
                        )
                        result["plan"] = revised.model_dump()
                    return result
                except AgentError as e:
                    self.note(f"plan review skipped: {e}")
                    return {"review": None, "plan": plan}

            current = self.store.cached(f"02_review_{round_no}", [description, current], review)["plan"]
        return S.ScenePlan.model_validate(current)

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
            if r.subject not in ids:
                raise ValueError(f"relation subject '{r.subject}' is not an object id")
            if r.target not in ids and r.target not in ("left", "right", "back"):
                raise ValueError(f"relation target '{r.target}' is not an object id")

    def art(self, description: str, plan: S.ScenePlan) -> S.ArtDirection:
        def make():
            try:
                return self.agents.ask("art", prompts.art(description, plan.model_dump()), S.ArtDirection).model_dump()
            except AgentError as e:
                self.note(f"art direction failed, using neutral defaults: {e}")
                return S.ArtDirection(style="neutral, moderately realistic").model_dump()

        return S.ArtDirection.model_validate(self.store.cached("03_art", [description, plan.model_dump()], make))

    # ------------------------------------------------------------------ objects
    def build_object(self, obj: S.ObjectPlan, art: S.ArtDirection) -> tuple[list[S.Component], dict, list[BuiltPart]]:
        """Recursive decomposition and construction. Returns the top components, a report and the parts."""
        report = {"components": [], "missing": [], "count": 0}
        root = {"name": obj.name, "description": obj.description, "size": list(obj.size)}
        components, built = self._decompose(obj, art, root, "", 1, report)
        parts = assemble_components(components, built) if components else []
        return components, report, parts

    def _decompose(self, obj, art, node: dict, path: str, depth: int, report: dict):
        key = f"objects/{obj.id}/architecture" + (f".{path}" if path else "")
        target = f"{obj.id}/{path}".rstrip("/")
        limits = self.cfg.limits
        can_nest = self.cfg.quality >= 2 and depth < limits.max_depth

        def make():
            prompt = prompts.architect(obj.model_dump(), art.style, node["size"], path or "the whole object", can_nest)

            def unique(a: S.Architecture):
                names = [c.name for c in a.components]
                if len(set(names)) != len(names):
                    raise ValueError("component names must be unique")

            return self.agents.ask("architect", prompt, S.Architecture, target=target, check=unique).model_dump()

        inputs = [obj.model_dump(), node, art.style, can_nest]
        architecture = S.Architecture.model_validate(self.store.cached(key, inputs, make))
        components, built = [], {}
        for component in architecture.components:
            if report["count"] >= limits.max_components:
                self.note(f"{obj.id}: component limit reached, '{component.name}' and later ones are left out")
                report["missing"].append(f"{path}.{component.name}".lstrip("."))
                continue
            sub = f"{path}.{component.name}".lstrip(".")
            parts = []
            try:
                if component.decompose and can_nest:
                    children, child_built = self._decompose(obj, art, component.model_dump(), sub, depth + 1, report)
                    parts = assemble_components(children, child_built)
                else:
                    report["count"] += 1
                    parts = self._component(obj, art, component, sub, report)
            except AgentError as e:
                self.note(f"{obj.id}/{sub}: not built ({e})")
            if parts:
                components.append(component)
                built[component.name] = parts
            else:
                report["missing"].append(sub)  # never replaced by a placeholder shape
        return components, built

    def _build(self, recipe: S.Recipe, component: S.Component):
        parts = build_recipe(recipe, self.cfg.seed, self.cfg.limits.max_faces_component)
        findings = checks.check_component(parts, component.size, self.cfg.limits.max_faces_component)
        return parts, findings

    @staticmethod
    def _score(findings) -> tuple[int, int]:
        n = len(checks.errors(findings))
        return n, len(findings) - n

    def _component(self, obj, art, component: S.Component, sub: str, report: dict) -> list[BuiltPart]:
        target = f"{obj.id}/{sub}"
        key = f"objects/{obj.id}/components/{sub}"
        inputs = [obj.model_dump(), component.model_dump(), art.style, self.cfg.quality, self.cfg.seed]

        def make():
            prompt = prompts.geometry(obj.model_dump(), component.model_dump(), art.style, self.cfg.quality)
            recipe = self.agents.ask(
                "geometry",
                prompt,
                S.Recipe,
                target=target,
                check=lambda r: build_recipe(r, self.cfg.seed, self.cfg.limits.max_faces_component),
            )
            _, findings = self._build(recipe, component)
            history, seen = [], set()
            for _ in range(self.cfg.rounds.repairs):
                if not findings or (self.cfg.quality == 1 and not checks.errors(findings)):
                    break
                signature = tuple(sorted(f["code"] + f.get("axis", "") for f in findings))
                if signature in seen:  # the same failure again: stop instead of looping
                    break
                seen.add(signature)
                fixed = self._repair(obj, component, recipe, findings, history, target)
                if fixed is None:
                    break
                new_findings = self._build(fixed, component)[1]
                improved = self._score(new_findings) < self._score(findings)
                history.append({"problems": [f["message"] for f in findings], "improved": improved})
                if improved:
                    recipe, findings = fixed, new_findings
            return {"recipe": recipe.model_dump(), "findings": findings, "repairs": history}

        data = self.store.cached(key, inputs, make)
        parts, findings = self._build(S.Recipe.model_validate(data["recipe"]), component)
        scaled = None
        if any(f["code"] == "dimensions" for f in findings):  # last resort, deterministic and reported
            scaled = checks.fit_scale(merge([p.mesh for p in parts]).size(), component.size)
        if scaled is not None:
            for p in parts:
                p.mesh = p.mesh.transformed(scale=scaled)
            findings = checks.check_component(parts, component.size, self.cfg.limits.max_faces_component)
            self.note(f"{target}: rescaled by {np.round(scaled, 2).tolist()} to its planned size")
        entry = {
            "component": sub,
            "parts": [p.name for p in parts],
            "findings": findings,
            "repairs": len(data["repairs"]),
            "rescaled": None if scaled is None else np.round(scaled, 3).tolist(),
        }
        report["components"].append(entry)
        self._geometry_log(
            {"object": obj.id, **entry, "recipe": data["recipe"], "statistics": checks.object_statistics(parts)}
        )
        return parts

    def _repair(self, obj, component, recipe: S.Recipe, findings, history, target) -> S.Recipe | None:
        def apply(patch: S.Patch) -> S.Recipe:
            parts = {p.name: p for p in recipe.parts}
            for edit in patch.edits:
                if edit.action == "remove":
                    if parts.pop(edit.name, None) is None:
                        raise ValueError(f"there is no part '{edit.name}' to remove")
                elif edit.part is None:
                    raise ValueError(f"{edit.action} needs the complete part")
                elif edit.action == "replace" and edit.name not in parts:
                    raise ValueError(f"there is no part '{edit.name}' to replace")
                else:
                    parts[edit.name] = edit.part
            return S.Recipe(parts=list(parts.values()))

        try:
            prompt = prompts.repair(obj.model_dump(), component.model_dump(), recipe.model_dump(), findings, history)
            patch = self.agents.ask(
                "repair",
                prompt,
                S.Patch,
                target=target,
                check=lambda p: build_recipe(apply(p), self.cfg.seed, self.cfg.limits.max_faces_component),
            )
            return apply(patch)
        except AgentError as e:
            self.note(f"{target}: repair failed ({e})")
            return None

    def _apply_findings(self, obj, art, findings: list[S.Finding], source: str) -> bool:
        """Targeted patches for review findings. A patch is kept unless it makes the measured checks worse.

        Stored as the component's new recipe, so the improvement survives a resume."""
        changed = False
        folder = self.store.root / "objects" / obj.id
        architectures = [json.loads(p.read_text())["data"] for p in folder.glob("architecture*.json")]
        components = {c["name"]: c for a in architectures for c in a["components"]}
        for finding in findings:
            name = S.slug(finding.target.split(".")[-1])
            files = [p for p in folder.glob("components/*.json") if p.stem.split(".")[-1] == name]
            if not files or name not in components:
                continue
            stored = json.loads(files[0].read_text())
            component = S.Component.model_validate(components[name])
            recipe = S.Recipe.model_validate(stored["data"]["recipe"])
            _, before = self._build(recipe, component)
            problem = [{"code": source, "severity": "error", "message": f"{finding.problem}. {finding.correction}"}]
            fixed = self._repair(obj, component, recipe, problem, [], f"{obj.id}/{files[0].stem}")
            if fixed is None:
                continue
            _, after = self._build(fixed, component)
            if self._score(after) <= self._score(before):
                stored["data"]["recipe"] = fixed.model_dump()
                stored["data"]["findings"] = after
                self.store.save(f"objects/{obj.id}/components/{files[0].stem}", stored["inputs"], stored["data"])
                changed = True
        return changed

    def critique_object(self, obj, art) -> None:
        """Text-only review of the construction data (nothing is seen)."""
        for round_no in range(1, self.cfg.rounds.critiques + 1):
            folder = self.store.root / "objects" / obj.id
            recipes = {
                p.stem: json.loads(p.read_text())["data"]["recipe"] for p in sorted(folder.glob("components/*.json"))
            }
            if not recipes:
                return
            digest = self.store.digest(obj.model_dump(), round_no)
            name = f"objects/{obj.id}/critique_{round_no}"
            if self.store.load(name, digest) is not None:  # applied in an earlier run
                continue
            summary = [
                {
                    "component": stem,
                    "parts": [
                        {
                            k: v
                            for k, v in part.items()
                            if k in ("name", "shape", "size", "radius", "height", "position")
                        }
                        for part in recipe["parts"]
                    ],
                }
                for stem, recipe in recipes.items()
            ]
            try:
                review = self.agents.ask("critic", prompts.critique(obj.model_dump(), summary), S.Review, target=obj.id)
            except AgentError as e:
                self.note(f"{obj.id}: critique skipped ({e})")
                return
            changed = False
            if review.findings and not review.approved:
                changed = self._apply_findings(obj, art, review.findings, "text_review")
            self.store.save(name, digest, {**review.model_dump(), "changed": changed})
            if not changed:
                return

    # ------------------------------------------------------------------ materials
    def materials(self, plan, art, object_parts: dict) -> dict[str, Material]:
        use: dict[str, set] = {}
        for object_id, variants in object_parts.items():
            for part in variants[0]:
                use.setdefault(part.material, set()).add(object_id)
        use.setdefault(plan.environment.ground, set()).add("ground of the scene")
        if plan.environment.setting == "indoor":
            use.setdefault(plan.environment.walls, set()).add("walls of the room")
        described = {o.id: f"{o.name}: {o.description}" for o in plan.objects}
        for o in plan.objects:
            if o.kind == "ground_strip":
                use.setdefault(o.id, set()).add(o.id)
        names = sorted(use)
        context = [{"material": n, "used_by": sorted(described.get(u, u) for u in use[n])} for n in names]

        def make():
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

        data = self.store.cached("05_materials", [context, art.model_dump()], make)
        return {n: Material(**data[n]) if n in data else Material(n) for n in names}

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

    def _variants(self, obj, components, parts) -> list[list[BuiltPart]]:
        """Seeded variations of repeated objects from the same recipes (no model calls)."""
        variants = [parts]
        for k in range(1, min(obj.quantity, self.cfg.limits.max_variants)):
            seed = self.cfg.seed + 1000 * k
            folder = self.store.root / "objects" / obj.id

            def rebuild(children, path, k=k, seed=seed, folder=folder):
                built = {}
                for c in children:
                    sub = f"{path}.{c.name}".lstrip(".")
                    recipe_file = folder / "components" / f"{sub}.json"
                    nested = folder / f"architecture.{sub}.json"
                    if recipe_file.exists():
                        recipe = S.Recipe.model_validate(json.loads(recipe_file.read_text())["data"]["recipe"])
                        built[c.name] = build_recipe(recipe, seed, self.cfg.limits.max_faces_component)
                        whole = merge([p.mesh for p in built[c.name]])
                        findings = checks.check_component(built[c.name], c.size, self.cfg.limits.max_faces_component)
                        if any(f["code"] == "dimensions" for f in findings):
                            scale = checks.fit_scale(whole.size(), c.size)
                            if scale is not None:
                                for p in built[c.name]:
                                    p.mesh = p.mesh.transformed(scale=scale)
                    elif nested.exists():
                        a = S.Architecture.model_validate(json.loads(nested.read_text())["data"])
                        built[c.name] = assemble_components(a.components, rebuild(a.components, sub))
                return built

            variants.append(assemble_components(components, rebuild(components, "")))
        return variants

    # ------------------------------------------------------------------ run
    def run(self, description: str) -> dict:
        if self.cfg.render.blender == "require" and find_blender() is None:  # fail before any model call
            raise RuntimeError(
                "a .blend was requested (render.blender=require) but Blender was not found: set BLENDER_PATH, "
                "or use a directory as --output and run the 'blender' command on it later"
            )
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "description.txt").write_text(description + "\n", encoding="utf-8")
        plan = self.plan(description)
        art = self.art(description, plan)
        object_parts, reports, components_of = {}, {}, {}
        stopped = None
        for obj in plan.objects:
            if obj.kind != "solid":
                continue
            try:
                components, report, parts = self.build_object(obj, art)
            except AgentError as e:
                self.note(f"{obj.id}: not built ({e})")
                reports[obj.id] = {"components": [], "missing": ["everything"]}
                continue
            except BudgetExceeded as e:
                stopped = str(e)
                self.note(f"stopped while building '{obj.id}': {e}")
                break
            if parts and self.cfg.quality >= 2:
                try:
                    self.critique_object(obj, art)
                    components, report, parts = self.build_object(obj, art)  # from the stored artifacts
                except (AgentError, BudgetExceeded) as e:  # the object as built so far is kept
                    stopped = str(e) if isinstance(e, BudgetExceeded) else stopped
                    self.note(f"{obj.id}: review not finished ({e})")
            reports[obj.id] = report
            if parts:
                object_parts[obj.id] = self._variants(obj, components, parts)
                components_of[obj.id] = components
            if stopped:
                break
        try:
            materials = self.materials(plan, art, object_parts)
        except BudgetExceeded as e:
            stopped = str(e)
            self.note(f"materials are left grey: {e}")
            materials = {}
        layout, nodes, camera, light = self._assemble(plan, art, object_parts, materials)
        visibility = W.render_preview(
            self.out / "preview.png", nodes, materials, camera, light, self.cfg.render, self.cfg.seed
        )
        visual = None
        if self.agents.vision_backend is not None and self.cfg.rounds.visual and not stopped:
            visual = []
            for round_no in range(1, self.cfg.rounds.visual + 1):
                prompt = prompts.visual([o.name for o in plan.objects], description)
                try:
                    review = self.agents.ask("vision", prompt, S.Review, images=[self.out / "preview.png"])
                    shutil.copy(self.out / "preview.png", self.out / f"preview_before_visual_{round_no}.png")
                    visual.append(review.model_dump())
                    changed = False
                    for obj in plan.objects:
                        mine = [f for f in review.findings if S.slug(f.target) in (obj.id, S.slug(obj.name))]
                        if review.approved or not mine or obj.id not in object_parts:
                            continue
                        changed |= self._visual_fix(obj, art, mine, object_parts, components_of)
                except (AgentError, BudgetExceeded) as e:
                    self.note(f"visual review stopped: {e}")
                    break
                if not changed:
                    break
                layout, nodes, camera, light = self._assemble(plan, art, object_parts, materials)
                visibility = W.render_preview(
                    self.out / "preview.png", nodes, materials, camera, light, self.cfg.render, self.cfg.seed
                )
        if self.cfg.render.object_previews:
            self._object_previews(object_parts, materials, light)
        statistics = W.write_outputs(
            self.out, nodes, materials, camera, light, self.cfg.seed, self.cfg.limits.max_faces_scene
        )
        blender = self._blender()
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
        quality = self._quality(plan, layout, reports, object_parts, statistics, visibility, visual, blender, stopped)
        (self.out / "quality_report.json").write_text(json.dumps(quality, indent=1), encoding="utf-8")
        return quality

    def _visual_fix(self, obj, art, findings, object_parts, components_of) -> bool:
        """The reviewer names objects; the repair works on components: each finding goes to the largest ones."""
        components = sorted(components_of[obj.id], key=lambda c: -float(np.prod(np.abs(c.size))))
        targeted = [
            S.Finding(target=c.name, problem=f.problem, correction=f.correction)
            for f in findings
            for c in components[:1]
        ]
        if not self._apply_findings(obj, art, targeted[:2], "visual_review"):
            return False
        components, _, parts = self.build_object(obj, art)
        object_parts[obj.id] = self._variants(obj, components, parts)
        components_of[obj.id] = components
        return True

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

    def _quality(self, plan, layout, reports, object_parts, statistics, visibility, visual, blender, stopped) -> dict:
        requested = {o.id: o.quantity for o in plan.objects if o.kind == "solid"}
        placed = {k: sum(i.object_id == k for i in layout.instances) for k in requested}
        missing = {k: r["missing"] for k, r in reports.items() if r["missing"]}
        geometry_errors = [
            f"{k}/{c['component']}: {f['message']}"
            for k, r in reports.items()
            for c in r["components"]
            for f in checks.errors(c["findings"])
        ]
        hard = [r for r in layout.relations if r["hard"] and r["relation"] != "facing"]
        failed = [r for r in hard if r["satisfied"] is False]
        hidden = [i.id for i in layout.instances if visibility.get(i.id, 0) < 0.0005]  # less than 0.05 % of the image
        not_built = sorted(set(requested) - set(object_parts))
        floating = {}
        for k, variants in object_parts.items():
            size = merge([p.mesh for p in variants[0]]).size()
            if loose := checks.floating_parts(variants[0], max(0.03, 0.02 * float(size.max()))):
                floating[k] = loose
        geometry_errors += [f"{k}: parts float in the air: {', '.join(v[:6])}" for k, v in floating.items()]
        # one or two parts for a whole object is a placeholder, not a model of it
        primitive = [k for k, v in object_parts.items() if len(v[0]) < 3 and sum(len(p.mesh.faces) for p in v[0]) < 100]
        explicit_lost = [o.id for o in plan.objects if o.explicit and o.id in not_built]
        if explicit_lost or stopped and not object_parts:
            status = "failed"
        elif (
            missing
            or geometry_errors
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
                "missing_components": missing,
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
