"""The persistent task tree."""

import time
from dataclasses import asdict, dataclass, field

PENDING, READY, RUNNING, BLOCKED = "PENDING", "READY", "RUNNING", "BLOCKED"
FAILED, COMPLETED, CANCELLED = "FAILED", "COMPLETED", "CANCELLED"

TRANSITIONS = {
    PENDING: {READY, RUNNING, BLOCKED, CANCELLED, FAILED},
    READY: {RUNNING, PENDING, BLOCKED, CANCELLED, FAILED},
    RUNNING: {READY, BLOCKED, FAILED, COMPLETED, CANCELLED},
    BLOCKED: {READY, PENDING, FAILED, CANCELLED},
    FAILED: {READY, CANCELLED},  # a retry
    COMPLETED: set(),
    CANCELLED: set(),
}


class TaskError(Exception):
    pass


@dataclass
class Task:
    id: str
    goal: str
    mode: str
    parent: str | None = None
    description: str = ""
    status: str = PENDING
    priority: int = 0
    dependencies: list[str] = field(default_factory=list)
    acceptance_criteria: list[str] = field(default_factory=list)
    relevant_files: list[str] = field(default_factory=list)
    observations: list[str] = field(default_factory=list)
    hypotheses: list[str] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)
    verification: list[dict] = field(default_factory=list)
    retries: int = 0
    error: str = ""
    history: list[dict] = field(default_factory=list)
    created: float = field(default_factory=time.time)
    updated: float = field(default_factory=time.time)


class TaskManager:
    def __init__(
        self,
        tasks: list[dict] | None = None,
        max_depth: int = 3,
        max_subtasks: int = 10,
    ):
        self.tasks: dict[str, Task] = {t["id"]: Task(**t) for t in tasks or []}
        self.max_depth = max_depth
        self.max_subtasks = max_subtasks

    def dump(self) -> list[dict]:
        return [asdict(t) for t in self.tasks.values()]

    def get(self, task_id: str) -> Task:
        if task_id not in self.tasks:
            raise TaskError(f"unknown task {task_id}")
        return self.tasks[task_id]

    def depth(self, task_id: str) -> int:
        level, task = 1, self.get(task_id)
        while task.parent:
            level, task = level + 1, self.get(task.parent)
        return level

    def children(self, task_id: str) -> list[Task]:
        return [t for t in self.tasks.values() if t.parent == task_id]

    def create(self, goal: str, mode: str, parent: str | None = None, **values) -> Task:
        if not goal.strip():
            raise TaskError("a task needs a goal")
        if parent:
            if self.depth(parent) >= self.max_depth:
                raise TaskError(f"maximum task depth {self.max_depth} reached")
            if sum(1 for t in self.tasks.values() if t.parent) >= self.max_subtasks:
                raise TaskError(f"maximum number of subtasks {self.max_subtasks} reached")
            wanted = " ".join(goal.lower().split())
            if any(" ".join(t.goal.lower().split()) == wanted for t in self.tasks.values()):
                raise TaskError("a task with this goal already exists")
        task = Task(
            id=f"task-{len(self.tasks) + 1:03d}",
            goal=goal.strip(),
            mode=mode,
            parent=parent,
        )
        for name, value in values.items():
            setattr(task, name, value)
        dependencies, task.dependencies = task.dependencies, []
        self.tasks[task.id] = task
        try:
            for other in dependencies:
                self.add_dependency(task.id, other)
        except TaskError:
            del self.tasks[task.id]
            raise
        return task

    def add_dependency(self, task_id: str, other: str) -> None:
        task = self.get(task_id)
        self.get(other)
        # a parent waits for its children anyway: depending on an ancestor or on a task that waits for us is a cycle
        seen, todo = set(), [other]
        while todo:
            current = todo.pop()
            if current == task_id:
                raise TaskError("dependency cycle")
            if current not in seen:
                seen.add(current)
                todo += self.get(current).dependencies + [c.id for c in self.children(current)]
        parent = task.parent
        while parent:
            if parent == other:
                raise TaskError("dependency cycle: a subtask cannot depend on its parent")
            parent = self.get(parent).parent
        if other not in task.dependencies:
            task.dependencies.append(other)

    def update(
        self,
        task_id: str,
        status: str,
        reason: str = "",
        evidence: list[dict] | None = None,
    ) -> Task:
        task = self.get(task_id)
        if status == task.status:
            return task
        self._check_transition(task, status, evidence)
        if status == COMPLETED:
            task.verification = evidence
        task.history.append({"from": task.status, "to": status, "reason": reason, "time": time.time()})
        task.status, task.updated = status, time.time()
        self._propagate(task, status, reason)
        return task

    def _check_transition(self, task: Task, status: str, evidence: list[dict] | None) -> None:
        if status not in TRANSITIONS:
            raise TaskError(f"unknown status {status}")
        if status not in TRANSITIONS[task.status]:
            raise TaskError(f"cannot change {task.status} to {status}")
        if status == COMPLETED:
            if not evidence or not all(e.get("ok") for e in evidence):
                raise TaskError("completion needs passing verification evidence of this task")
            if any(c.status not in (COMPLETED, CANCELLED) for c in self.children(task.id)):
                raise TaskError("subtasks are still open")

    def _propagate(self, task: Task, status: str, reason: str) -> None:
        """What a new status means for the task itself and for others."""
        if status == FAILED:
            task.error = reason
            task.retries += 1
        if status == CANCELLED:
            for child in self.children(task.id):
                if child.status not in (COMPLETED, CANCELLED):
                    self.update(child.id, CANCELLED, "parent cancelled")
        if status == COMPLETED:  # tasks that waited only for this one can start
            for other in self.tasks.values():
                if other.status == PENDING and other.dependencies and all(
                        self.get(d).status == COMPLETED for d in other.dependencies):  # fmt: skip
                    self.update(other.id, READY, "dependencies completed")

    def next_ready(self) -> Task | None:
        """The open task to work on: dependencies done, no open children; priority, then age."""
        ready = [
            t
            for t in self.tasks.values()
            if t.status in (PENDING, READY, RUNNING)
            and all(self.get(d).status == COMPLETED for d in t.dependencies)
            and all(c.status in (COMPLETED, CANCELLED, FAILED) for c in self.children(t.id))
        ]
        return min(ready, key=lambda t: (t.status != RUNNING, -t.priority, t.id), default=None)

    def resume(self) -> None:
        """Tasks that were running when the process died are ready again."""
        for task in self.tasks.values():
            if task.status == RUNNING:
                self.update(task.id, READY, "resumed after interruption")
