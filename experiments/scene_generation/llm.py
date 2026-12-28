"""One logged, validated, retried model call; every agent goes through ``AgentRunner.ask``."""

import json
import time
from pathlib import Path
from typing import Any

from components.llm.text import extract_json
from components.utils.logger import logger
from pydantic import BaseModel, ValidationError

SYSTEM_PROMPT = (
    "You design 3D scenes as data. Reply with exactly one JSON object and nothing else. "
    "Lengths are meters, angles degrees, Z is up. Object frame: origin at the centre of the base, front faces -Y, "
    "the long axis is X. Write compact JSON without indentation."
)

_GRAMMAR_SIZE_BOUNDS = {"minLength", "maxLength", "maxItems"}  # large upper bounds are what crashes


def _grammar_schema(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _grammar_schema(item)
            for key, item in value.items()
            if key not in _GRAMMAR_SIZE_BOUNDS and not (key == "minItems" and item > 8)
        }
    if isinstance(value, list):
        return [_grammar_schema(item) for item in value]
    return value


class AgentError(RuntimeError):
    """No valid answer within the retry limit."""


class BudgetExceeded(RuntimeError):
    """The run used up its model calls or its time."""


class ScriptedBackend:
    """Replays answers from a JSON file ``{key: answer | [answers]}``; for tests and for debugging the pipeline.

    Keys are ``agent`` or ``agent:target``. A list is consumed one answer per call, the last one repeats.
    """

    def __init__(self, replies: dict):
        self.replies = {k: list(v) if isinstance(v, list) else [v] for k, v in replies.items()}
        self.key = ""
        self.last_finish_reason = "stop"
        self.calls: list[str] = []

    @classmethod
    def from_file(cls, path: str | Path) -> "ScriptedBackend":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def generate(self, prompt: str, **_) -> str:
        self.calls.append(self.key)
        queue = self.replies.get(self.key) or self.replies.get(self.key.split(":")[0])
        if queue is None:
            raise RuntimeError(f"no scripted reply for '{self.key}'")
        answer = queue.pop(0) if len(queue) > 1 else queue[0]
        return answer if isinstance(answer, str) else json.dumps(answer)


class AgentRunner:
    def __init__(self, backend, log_path: Path, config, vision_backend=None):
        self.backend = backend
        self.vision_backend = vision_backend
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.calls = 0
        self.deadline = time.monotonic() + config.limits.max_seconds

    def _log(self, record: dict) -> None:
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")

    def ask[T: BaseModel](
        self,
        agent: str,
        prompt: str,
        schema: type[T],
        *,
        target: str = "",
        check=None,
        images: list[Path] | None = None,
        temperature: float | None = None,
    ) -> T:
        """``check(parsed)`` may raise ValueError to reject a well-formed answer; the reason goes into the retry."""
        backend = self.vision_backend if images else self.backend
        key = f"{agent}:{target}" if target else agent
        base_temperature = self.config.llm.temperature if temperature is None else temperature
        feedback, error = "", ""
        for attempt in range(self.config.rounds.retries + 1):
            if self.calls >= self.config.limits.max_llm_calls:
                raise BudgetExceeded(f"limit of {self.config.limits.max_llm_calls} model calls reached")
            if time.monotonic() > self.deadline:
                raise BudgetExceeded(f"time limit of {self.config.limits.max_seconds:.0f}s reached")
            self.calls += 1
            if hasattr(backend, "key"):
                backend.key = key
            record = {
                "agent": agent,
                "target": target,
                "attempt": attempt,
                "system": SYSTEM_PROMPT,
                "prompt": prompt + feedback,
                "images": [str(i) for i in images or []],
            }
            started = time.monotonic()
            raw = ""
            try:
                extra = {"images": images} if images else {}
                raw = backend.generate(
                    prompt + feedback,
                    system=SYSTEM_PROMPT,
                    max_tokens=self.config.llm.max_tokens,
                    temperature=min(base_temperature + 0.15 * attempt, 1.0),
                    seed=self.config.seed + attempt,
                    repeat_penalty=self.config.llm.repeat_penalty,
                    stop_after_code=False,
                    # Large repeated bounds can crash llama.cpp's native grammar sampler; Pydantic still checks them.
                    response_format={"type": "json_object", "schema": _grammar_schema(schema.model_json_schema())},
                    timeout=self.config.llm.timeout,
                    **extra,
                )
                record["finish"] = getattr(backend, "last_finish_reason", None)
                parsed = schema.model_validate(json.loads(extract_json(raw)))
                if check is not None:
                    check(parsed)
            except ValidationError as e:
                error = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()[:6])
            except (ValueError, RuntimeError) as e:
                error = str(e)
            else:
                record.update(raw=raw, parsed=parsed.model_dump(), ok=True, seconds=time.monotonic() - started)
                self._log(record)
                return parsed
            record.update(raw=raw, parsed=None, ok=False, error=error, seconds=time.monotonic() - started)
            self._log(record)
            logger.warning("%s: invalid answer (attempt %d): %s", key, attempt + 1, error[:300])
            feedback = f"\n\nYour previous answer was rejected: {error[:600]}\nReturn a corrected JSON object."
        raise AgentError(f"{key}: no valid answer after {self.config.rounds.retries + 1} attempts: {error}")
