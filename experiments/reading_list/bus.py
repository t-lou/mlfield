"""Message passing between autonomous agents.

Agents share no state and never call each other: they send messages. The runtime only delivers them. It has no
script of the work; the run ends when nothing is in flight and no agent wants to start anything else.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

USER = "user"


@dataclass
class Message:
    sender: str
    to: str
    kind: str
    body: dict = field(default_factory=dict)


class Agent:
    """``on_<kind>(message)`` handles a message; ``on_idle()`` is the chance to act on the agent's own goal."""

    name = "agent"

    def __init__(self):
        self.outbox: list[Message] = []
        self.runtime: Runtime | None = None

    def send(self, to: str, kind: str, /, **body) -> None:
        self.outbox.append(Message(self.name, to, kind, body))

    def note(self, text: str) -> None:
        """A decision, for the report and the console."""
        self.runtime.note(self.name, text)

    def handle(self, message: Message) -> None:
        handler = getattr(self, f"on_{message.kind}", None)
        if handler is None:
            raise ValueError(f"{self.name} cannot handle '{message.kind}' from {message.sender}")
        handler(message)

    def on_idle(self) -> None:
        pass


class Runtime:
    def __init__(self, agents: list[Agent], max_messages: int = 400, trace: Path | None = None, echo=print):
        self.agents = {a.name: a for a in agents}
        for agent in agents:
            agent.runtime = self
        self.max_messages, self.trace, self.echo = max_messages, trace, echo
        self.queue: deque[Message] = deque()
        self.delivered: list[Message] = []
        self.notes: list[tuple[str, str]] = []
        self.results: list[Message] = []

    def note(self, agent: str, text: str) -> None:
        self.notes.append((agent, text))
        self.echo(f"[{agent}] {text}")

    def _collect(self, agent: Agent) -> None:
        self.queue.extend(agent.outbox)
        agent.outbox = []

    def _log(self, message: Message) -> None:
        if self.trace:
            with self.trace.open("a", encoding="utf-8") as f:
                f.write(json.dumps(vars(message), default=str) + "\n")

    def run(self, first: Message) -> list[Message]:
        """Returns the messages addressed to the user."""
        self.queue.append(first)
        while True:
            while self.queue:
                if len(self.delivered) >= self.max_messages:
                    raise RuntimeError(f"agents exceeded {self.max_messages} messages; see the trace")
                message = self.queue.popleft()
                self.delivered.append(message)
                self._log(message)
                if message.to == USER:
                    self.results.append(message)
                    continue
                agent = self.agents[message.to]
                agent.handle(message)
                self._collect(agent)
            for agent in self.agents.values():
                agent.on_idle()
                self._collect(agent)
                if self.queue:
                    break
            if not self.queue:
                return self.results
