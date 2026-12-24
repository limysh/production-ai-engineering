"""A pretend ticket service that counts tickets separately from calls."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from agent_runtime import (
    AgentRuntime,
    PermanentToolError,
    ToolRequest,
    TransientToolError,
    UnknownOutcomeError,
)

REQUEST = ToolRequest("create_ticket", {"title": "Broken link"}, "ticket-key")


class ManualClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class TicketService:
    """Follows the given behaviours in order, then behaves normally.

    down: refuses the connection, so no ticket is created
    reject: refuses the request, so no ticket is created
    lost: creates a ticket, then the reply never arrives
    unsent: the reply never arrives and no ticket was created
    garbled: creates a ticket, then the tool cannot read the reply
    stop: creates a ticket, then the worker is interrupted
    """

    def __init__(self, *behaviours):
        self.behaviours = list(behaviours)
        self.calls = 0
        self.tickets = []

    def create(self, payload):
        self.calls += 1
        behaviour = self.behaviours.pop(0) if self.behaviours else "ok"
        if behaviour == "down":
            raise TransientToolError("connection refused")
        if behaviour == "reject":
            raise PermanentToolError("unknown customer")
        if behaviour == "unsent":
            raise UnknownOutcomeError("timed out waiting for a reply")
        self.tickets.append(456 + len(self.tickets))
        if behaviour == "lost":
            raise UnknownOutcomeError("timed out waiting for a reply")
        if behaviour == "garbled":
            raise ValueError("could not read the reply")
        if behaviour == "stop":
            raise KeyboardInterrupt
        return self.tickets[-1]


def runtime(tool, **options):
    return AgentRuntime({"create_ticket": tool}, sleeper=lambda _: None, **options)


def kinds(state):
    return [event.kind for event in state.events]
