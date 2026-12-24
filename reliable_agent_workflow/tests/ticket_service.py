"""A pretend ticket service that counts tickets separately from calls."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from agent_runtime import (
    AgentRuntime,
    Lookup,
    Operation,
    PermanentToolError,
    ToolRequest,
    TransientToolError,
    UnknownOutcomeError,
)

REQUEST = ToolRequest("create_ticket", {"title": "Broken link"}, "ticket-key")


def claim(store, request, run_id):
    """Take the key as another worker executing the same operation would."""
    operation = Operation.from_request(request)
    return store.claim_idempotency_key(operation.idempotency_key, run_id, operation.fingerprint)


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

    def __init__(self, *behaviours, remembers_keys=False):
        self.behaviours = list(behaviours)
        self.remembers_keys = remembers_keys
        self.calls = 0
        self.tickets = []
        self.keys_received = []
        self.tickets_by_key = {}

    def create(self, payload, idempotency_key=None):
        self.calls += 1
        self.keys_received.append(idempotency_key)
        behaviour = self.behaviours.pop(0) if self.behaviours else "ok"
        if behaviour == "down":
            raise TransientToolError("connection refused")
        if behaviour == "reject":
            raise PermanentToolError("unknown customer")
        if behaviour == "unsent":
            raise UnknownOutcomeError("timed out waiting for a reply")
        if self.remembers_keys and idempotency_key in self.tickets_by_key:
            ticket = self.tickets_by_key[idempotency_key]
        else:
            ticket = 456 + len(self.tickets)
            self.tickets.append(ticket)
            if idempotency_key is not None:
                self.tickets_by_key[idempotency_key] = ticket
        if behaviour == "lost":
            raise UnknownOutcomeError("timed out waiting for a reply")
        if behaviour == "garbled":
            raise ValueError("could not read the reply")
        if behaviour == "stop":
            raise KeyboardInterrupt
        return ticket

    def find(self, key, payload):
        """For services without key support, which can still list what they created."""
        return Lookup(True, self.tickets[0]) if self.tickets else Lookup(False)


def runtime(tool, **options):
    return AgentRuntime({"create_ticket": tool}, sleeper=lambda _: None, **options)


def kinds(state):
    return [event.kind for event in state.events]
