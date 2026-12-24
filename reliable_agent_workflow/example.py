from agent_runtime import AgentRuntime, Tool, ToolRequest, TransientToolError, UnknownOutcomeError


def show(label, state):
    reason = f" ({state.review_reason.value})" if state.review_reason else ""
    print(f"{label}: {state.status.value}{reason}, result {state.result}, attempts {state.attempts}")


class TicketService:
    """Refuses the first connection, then creates a ticket but loses the reply."""

    def __init__(self):
        self.calls = 0
        self.tickets = {}

    def create(self, payload, idempotency_key=None):
        self.calls += 1
        if self.calls == 1:
            raise TransientToolError("connection refused")
        ticket = self.tickets.setdefault(idempotency_key or self.calls, 456 + len(self.tickets))
        if self.calls == 2:
            raise UnknownOutcomeError("timed out waiting for a reply")
        return ticket


request = ToolRequest(
    tool_name="create_ticket",
    payload={"title": "Broken link"},
    idempotency_key="ticket-42",
)

# The service recognises the key, so repeating the request is safe.
service = TicketService()
tool = Tool(service.create, accepts_idempotency_key=True)
runtime = AgentRuntime({"create_ticket": tool}, sleeper=lambda _: None)
show("with key support", runtime.execute("run-1", request))
show("duplicate request", runtime.execute("run-2", request))
print("tickets created:", len(service.tickets))

# A plain function promises nothing, so the runtime stops and asks.
service = TicketService()
runtime = AgentRuntime({"create_ticket": service.create}, sleeper=lambda _: None)
show("\nwithout key support", runtime.execute("run-1", request))
show("after a person checked", runtime.resolve_unknown("run-1", reviewer="demo", happened=True, result=456))
print("tickets created:", len(service.tickets))
