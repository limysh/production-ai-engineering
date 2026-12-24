# Reliable Agent Workflow

This is a small, dependency-free Python example of how I think about **agent reliability around tool execution**.

A model can decide *what* it wants to do. The application still needs to own whether that action is safe, retryable, observable, and idempotent.

## Why this project

The interesting part of a production agent is rarely the single LLM call. Problems show up around it:

- a tool performs the side effect, then its reply is lost;
- a retry repeats the same action;
- two workers receive the same request concurrently;
- an upstream dependency has a transient outage;
- a request is valid but high-risk and should wait for human approval;
- an execution fails three times and needs a useful escalation trail;
- an operator needs to reconstruct what happened from logs.

This runtime makes those concerns explicit.

## Flow

```text
Tool request
    |
    +---- run has ended -------> Return it unchanged
    |
    +---- needs approval ------> Needs review (approval)
    |
    v
Atomically claim expiring lease
    |
    +---- completed -----------> Return prior result
    +---- in progress ---------> Wait without executing
    +---- outcome unknown -----> Wait until a person resolves it
    +---- expired -------------> Reclaim; the last worker may have acted
    |
    v
Execute tool
    |
    +---- success -------------> Persist result + succeed
    |
    +---- did not happen ------> Retry with backoff
    |      (transient)             +--> retries exhausted -> Release claim + review
    |
    +---- did not happen ------> Release claim + fail
    |      (permanent)
    |
    +---- may have happened ---> Service recognises the key? Retry with the same key
                                 Service can be asked?       Ask, then finish or retry
                                 Neither?                    Block the key + review
```

## Failures: did it happen?

A tool tells the runtime what it knows by raising one of three errors.

| Raise | When | What follows |
| --- | --- | --- |
| `TransientToolError` | The action did not happen, and trying again may work. The connection was refused, or the service was rate limiting. | Retry, then review |
| `PermanentToolError` | The action did not happen, and trying again will not help. The arguments were rejected. | Fail |
| `UnknownOutcomeError` | The action may have happened. The request was sent and no reply came back. | Never repeated blindly |

Any other exception counts as unknown, because a bug can strike after the action. So does a worker that stops during a call, and a lease that expired before its worker reported back.

## What the service supports

The runtime can only suppress repeats it knows about. Making a retry safe after a lost reply takes help from the service behind the tool, so each tool declares what that service offers.

```python
Tool(create_ticket, accepts_idempotency_key=True)  # called with idempotency_key=...
Tool(create_ticket, find_result=find_ticket)       # can be asked what happened
create_ticket                                      # neither: stop and ask a person
```

`accepts_idempotency_key` is a promise about the **service**, not the function. If the service ignores the key, a retry can still create a duplicate, and the runtime cannot tell. The key is never passed to a tool that has not declared support.

## Leaving review

`execute()` leaves an ended run alone. Every other way forward is a separate, recorded decision.

| `review_reason` | Decision |
| --- | --- |
| `approval` | `execute(..., approved=True)`, or `close(...)` to decline |
| `retries_exhausted` | `resume(...)` for more attempts, or `close(...)` |
| `outcome_unknown` | `resolve_unknown(..., happened=True)` with the result, or `happened=False`. Later runs can then use the key |
| `lease_lost` | `close(...)`. Any result that arrived too late is in `unsaved_result` |

`reviewer` is a label for the event history. It is not authentication.

## What is implemented

- `RunState` with explicit status, review reason and event history
- ended runs that cannot be executed again by accident
- `ToolRequest` with an idempotency key, passed on to tools that declare support
- atomic in-process idempotency leases for concurrent duplicate suppression
- lease expiry and recovery that treats the abandoned action as possibly done
- lease renewal before each attempt, so a worker that lost its key stops
- monotonically increasing fencing tokens that reject stale completions
- explicit waiting state when another run owns the same operation
- correct caching of successful `None` results
- claim release after a failure that did nothing, so a later run can retry
- separate exceptions for transient, permanent and unknown outcomes
- bounded retries with injectable backoff/sleep
- human-review gate and separate recovery decisions
- unexpected errors logged with their traceback through `logging`
- deterministic tests for each failure scenario

## What it does not do

- **It is not exactly-once execution.** That needs the service's cooperation, and this runtime cannot check that a service keeps its promise.
- **It is an in-process learning implementation.** Runs, keys and blocked outcomes live in memory and are lost when the process ends.
- **It stops more often than it needs to.** A tool that declares no support goes to a person after a lost reply or a crashed worker, even when nothing happened.
- **A lookup can be too early.** If the service might still be processing the request, "not found" is not safe to act on. `find_result` should return `None` then.
- **A key is not checked against its payload.** Two different requests that share a key get the first one's result.
- **Services forget keys.** A retry after the service's own retention window is a new request.

## Run it

From the repository root:

```bash
python reliable_agent_workflow/example.py
python -m unittest discover -s reliable_agent_workflow/tests -v
```

No third-party packages are required.

## Production extensions

This example intentionally stops before pretending to be a production framework. In a real distributed system I would replace or add:

- durable run state in Postgres/DynamoDB/Redis rather than memory;
- transactional leases and fencing tokens in a shared database for cross-worker idempotency;
- worker heartbeats that renew leases during long-running tool calls;
- a queue between scheduling and execution;
- DLQ or explicit terminal-failure storage;
- per-tool timeouts and circuit breakers;
- JSON-schema validation for tool inputs/outputs;
- distributed tracing and metrics by run/tool/attempt;
- RBAC and scoped credentials;
- rate limits and concurrency controls;
- durable idempotency records with retention policy;
- evaluation datasets and task-success metrics;
- a reviewer UI or workflow for escalations.

See [DESIGN.md](DESIGN.md) for the tradeoffs behind those choices.
