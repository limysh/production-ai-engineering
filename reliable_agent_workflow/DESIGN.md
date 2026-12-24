# Design Notes

## Goal

The goal is not to build another agent framework. It is to isolate a few reliability mechanisms that become easy to miss when orchestration is hidden inside a framework.

The runtime assumes that an upstream model or deterministic router has already selected a tool. It owns **execution policy**, not open-ended planning.

## 1. Explicit state over an opaque loop

A production workflow should be inspectable. Each run therefore has:

- a run ID;
- a status;
- attempt count;
- an unchangeable copy of the request it started with;
- a reason, when it is waiting for a person;
- structured events;
- optional result/error.

This is intentionally boring. Boring state is easier to debug than a conversational trace that has to be reverse-engineered after an incident.

## 2. Idempotency before retries and concurrency

Retries and concurrent delivery are dangerous around side effects.

If a payment, notification, ticket creation, or database mutation times out after the remote service completed it, a blind retry can duplicate the action. A check followed later by a write is not sufficient: two workers can both observe a missing result and execute simultaneously.

The in-memory store therefore provides an atomic lease operation with four outcomes:

- **acquired**: this run owns the operation and may call the tool;
- **in progress**: another run owns it, so this run waits without executing;
- **completed**: return the stored result, including a legitimate `None` result;
- **unresolved**: an earlier attempt may have acted, so nobody may use the key until a person says what happened.

Each lease expires and carries a monotonically increasing fencing token. If a worker crashes, a later worker can reclaim the expired lease with a newer token. The old worker cannot overwrite the recovered result if it eventually resumes: completion and release operations succeed only when their token still matches the latest lease. Workers renew their lease before each attempt, and stop if another worker has taken over. A call that outlasts the lease still needs its own heartbeat, which this example does not have.

Each key is also bound to a SHA-256 fingerprint of its tool and canonical JSON payload. The store compares it in the same step as the claim, before returning a result, waiting, or taking over a lease. The binding outlives failures, so a key cannot quietly change meaning. The same canonical text is the run's copy of its request, which keeps the approved operation and the executed one identical.

A lease that expires while its worker is still busy can be taken over. If nobody has taken it, the worker may still save its result or renew. Refusing would turn a known success into an unknown outcome, and block the key for no gain: the fencing token already stops a worker that has been replaced.

Failures that did nothing release their lease. Successful executions atomically replace the lease with the stored result. A worker that loses ownership during a tool call keeps its result for the reviewer, but cannot save it or change a run that another worker has finished.

The lock only protects threads in one Python process. A production implementation needs the same lease and fencing transition in a durable shared store, typically using a transaction or conditional write. Lease duration must exceed the expected heartbeat interval, and downstream services should also enforce the idempotency key whenever possible.

## 3. Transient, permanent and unknown failures

Not every failure deserves a retry. The first question is whether the action happened, not whether another attempt might work.

**Transient examples: it did not happen, try again**
- connection refused;
- temporary 429;
- brief dependency outage.

**Permanent examples: it did not happen, do not try again**
- invalid arguments;
- permission denied;
- unsupported operation.

**Unknown examples: it may have happened**
- a timeout after the request was sent;
- a reply the tool could not read;
- a worker that stopped during the call.

Retrying a permanent error adds latency and load without improving the outcome. Retrying an unknown one can repeat the action.

Three protections are easy to confuse here:

| Protection | What it stops | Who provides it |
| --- | --- | --- |
| Duplicate suppression | A second request for work this runtime already owns or finished | The key's lease and stored result |
| Retry safety | Repeating an action that may have happened | The unknown outcome, and a blocked key |
| Downstream idempotency | A repeated request having a second effect | The service, if it recognises the key |

The runtime passes the key on when a tool declares that its service recognises it. Without that, it can ask the service what happened. Without either, it stops. A failed lookup is not evidence that nothing happened, and a later rejection does not settle an earlier lost reply.

The cost is that a tool which declares nothing goes to a person more often. An unnecessary review can be cleared; a second payment may not be so easy to undo.

## 4. Human review as a state transition

For risky actions, the safest runtime behavior is often not "let the model decide harder." It is to stop and create an explicit review state.

Review has four reasons: approval, exhausted retries, an unknown outcome, and a lost lease. They are kept apart because the safe decision differs. Approving a run does not grant more attempts, and more attempts are not offered while the outcome is unknown. An unknown outcome cannot simply be closed either, because its key would stay blocked with nobody responsible for it.

These are workflow controls, not an authorization system. They decide when a run may continue, not who may say so. A real deployment would authenticate reviewers, check their permissions, and record both before calling the runtime.

`execute()` never makes these decisions. It returns an ended run unchanged, so a queue that delivers the same run twice cannot restart it.

The example also escalates repeated transient failures to review. A real system might instead use different policies per tool: DLQ, operator review, compensating action, or automatic cancellation.

## 5. Backoff

The runtime accepts a backoff function and sleeper so retry behavior is testable. Production code would typically add exponential backoff plus jitter and tool-specific retry budgets.

## 6. Observability

The event history is intentionally structured rather than free-form logging. In production, I would emit the same fields to traces/logs and measure:

- task success rate;
- retries per tool;
- terminal failure rate;
- human-review rate, by reason;
- age of the oldest unresolved outcome;
- p50/p95/p99 run latency;
- tool latency and availability;
- duplicate suppression and duplicate-in-progress counts.

## 7. What I would add for distributed execution

A real long-running runtime needs a durable scheduler/worker model:

```text
API -> durable queue -> worker -> tool
          |              |
          v              v
       run store <---- events/results
          |
          +----> review queue / UI
```

Important details would include worker leases, heartbeats, visibility timeouts, concurrency limits, backpressure, DLQ semantics, and reconciliation for stuck runs.

## 8. Why not let the LLM own this?

LLMs are useful for intent, routing, synthesis, and reasoning. They are not the right place to enforce:

- permissions;
- exactly-once-ish side-effect protection;
- retry budgets;
- schema validation;
- terminal states;
- audit history.

Those mechanisms should remain deterministic and testable.
