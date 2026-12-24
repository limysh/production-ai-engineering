"""A small, dependency-free runtime for reliable tool execution.

The model/router is assumed to have already chosen the tool. This module owns
execution policy: review gates, retries, idempotency, state, and event history.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from threading import RLock
from typing import Any, Callable, ContextManager, Dict, List, Mapping, Optional
import time


class RunStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    WAITING = "waiting"
    SUCCEEDED = "succeeded"
    NEEDS_REVIEW = "needs_review"
    FAILED = "failed"


class ClaimStatus(str, Enum):
    ACQUIRED = "acquired"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"


class ReviewReason(str, Enum):
    """Why a run is waiting for a person. Each reason has its own way out."""

    APPROVAL = "approval"  # execute(..., approved=True) or close()
    RETRIES_EXHAUSTED = "retries_exhausted"  # resume() or close()
    LEASE_LOST = "lease_lost"  # close()


class TransientToolError(RuntimeError):
    """A failure that may succeed on retry."""


class PermanentToolError(RuntimeError):
    """A failure that should not be retried."""


class InvalidTransition(RuntimeError):
    """The run is not in a state that allows this decision."""


@dataclass(frozen=True)
class ToolRequest:
    tool_name: str
    payload: Mapping[str, Any]
    idempotency_key: str
    requires_review: bool = False


@dataclass(frozen=True)
class RunEvent:
    kind: str
    detail: str
    attempt: int


@dataclass(frozen=True)
class IdempotencyClaim:
    status: ClaimStatus
    result: Any = None
    lease_token: Optional[int] = None
    reclaimed: bool = False
    owner_id: Optional[str] = None


@dataclass(frozen=True)
class IdempotencyLease:
    owner_id: str
    token: int
    expires_at: float


@dataclass
class RunState:
    run_id: str
    status: RunStatus = RunStatus.PENDING
    attempts: int = 0
    result: Any = None
    error: Optional[str] = None
    review_reason: Optional[ReviewReason] = None
    # A result that arrived after another worker had taken over the key.
    unsaved_result: Any = None
    events: List[RunEvent] = field(default_factory=list)
    # Set on first use, so later calls and decisions apply to the same request.
    request: Optional[ToolRequest] = None
    approved: bool = False
    attempt_limit: int = 0
    lease_token: Optional[int] = None

    @property
    def ended(self) -> bool:
        """True when execute() must leave the run alone."""
        return self.status in (RunStatus.SUCCEEDED, RunStatus.FAILED) or (
            self.status == RunStatus.NEEDS_REVIEW
            and self.review_reason != ReviewReason.APPROVAL
        )

    def succeed(self, result: Any, kind: str, detail: str) -> None:
        self._move(RunStatus.SUCCEEDED, kind, detail)
        self.result = result

    def fail(self, error: str, kind: str, detail: Optional[str] = None) -> None:
        self._move(RunStatus.FAILED, kind, detail or error, error=error)

    def ask_reviewer(
        self,
        reason: ReviewReason,
        kind: str,
        detail: str,
        *,
        error: Optional[str] = None,
    ) -> None:
        self._move(RunStatus.NEEDS_REVIEW, kind, detail, error=error, reason=reason)

    def _move(
        self,
        status: RunStatus,
        kind: str,
        detail: str,
        *,
        error: Optional[str] = None,
        reason: Optional[ReviewReason] = None,
    ) -> None:
        self.status = status
        self.error = error
        self.review_reason = reason
        self.record(kind, detail)

    def record(self, kind: str, detail: str) -> None:
        self.events.append(RunEvent(kind, detail, self.attempts))


class InMemoryStore:
    """Thread-safe demo store. A production implementation should be durable."""

    def __init__(
        self,
        *,
        lease_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be > 0")

        self.runs: Dict[str, RunState] = {}
        self.results_by_idempotency_key: Dict[str, Any] = {}
        self.lease_seconds = lease_seconds
        self.clock = clock
        self._leases_by_idempotency_key: Dict[str, IdempotencyLease] = {}
        self._next_lease_token = 0
        self._lock = RLock()

    def transaction(self) -> ContextManager[Any]:
        """Change a run and its key together. Never held while a tool runs."""
        return self._lock

    def run(self, run_id: str) -> RunState:
        with self._lock:
            if run_id not in self.runs:
                self.runs[run_id] = RunState(run_id=run_id)
            return self.runs[run_id]

    def claim_idempotency_key(self, key: str, owner_id: str) -> IdempotencyClaim:
        """Atomically acquire, recover, or inspect a side-effect lease."""
        with self._lock:
            if key in self.results_by_idempotency_key:
                return IdempotencyClaim(
                    ClaimStatus.COMPLETED,
                    self.results_by_idempotency_key[key],
                )

            now = self.clock()
            existing_lease = self._leases_by_idempotency_key.get(key)
            if existing_lease is not None and existing_lease.expires_at > now:
                return IdempotencyClaim(
                    ClaimStatus.IN_PROGRESS,
                    owner_id=existing_lease.owner_id,
                )

            self._next_lease_token += 1
            lease = IdempotencyLease(
                owner_id=owner_id,
                token=self._next_lease_token,
                expires_at=now + self.lease_seconds,
            )
            self._leases_by_idempotency_key[key] = lease
            return IdempotencyClaim(
                ClaimStatus.ACQUIRED,
                lease_token=lease.token,
                reclaimed=existing_lease is not None,
            )

    def renew_idempotency_key(self, key: str, lease_token: int) -> bool:
        """Extend a lease only if the caller still owns the latest token."""
        with self._lock:
            lease = self._leases_by_idempotency_key.get(key)
            now = self.clock()
            if (
                lease is None
                or lease.token != lease_token
                or lease.expires_at <= now
            ):
                return False

            self._leases_by_idempotency_key[key] = IdempotencyLease(
                owner_id=lease.owner_id,
                token=lease.token,
                expires_at=now + self.lease_seconds,
            )
            return True

    def complete_idempotency_key(
        self,
        key: str,
        lease_token: int,
        result: Any,
    ) -> bool:
        """Commit only when the fencing token still belongs to this caller."""
        with self._lock:
            lease = self._leases_by_idempotency_key.get(key)
            if lease is None or lease.token != lease_token:
                return False

            self.results_by_idempotency_key[key] = result
            del self._leases_by_idempotency_key[key]
            return True

    def release_idempotency_key(self, key: str, lease_token: int) -> bool:
        with self._lock:
            lease = self._leases_by_idempotency_key.get(key)
            if lease is None or lease.token != lease_token:
                return False
            del self._leases_by_idempotency_key[key]
            return True


class AgentRuntime:
    def __init__(
        self,
        tools: Mapping[str, Callable[[Mapping[str, Any]], Any]],
        *,
        store: Optional[InMemoryStore] = None,
        max_attempts: int = 3,
        backoff_seconds: Callable[[int], float] = lambda attempt: 0.1 * (2 ** (attempt - 1)),
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")

        self.tools = dict(tools)
        self.store = store or InMemoryStore()
        self.max_attempts = max_attempts
        self.backoff_seconds = backoff_seconds
        self.sleeper = sleeper

    def execute(
        self,
        run_id: str,
        request: ToolRequest,
        *,
        approved: bool = False,
    ) -> RunState:
        """Run the tool once per operation. A run that has ended is returned as is."""
        with self.store.transaction():
            state = self.store.run(run_id)
            if state.request is None:
                state.request = request
                state.attempt_limit = self.max_attempts
            elif state.request != request:
                raise ValueError(f"run {run_id!r} already belongs to a different request")

            if state.ended:
                state.record("run_already_ended", state.status.value)
                return state

            if request.requires_review and not state.approved:
                if not approved:
                    state.ask_reviewer(
                        ReviewReason.APPROVAL,
                        "review_required",
                        "Tool execution requires human approval",
                    )
                    return state
                state.approved = True
                state.record("approved", "Tool execution was approved")

            lease_token = self._start(state)
        if lease_token is None:
            return state
        return self._call_tool(state, lease_token)

    def resume(
        self,
        run_id: str,
        *,
        reviewer: str,
        additional_attempts: int = 1,
    ) -> RunState:
        """A person allows more attempts after the retry budget ran out."""
        if additional_attempts < 1:
            raise ValueError("additional_attempts must be >= 1")
        with self.store.transaction():
            state = self._in_review(run_id, ReviewReason.RETRIES_EXHAUSTED)
            state.attempt_limit = state.attempts + additional_attempts
            state.record("resumed", f"{reviewer} allowed {additional_attempts} more")
            lease_token = self._start(state)
        if lease_token is None:
            return state
        return self._call_tool(state, lease_token)

    def close(self, run_id: str, *, reviewer: str, note: str) -> RunState:
        """A person ends a run that is in review, without calling the tool."""
        with self.store.transaction():
            state = self._in_review(
                run_id,
                ReviewReason.APPROVAL,
                ReviewReason.RETRIES_EXHAUSTED,
                ReviewReason.LEASE_LOST,
            )
            state.fail(f"Closed by {reviewer}: {note}", "closed")
            return state

    def _in_review(self, run_id: str, *reasons: ReviewReason) -> RunState:
        state = self.store.runs.get(run_id)
        if state is None or state.review_reason not in reasons:
            found = "no such run" if state is None else state.status.value
            if state is not None and state.review_reason is not None:
                found += f" ({state.review_reason.value})"
            raise InvalidTransition(f"run {run_id!r} does not allow this decision: {found}")
        return state

    def _start(self, state: RunState) -> Optional[int]:
        """Claim the key. Returns a lease token only if the tool should be called."""
        request = state.request
        if request.tool_name not in self.tools:
            state.fail(f"Unknown tool: {request.tool_name}", "configuration_error")
            return None

        claim = self.store.claim_idempotency_key(request.idempotency_key, state.run_id)
        if claim.status == ClaimStatus.COMPLETED:
            state.succeed(
                claim.result,
                "duplicate_suppressed",
                "Returned result for completed idempotency key",
            )
            return None
        if claim.status == ClaimStatus.IN_PROGRESS:
            if claim.owner_id == state.run_id:
                state.record("already_running", "Another worker is executing this run")
                return None
            state.status = RunStatus.WAITING
            state.review_reason = None
            state.record("duplicate_in_progress", f"Run {claim.owner_id} owns this idempotency key")
            return None

        if claim.lease_token is None:
            raise AssertionError("acquired claim must include a lease token")
        if claim.reclaimed:
            state.record("lease_reclaimed", "Recovered an expired idempotency lease")
        state.status = RunStatus.RUNNING
        state.review_reason = None
        state.lease_token = claim.lease_token
        return claim.lease_token

    def _call_tool(self, state: RunState, lease_token: int) -> RunState:
        request = state.request
        key = request.idempotency_key
        tool = self.tools[request.tool_name]
        settled = False

        def settle(
            change_key: Callable[[], bool],
            end_run: Callable[[], None],
            result: Any = None,
        ) -> RunState:
            """End the run and update its key together, if this worker still owns the key."""
            nonlocal settled
            with self.store.transaction():
                settled = True
                if change_key():
                    end_run()
                else:
                    self._lose_lease(state, lease_token, result)
            return state

        def release() -> bool:
            return self.store.release_idempotency_key(key, lease_token)

        last_error = state.error
        try:
            while True:
                if state.attempts >= state.attempt_limit:
                    return settle(
                        release,
                        lambda: state.ask_reviewer(
                            ReviewReason.RETRIES_EXHAUSTED,
                            "retry_budget_exhausted",
                            "Escalating after repeated transient failures",
                            error=last_error,
                        ),
                    )

                state.attempts += 1
                state.record("tool_attempt", request.tool_name)
                try:
                    result = tool(request.payload)
                except TransientToolError as exc:
                    last_error = str(exc)
                    state.record("transient_error", last_error)
                except PermanentToolError as exc:
                    error = str(exc)
                    return settle(release, lambda: state.fail(error, "permanent_error"))
                except Exception as exc:  # unexpected bugs are not automatically retry-safe
                    error = f"{type(exc).__name__}: {exc}"
                    return settle(release, lambda: state.fail(error, "unexpected_error"))
                else:
                    return settle(
                        lambda: self.store.complete_idempotency_key(key, lease_token, result),
                        lambda: state.succeed(result, "tool_succeeded", request.tool_name),
                        result,
                    )

                if state.attempts < state.attempt_limit:
                    self.sleeper(self.backoff_seconds(state.attempts))
        finally:
            if not settled:
                release()

    def _lose_lease(self, state: RunState, lease_token: int, result: Any) -> None:
        """Another worker took the key. Keep what this one learned, but do not save it."""
        error = "Idempotency lease was replaced before completion"
        state.unsaved_result = result
        if state.lease_token != lease_token:
            # The other worker is executing this same run, so its outcome decides.
            state.record("lease_lost", error)
            return
        state.ask_reviewer(ReviewReason.LEASE_LOST, "lease_lost", error, error=error)
