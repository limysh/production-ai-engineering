"""A small, dependency-free runtime for reliable tool execution.

The model/router is assumed to have already chosen the tool. This module owns
execution policy: review gates, retries, idempotency, state, and event history.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import logging
from threading import RLock
from typing import Any, Callable, ContextManager, Dict, List, Mapping, Optional, Union
import time

logger = logging.getLogger(__name__)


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
    UNRESOLVED = "unresolved"
    CONFLICT = "conflict"


class ReviewReason(str, Enum):
    """Why a run is waiting for a person. Each reason has its own way out."""

    APPROVAL = "approval"  # execute(..., approved=True) or close()
    RETRIES_EXHAUSTED = "retries_exhausted"  # resume() or close()
    OUTCOME_UNKNOWN = "outcome_unknown"  # resolve_unknown()
    LEASE_LOST = "lease_lost"  # close()


class TransientToolError(RuntimeError):
    """The action did not happen, and trying again may work.

    Do not raise this for a timeout after the request was sent. The action may
    have happened, so raise UnknownOutcomeError instead.
    """


class UnknownOutcomeError(RuntimeError):
    """The action may have happened. For example, the reply was lost."""


class PermanentToolError(RuntimeError):
    """The action did not happen, and trying again will not help."""


class InvalidTransition(RuntimeError):
    """The run is not in a state that allows this decision."""


@dataclass(frozen=True)
class Lookup:
    """A service's answer about an earlier action."""

    found: bool
    result: Any = None


@dataclass(frozen=True)
class Tool:
    """A tool, plus what its service can do about repeats.

    Set accepts_idempotency_key only if the service itself returns the first
    result when it sees the same key again. The tool is then called with
    idempotency_key=... and must pass it on.

    find_result(key, payload) asks the service whether the action happened.
    Lookup(found=False) allows another attempt, so return it only when the
    action cannot still be on its way. Return None if the service cannot say.

    A plain function is treated as a tool whose service offers neither.
    """

    run: Callable[..., Any]
    accepts_idempotency_key: bool = False
    find_result: Optional[Callable[[str, Mapping[str, Any]], Optional[Lookup]]] = None


@dataclass(frozen=True)
class ToolRequest:
    tool_name: str
    payload: Mapping[str, Any]
    idempotency_key: str
    requires_review: bool = False


@dataclass(frozen=True)
class Operation:
    """What a run was asked to do, copied from the request when the run began.

    The payload is held as text, so nothing that keeps a reference to the
    original can change it. Each read of payload builds a new copy.
    """

    tool_name: str
    payload_json: str
    idempotency_key: str
    requires_review: bool

    @classmethod
    def from_request(cls, request: ToolRequest) -> Operation:
        try:
            payload_json = json.dumps(
                _plain_json(request.payload), sort_keys=True, allow_nan=False
            )
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError(f"payload must be plain JSON: {exc}") from exc
        return cls(
            request.tool_name,
            payload_json,
            request.idempotency_key,
            request.requires_review,
        )

    @property
    def payload(self) -> Dict[str, Any]:
        return json.loads(self.payload_json)

    @property
    def fingerprint(self) -> str:
        """Identifies the tool and payload without keeping the payload itself."""
        identity = json.dumps([self.tool_name, self.payload_json])
        return hashlib.sha256(identity.encode()).hexdigest()


def _plain_json(value: Any) -> Any:
    """Copy nested mappings and lists. json.dumps would turn the key 1 into "1"."""
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise ValueError("object keys must be strings")
        return {key: _plain_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_json(item) for item in value]
    return value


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
    # Set on first use, so later calls and decisions apply to the same operation.
    operation: Optional[Operation] = None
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

    def pause(self, detail: str) -> None:
        """Nothing is in flight, so execute() may pick the run up again."""
        self._move(RunStatus.PENDING, "interrupted", detail)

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
        # Keys whose action may have happened, with the run that must be resolved.
        self._unresolved_keys: Dict[str, str] = {}
        # Kept after a key is released, so a key never changes meaning.
        self._fingerprints_by_idempotency_key: Dict[str, str] = {}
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

    def claim_idempotency_key(
        self,
        key: str,
        owner_id: str,
        fingerprint: str,
    ) -> IdempotencyClaim:
        """Atomically acquire, recover, or inspect a side-effect lease.

        The first claim binds the key to an operation. Any other operation is
        refused before it can see a result, wait, or take over a lease.
        """
        with self._lock:
            bound = self._fingerprints_by_idempotency_key.setdefault(key, fingerprint)
            if bound != fingerprint:
                return IdempotencyClaim(ClaimStatus.CONFLICT)

            if key in self.results_by_idempotency_key:
                return IdempotencyClaim(
                    ClaimStatus.COMPLETED,
                    self.results_by_idempotency_key[key],
                )

            if key in self._unresolved_keys:
                return IdempotencyClaim(
                    ClaimStatus.UNRESOLVED,
                    owner_id=self._unresolved_keys[key],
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

    def renew_idempotency_key(
        self,
        key: str,
        lease_token: int,
        *,
        allow_expired: bool = False,
    ) -> bool:
        """Extend a lease only if the caller still owns the latest token.

        allow_expired also renews a lease that ran out before anyone took it over.
        """
        with self._lock:
            lease = self._leases_by_idempotency_key.get(key)
            now = self.clock()
            if (
                lease is None
                or lease.token != lease_token
                or (lease.expires_at <= now and not allow_expired)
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

    def block_idempotency_key(self, key: str, lease_token: int, run_id: str) -> bool:
        """Stop every run from using the key until resolve_idempotency_key."""
        with self._lock:
            if not self.release_idempotency_key(key, lease_token):
                return False
            self._unresolved_keys[key] = run_id
            return True

    def resolve_idempotency_key(self, key: str, *, happened: bool, result: Any = None) -> None:
        """Unblock the key. If the action happened, later runs get its result."""
        with self._lock:
            del self._unresolved_keys[key]
            if happened:
                self.results_by_idempotency_key[key] = result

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
        tools: Mapping[str, Union[Tool, Callable[[Mapping[str, Any]], Any]]],
        *,
        store: Optional[InMemoryStore] = None,
        max_attempts: int = 3,
        backoff_seconds: Callable[[int], float] = lambda attempt: 0.1 * (2 ** (attempt - 1)),
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")

        self.tools = {
            name: tool if isinstance(tool, Tool) else Tool(tool)
            for name, tool in tools.items()
        }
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
        operation = Operation.from_request(request)
        with self.store.transaction():
            state = self.store.run(run_id)
            if state.operation is None:
                state.operation = operation
                state.attempt_limit = self.max_attempts
            elif state.operation != operation:
                raise ValueError(f"run {run_id!r} already belongs to a different request")

            if state.ended:
                state.record("run_already_ended", state.status.value)
                return state

            if operation.requires_review and not state.approved:
                if not approved:
                    state.ask_reviewer(
                        ReviewReason.APPROVAL,
                        "review_required",
                        "Tool execution requires human approval",
                    )
                    return state
                state.approved = True
                state.record("approved", "Tool execution was approved")

            claim = self._start(state)
        return self._call_tool(state, claim) if claim else state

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
            claim = self._start(state)
        return self._call_tool(state, claim) if claim else state

    def close(self, run_id: str, *, reviewer: str, note: str) -> RunState:
        """A person ends a run that is in review, without calling the tool.

        An unknown outcome cannot be closed, because its key would stay blocked.
        """
        with self.store.transaction():
            state = self._in_review(
                run_id,
                ReviewReason.APPROVAL,
                ReviewReason.RETRIES_EXHAUSTED,
                ReviewReason.LEASE_LOST,
            )
            state.fail(f"Closed by {reviewer}: {note}", "closed")
            return state

    def resolve_unknown(
        self,
        run_id: str,
        *,
        reviewer: str,
        happened: bool,
        result: Any = None,
    ) -> RunState:
        """A person records whether the action happened. The tool is not called."""
        with self.store.transaction():
            state = self._in_review(run_id, ReviewReason.OUTCOME_UNKNOWN)
            self.store.resolve_idempotency_key(
                state.operation.idempotency_key, happened=happened, result=result
            )
            if happened:
                state.succeed(result, "outcome_resolved", f"{reviewer}: it happened")
            else:
                state.fail(
                    f"{reviewer} confirmed that the action did not happen",
                    "outcome_resolved",
                )
            return state

    def _in_review(self, run_id: str, *reasons: ReviewReason) -> RunState:
        state = self.store.runs.get(run_id)
        if state is None or state.review_reason not in reasons:
            found = "no such run" if state is None else state.status.value
            if state is not None and state.review_reason is not None:
                found += f" ({state.review_reason.value})"
            raise InvalidTransition(f"run {run_id!r} does not allow this decision: {found}")
        return state

    def _start(self, state: RunState) -> Optional[IdempotencyClaim]:
        """Claim the key. Returns the claim only if this worker should continue."""
        operation = state.operation
        if operation.tool_name not in self.tools:
            state.fail(f"Unknown tool: {operation.tool_name}", "configuration_error")
            return None

        claim = self.store.claim_idempotency_key(
            operation.idempotency_key, state.run_id, operation.fingerprint
        )
        if claim.status == ClaimStatus.CONFLICT:
            state.fail(
                "Idempotency key already belongs to a different tool or payload",
                "idempotency_conflict",
            )
            return None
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

        if claim.status == ClaimStatus.UNRESOLVED:
            state.status = RunStatus.WAITING
            state.review_reason = None
            state.record("outcome_unresolved", f"Run {claim.owner_id} may already have acted")
            return None

        if claim.lease_token is None:
            raise AssertionError("acquired claim must include a lease token")
        if claim.reclaimed:
            state.record("lease_reclaimed", "Recovered an expired idempotency lease")
        state.status = RunStatus.RUNNING
        state.review_reason = None
        state.lease_token = claim.lease_token
        return claim

    def _call_tool(self, state: RunState, claim: IdempotencyClaim) -> RunState:
        operation = state.operation
        key = operation.idempotency_key
        lease_token = claim.lease_token
        tool = self.tools[operation.tool_name]
        arguments = {"idempotency_key": key} if tool.accepts_idempotency_key else {}
        last_error = state.error
        # True while the action may have happened without a recorded result. The
        # previous owner of a reclaimed lease may have acted before it stopped.
        uncertain = claim.reclaimed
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

        def save(result: Any, kind: str) -> RunState:
            return settle(
                lambda: self.store.complete_idempotency_key(key, lease_token, result),
                lambda: state.succeed(result, kind, operation.tool_name),
                result,
            )

        def block(detail: str) -> RunState:
            return settle(
                lambda: self.store.block_idempotency_key(key, lease_token, state.run_id),
                lambda: state.ask_reviewer(
                    ReviewReason.OUTCOME_UNKNOWN,
                    "outcome_unknown",
                    detail,
                    error=last_error or detail,
                ),
            )

        try:
            while True:
                out_of_attempts = state.attempts >= state.attempt_limit
                # A service that recognises the key makes a repeat safe. Otherwise, check first.
                if uncertain and (out_of_attempts or not tool.accepts_idempotency_key):
                    lookup = self._look_up(tool, state)
                    if lookup is None:
                        return block("The action may have happened, so it was not repeated")
                    if lookup.found:
                        return save(lookup.result, "outcome_found")
                    state.record("outcome_not_found", "The service has no record of the action")
                    uncertain = False

                if out_of_attempts:
                    return settle(
                        release,
                        lambda: state.ask_reviewer(
                            ReviewReason.RETRIES_EXHAUSTED,
                            "retry_budget_exhausted",
                            "Escalating after repeated transient failures",
                            error=last_error,
                        ),
                    )

                with self.store.transaction():
                    # Another worker may have taken over while this one was waiting.
                    if not self.store.renew_idempotency_key(key, lease_token, allow_expired=True):
                        return settle(lambda: False, lambda: None)
                    state.attempts += 1
                    state.record("tool_attempt", operation.tool_name)

                earlier_attempt_uncertain = uncertain
                uncertain = True  # until the tool says otherwise
                try:
                    result = tool.run(operation.payload, **arguments)
                except TransientToolError as exc:
                    uncertain = earlier_attempt_uncertain
                    last_error = str(exc)
                    state.record("transient_error", last_error)
                except UnknownOutcomeError as exc:
                    last_error = str(exc)
                    state.record("reply_lost", last_error)
                except PermanentToolError as exc:
                    last_error = str(exc)
                    if earlier_attempt_uncertain:
                        state.record("permanent_error", last_error)
                        return block("This attempt was rejected, but an earlier one may have acted")
                    return settle(release, lambda: state.fail(last_error, "permanent_error"))
                except Exception as exc:  # a bug here may come after the action
                    last_error = f"{type(exc).__name__}: {exc}"
                    state.record("unexpected_error", last_error)
                    logger.exception(
                        "Tool %s failed unexpectedly in run %s",
                        operation.tool_name,
                        state.run_id,
                    )
                    return block("The tool failed without saying whether it acted")
                else:
                    return save(result, "tool_succeeded")

                if state.attempts < state.attempt_limit:
                    self.sleeper(self.backoff_seconds(state.attempts))
        finally:
            # Only reached unsettled when the worker itself was interrupted.
            if not settled and uncertain:
                block("The worker stopped before the outcome was known")
            elif not settled:
                settle(release, lambda: state.pause("The worker stopped between attempts"))

    def _look_up(self, tool: Tool, state: RunState) -> Optional[Lookup]:
        """Ask the service what happened. A failed check is not evidence either way."""
        if tool.find_result is None:
            return None
        try:
            return tool.find_result(state.operation.idempotency_key, state.operation.payload)
        except Exception as exc:
            state.record("lookup_failed", f"{type(exc).__name__}: {exc}")
            logger.exception("Could not check the outcome of run %s", state.run_id)
            return None

    def _lose_lease(self, state: RunState, lease_token: int, result: Any) -> None:
        """Another worker took the key. Keep what this one learned, but do not save it."""
        error = "Idempotency lease was replaced before completion"
        state.unsaved_result = result
        if state.lease_token != lease_token:
            # The other worker is executing this same run, so its outcome decides.
            state.record("lease_lost", error)
            return
        state.ask_reviewer(ReviewReason.LEASE_LOST, "lease_lost", error, error=error)
