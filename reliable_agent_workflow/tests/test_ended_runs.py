"""Finished runs stay finished, and each way out of review is a separate decision."""

import threading
import unittest

from ticket_service import REQUEST, ManualClock, TicketService, kinds, runtime

from agent_runtime import (
    InMemoryStore,
    InvalidTransition,
    ReviewReason,
    RunStatus,
    ToolRequest,
)

GATED = ToolRequest("create_ticket", {"title": "Refund"}, "gated-key", requires_review=True)


class EndedRuns(unittest.TestCase):
    def assert_unchanged_by_execute(self, rt, service, request=REQUEST):
        before = rt.store.run("run")
        expected = (before.status, before.review_reason, before.attempts, before.result, before.error)
        calls = service.calls

        after = rt.execute("run", request)

        self.assertEqual(
            expected,
            (after.status, after.review_reason, after.attempts, after.result, after.error),
        )
        self.assertEqual(calls, service.calls)
        self.assertEqual("run_already_ended", kinds(after)[-1])

    def test_an_exhausted_run_is_left_alone(self):
        # Before this change: AssertionError("unreachable") and a run stuck in "running".
        service = TicketService("down", "down", "down")
        rt = runtime(service.create)
        self.assertEqual(ReviewReason.RETRIES_EXHAUSTED, rt.execute("run", REQUEST).review_reason)
        self.assert_unchanged_by_execute(rt, service)

    def test_a_failed_run_is_left_alone(self):
        # Before this change: the tool was called again.
        service = TicketService("reject")
        rt = runtime(service.create)
        self.assertEqual(RunStatus.FAILED, rt.execute("run", REQUEST).status)
        self.assert_unchanged_by_execute(rt, service)

    def test_a_succeeded_run_does_not_return_to_review(self):
        # Before this change: a succeeded run went back to "needs_review".
        service = TicketService()
        rt = runtime(service.create)
        self.assertEqual(RunStatus.SUCCEEDED, rt.execute("run", GATED, approved=True).status)
        self.assert_unchanged_by_execute(rt, service, GATED)

    def test_a_run_keeps_its_first_request(self):
        service = TicketService()
        rt = runtime(service.create)
        rt.execute("run", GATED)
        ungated = ToolRequest(GATED.tool_name, GATED.payload, GATED.idempotency_key)

        with self.assertRaisesRegex(ValueError, "different request"):
            rt.execute("run", ungated)

        self.assertEqual(0, service.calls)
        self.assertEqual(ReviewReason.APPROVAL, rt.store.run("run").review_reason)

    def test_executing_a_running_run_does_not_disturb_it(self):
        started, release = threading.Event(), threading.Event()
        service = TicketService()

        def slow(payload):
            started.set()
            self.assertTrue(release.wait(timeout=2))
            return service.create(payload)

        rt = runtime(slow)
        worker = threading.Thread(target=rt.execute, args=("run", GATED), kwargs={"approved": True})
        worker.start()
        try:
            self.assertTrue(started.wait(timeout=2))
            state = rt.execute("run", GATED)
            self.assertEqual(RunStatus.RUNNING, state.status)
            self.assertEqual("already_running", kinds(state)[-1])
        finally:
            release.set()
            worker.join(timeout=2)
        self.assertEqual((RunStatus.SUCCEEDED, 1), (state.status, service.calls))

    def test_a_late_worker_cannot_undo_a_finished_run(self):
        clock = ManualClock()
        store = InMemoryStore(lease_seconds=30, clock=clock)
        takeovers = []

        def slow(payload):
            if not takeovers:
                takeovers.append("started")
                clock.now += 31
                rt.execute("run", REQUEST)  # a second worker picks up the same run
                return "late result"
            return "first result"

        rt = runtime(slow, store=store)
        state = rt.execute("run", REQUEST)

        self.assertEqual((RunStatus.SUCCEEDED, "first result"), (state.status, state.result))
        self.assertEqual("late result", state.unsaved_result)
        self.assertEqual("lease_lost", kinds(state)[-1])


class ReviewDecisions(unittest.TestCase):
    def exhausted(self, *later):
        service = TicketService("down", "down", "down", *later)
        rt = runtime(service.create)
        rt.execute("run", REQUEST)
        return rt, service

    def test_a_reviewer_can_allow_more_attempts(self):
        rt, service = self.exhausted()
        state = rt.resume("run", reviewer="reviewer-1")
        self.assertEqual((RunStatus.SUCCEEDED, 4), (state.status, state.attempts))
        self.assertIn("reviewer-1", next(e.detail for e in state.events if e.kind == "resumed"))

    def test_running_out_again_needs_another_decision(self):
        rt, _ = self.exhausted("down", "down")
        state = rt.resume("run", reviewer="reviewer-1", additional_attempts=2)
        self.assertEqual((ReviewReason.RETRIES_EXHAUSTED, 5), (state.review_reason, state.attempts))
        self.assertEqual("connection refused", state.error)

    def test_a_reviewer_can_close_an_exhausted_run(self):
        rt, service = self.exhausted()
        state = rt.close("run", reviewer="reviewer-1", note="No longer needed")
        self.assertEqual(RunStatus.FAILED, state.status)
        self.assertEqual("Closed by reviewer-1: No longer needed", state.error)
        self.assertEqual(3, service.calls)

    def test_a_declined_approval_never_calls_the_tool(self):
        service = TicketService()
        rt = runtime(service.create)
        rt.execute("run", GATED)
        rt.close("run", reviewer="reviewer-1", note="Wrong customer")
        state = rt.execute("run", GATED, approved=True)
        self.assertEqual((RunStatus.FAILED, 0), (state.status, service.calls))

    def test_approval_and_resuming_are_not_interchangeable(self):
        service = TicketService("down", "down", "down")
        rt = runtime(service.create)
        rt.execute("run", GATED)
        with self.assertRaises(InvalidTransition):
            rt.resume("run", reviewer="reviewer-1")
        rt.execute("run", GATED, approved=True)
        state = rt.execute("run", GATED, approved=True)
        self.assertEqual((ReviewReason.RETRIES_EXHAUSTED, 3), (state.review_reason, service.calls))

    def test_finished_and_missing_runs_accept_no_decision(self):
        rt = runtime(TicketService().create)
        rt.execute("run", REQUEST)
        for run_id in ("run", "missing"):
            with self.subTest(run_id), self.assertRaises(InvalidTransition):
                rt.resume(run_id, reviewer="reviewer-1")
            with self.subTest(run_id), self.assertRaises(InvalidTransition):
                rt.close(run_id, reviewer="reviewer-1", note="")
        self.assertNotIn("missing", rt.store.runs)

    def test_an_approved_run_that_waited_does_not_ask_again(self):
        service = TicketService()
        rt = runtime(service.create)
        claim = rt.store.claim_idempotency_key(GATED.idempotency_key, "other-run")
        self.assertEqual(RunStatus.WAITING, rt.execute("run", GATED, approved=True).status)
        rt.store.release_idempotency_key(GATED.idempotency_key, claim.lease_token)
        self.assertEqual(RunStatus.SUCCEEDED, rt.execute("run", GATED).status)


if __name__ == "__main__":
    unittest.main()
