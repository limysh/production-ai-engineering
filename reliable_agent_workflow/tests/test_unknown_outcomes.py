"""An action that may have happened is not repeated automatically."""

import unittest

from ticket_service import REQUEST, ManualClock, TicketService, kinds, runtime

from agent_runtime import (
    AgentRuntime,
    InMemoryStore,
    InvalidTransition,
    ReviewReason,
    RunStatus,
    TransientToolError,
)


class UnknownOutcomes(unittest.TestCase):
    def assert_blocked(self, rt, service, state):
        self.assertEqual(
            (RunStatus.NEEDS_REVIEW, ReviewReason.OUTCOME_UNKNOWN),
            (state.status, state.review_reason),
        )
        other = rt.execute("another-run", REQUEST)
        self.assertEqual(RunStatus.WAITING, other.status)
        self.assertIn("Run run may already have acted", other.events[-1].detail)
        self.assertEqual(([456], 1), (service.tickets, service.calls))

    def test_a_lost_reply_is_not_retried(self):
        # Before this change, a tool could only report this as transient: two tickets.
        service = TicketService("lost")
        rt = runtime(service.create)
        state = rt.execute("run", REQUEST)
        self.assert_blocked(rt, service, state)
        self.assertEqual("timed out waiting for a reply", state.error)

    def test_an_unexpected_error_blocks_the_key_and_keeps_the_traceback(self):
        # Before this change, a new run with the same key created a second ticket.
        service = TicketService("garbled")
        rt = runtime(service.create)
        with self.assertLogs("agent_runtime", "ERROR") as logs:
            state = rt.execute("run", REQUEST)
        self.assert_blocked(rt, service, state)
        self.assertEqual("ValueError: could not read the reply", state.error)
        self.assertIn("unexpected_error", kinds(state))
        self.assertIn("Traceback", logs.output[0])

    def test_a_worker_interrupted_mid_call_blocks_the_key(self):
        service = TicketService("stop")
        rt = runtime(service.create)
        with self.assertRaises(KeyboardInterrupt):
            rt.execute("run", REQUEST)
        self.assert_blocked(rt, service, rt.store.run("run"))

    def test_the_run_is_left_alone_until_someone_decides(self):
        service = TicketService("lost")
        rt = runtime(service.create)
        rt.execute("run", REQUEST)
        self.assertEqual("run_already_ended", kinds(rt.execute("run", REQUEST))[-1])
        with self.assertRaises(InvalidTransition):
            rt.resume("run", reviewer="reviewer-1")
        with self.assertRaises(InvalidTransition):
            rt.close("run", reviewer="reviewer-1", note="Closing would leave the key blocked")
        self.assertEqual(1, service.calls)

    def test_a_reviewer_confirms_it_happened(self):
        service = TicketService("lost")
        rt = runtime(service.create)
        rt.execute("run", REQUEST)
        state = rt.resolve_unknown("run", reviewer="reviewer-1", happened=True, result=456)
        repeat = rt.execute("another-run", REQUEST)
        self.assertEqual((RunStatus.SUCCEEDED, 456, None), (state.status, state.result, state.error))
        self.assertEqual((RunStatus.SUCCEEDED, 456), (repeat.status, repeat.result))
        self.assertEqual(1, service.calls)

    def test_a_reviewer_confirms_it_did_not_happen(self):
        service = TicketService("unsent")
        rt = runtime(service.create)
        rt.execute("run", REQUEST)
        state = rt.resolve_unknown("run", reviewer="reviewer-1", happened=False)
        self.assertEqual(RunStatus.FAILED, state.status)
        self.assertEqual(RunStatus.SUCCEEDED, rt.execute("another-run", REQUEST).status)
        self.assertEqual([456], service.tickets)


class KnownFailuresStayRetryable(unittest.TestCase):
    def test_a_refused_connection_is_retried(self):
        service = TicketService("down", "down")
        state = runtime(service.create).execute("run", REQUEST)
        self.assertEqual((RunStatus.SUCCEEDED, 3, [456]), (state.status, state.attempts, service.tickets))

    def test_exhausted_and_rejected_runs_release_the_key(self):
        for behaviours in (["down"] * 3, ["reject"]):
            with self.subTest(behaviours):
                service = TicketService(*behaviours)
                rt = runtime(service.create)
                rt.execute("run", REQUEST)
                self.assertEqual(RunStatus.SUCCEEDED, rt.execute("another-run", REQUEST).status)
                self.assertEqual([456], service.tickets)

    def test_a_worker_interrupted_between_attempts_can_continue(self):
        # Nothing was in flight, so there is no unknown outcome.
        service = TicketService("down")
        pauses = []

        def interrupted_once(_):
            pauses.append(1)
            raise KeyboardInterrupt

        rt = AgentRuntime({"create_ticket": service.create}, sleeper=interrupted_once)
        with self.assertRaises(KeyboardInterrupt):
            rt.execute("run", REQUEST)
        self.assertEqual(RunStatus.PENDING, rt.store.run("run").status)
        state = rt.execute("run", REQUEST)
        self.assertEqual((RunStatus.SUCCEEDED, 2, [456]), (state.status, state.attempts, service.tickets))


class Leases(unittest.TestCase):
    def setUp(self):
        self.clock = ManualClock()
        self.store = InMemoryStore(lease_seconds=30, clock=self.clock)

    def test_a_reclaimed_key_is_treated_as_unknown(self):
        # Before this change, the second worker called the tool again: two tickets.
        service = TicketService()
        self.store.claim_idempotency_key(REQUEST.idempotency_key, "crashed-run")
        service.create({})  # the crashed worker had already acted
        self.clock.now += 31

        state = runtime(service.create, store=self.store).execute("run", REQUEST)

        self.assertEqual(ReviewReason.OUTCOME_UNKNOWN, state.review_reason)
        self.assertEqual([456], service.tickets)

    def test_a_worker_that_lost_its_key_stops_retrying(self):
        # Before this change, it kept calling the tool alongside the new owner.
        service = TicketService("down", "down")

        def slow_wait(_):
            self.clock.now += 31
            self.store.claim_idempotency_key(REQUEST.idempotency_key, "new-owner")

        rt = AgentRuntime({"create_ticket": service.create}, store=self.store, sleeper=slow_wait)
        state = rt.execute("run", REQUEST)

        self.assertEqual((ReviewReason.LEASE_LOST, 1), (state.review_reason, service.calls))
        self.assertEqual(RunStatus.FAILED, rt.close("run", reviewer="reviewer-1", note="").status)

    def test_an_expired_lease_nobody_took_does_not_stop_a_safe_retry(self):
        def slow_refusal(_):
            self.clock.now += 31
            if len(calls) < 2:
                calls.append(1)
                raise TransientToolError("connection refused")
            return 456

        calls = []
        state = runtime(slow_refusal, store=self.store).execute("run", REQUEST)
        self.assertEqual((RunStatus.SUCCEEDED, 3), (state.status, state.attempts))

    def test_a_result_that_arrives_too_late_is_kept_for_the_reviewer(self):
        service = TicketService()

        def slow(payload):
            ticket = service.create(payload)
            self.clock.now += 31
            rt.execute("another-run", REQUEST)
            return ticket

        rt = runtime(slow, store=self.store)
        state = rt.execute("run", REQUEST)

        self.assertEqual((ReviewReason.LEASE_LOST, 456), (state.review_reason, state.unsaved_result))
        self.assertIsNone(state.result)
        other = self.store.run("another-run")
        self.assertEqual(ReviewReason.OUTCOME_UNKNOWN, other.review_reason)
        self.assertEqual([456], service.tickets)


if __name__ == "__main__":
    unittest.main()
