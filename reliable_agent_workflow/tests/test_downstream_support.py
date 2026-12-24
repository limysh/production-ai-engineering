"""What the runtime can do depends on what the service behind the tool supports."""

import unittest

from ticket_service import REQUEST, ManualClock, TicketService, kinds, runtime

from agent_runtime import InMemoryStore, ReviewReason, RunStatus, Tool


def keyed(service):
    return Tool(service.create, accepts_idempotency_key=True)


def searchable(service):
    return Tool(service.create, find_result=service.find)


class KeySupport(unittest.TestCase):
    def test_a_lost_reply_is_retried_with_the_same_key(self):
        # Before this change: two tickets, and a run that reported success.
        service = TicketService("lost", remembers_keys=True)
        state = runtime(keyed(service)).execute("run", REQUEST)
        self.assertEqual((RunStatus.SUCCEEDED, 456), (state.status, state.result))
        self.assertEqual([456], service.tickets)
        self.assertEqual(["ticket-key", "ticket-key"], service.keys_received)

    def test_running_out_of_attempts_leaves_the_outcome_unknown(self):
        service = TicketService("lost", "lost", "lost", remembers_keys=True)
        state = runtime(keyed(service)).execute("run", REQUEST)
        self.assertEqual(ReviewReason.OUTCOME_UNKNOWN, state.review_reason)
        self.assertEqual(([456], 3), (service.tickets, service.calls))

    def test_a_later_failure_does_not_settle_an_earlier_unknown_outcome(self):
        for later in (["down", "down"], ["reject"]):
            with self.subTest(later):
                service = TicketService("lost", *later, remembers_keys=True)
                rt = runtime(keyed(service))
                state = rt.execute("run", REQUEST)
                self.assertEqual(ReviewReason.OUTCOME_UNKNOWN, state.review_reason)
                self.assertEqual(RunStatus.WAITING, rt.execute("another-run", REQUEST).status)
                self.assertEqual([456], service.tickets)

    def test_a_tool_without_key_support_never_receives_the_key(self):
        service = TicketService()
        runtime(service.create).execute("run", REQUEST)
        self.assertEqual([None], service.keys_received)


class Lookups(unittest.TestCase):
    def test_a_ticket_that_is_found_is_not_created_again(self):
        service = TicketService("lost")
        state = runtime(searchable(service)).execute("run", REQUEST)
        self.assertEqual((RunStatus.SUCCEEDED, 456, 1), (state.status, state.result, service.calls))
        self.assertIn("outcome_found", kinds(state))

    def test_a_ticket_that_is_not_found_is_created(self):
        service = TicketService("unsent")
        state = runtime(searchable(service)).execute("run", REQUEST)
        self.assertEqual((RunStatus.SUCCEEDED, 2, [456]), (state.status, state.attempts, service.tickets))
        self.assertIn("outcome_not_found", kinds(state))

    def test_a_ticket_not_found_after_the_last_attempt_is_a_known_failure(self):
        service = TicketService("unsent", "unsent", "unsent")
        rt = runtime(searchable(service))
        self.assertEqual(ReviewReason.RETRIES_EXHAUSTED, rt.execute("run", REQUEST).review_reason)
        self.assertEqual(RunStatus.SUCCEEDED, rt.resume("run", reviewer="reviewer-1").status)
        self.assertEqual([456], service.tickets)

    def test_a_failed_or_undecided_lookup_is_not_treated_as_not_found(self):
        def broken(*_):
            raise ConnectionError("search is down")

        service = TicketService("lost")
        with self.assertLogs("agent_runtime", "ERROR"):
            state = runtime(Tool(service.create, find_result=broken)).execute("run", REQUEST)
        self.assertEqual((ReviewReason.OUTCOME_UNKNOWN, 1), (state.review_reason, service.calls))
        self.assertIn("ConnectionError: search is down", [e.detail for e in state.events])
        self.assertEqual("timed out waiting for a reply", state.error)

        service = TicketService("lost")
        state = runtime(Tool(service.create, find_result=lambda *_: None)).execute("run", REQUEST)
        self.assertEqual((ReviewReason.OUTCOME_UNKNOWN, 1), (state.review_reason, service.calls))


class ReclaimedKeys(unittest.TestCase):
    """The first worker acted and then stopped without recording anything."""

    def after_a_crash(self, service, tool):
        clock = ManualClock()
        store = InMemoryStore(lease_seconds=30, clock=clock)
        store.claim_idempotency_key(REQUEST.idempotency_key, "crashed-run")
        service.create(REQUEST.payload, idempotency_key=REQUEST.idempotency_key)
        clock.now += 31
        return runtime(tool, store=store).execute("run", REQUEST)

    def test_support_from_the_service_lets_the_next_worker_finish(self):
        for name, make_tool in (("key", keyed), ("lookup", searchable)):
            with self.subTest(name):
                service = TicketService(remembers_keys=name == "key")
                state = self.after_a_crash(service, make_tool(service))
                self.assertEqual((RunStatus.SUCCEEDED, 456), (state.status, state.result))
                self.assertEqual([456], service.tickets)
                self.assertIn("lease_reclaimed", kinds(state))


if __name__ == "__main__":
    unittest.main()
