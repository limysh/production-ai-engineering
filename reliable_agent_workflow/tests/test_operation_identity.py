"""A run and its key belong to one operation, whatever happens to the request afterwards."""

import copy
import threading
import unittest

from ticket_service import REQUEST, ManualClock, TicketService, claim, kinds, runtime

from agent_runtime import (
    AgentRuntime,
    ClaimStatus,
    InMemoryStore,
    Lookup,
    ReviewReason,
    RunStatus,
    Tool,
    ToolRequest,
    TransientToolError,
    UnknownOutcomeError,
)

ORIGINAL = {"customer": "c-1", "refund": {"amount": 10, "items": [{"sku": "a"}]}}


def refund(payload, *, key="refund-key", requires_review=False):
    return ToolRequest("create_ticket", payload, key, requires_review)


class PayloadSnapshot(unittest.TestCase):
    def setUp(self):
        self.payload = copy.deepcopy(ORIGINAL)
        self.received = []

    def record(self, payload):
        self.received.append(copy.deepcopy(payload))
        return "done"

    def test_a_payload_changed_during_review_is_refused(self):
        # Before this fix, the changed payload was executed.
        changes = {
            "top level": lambda p: p.update(customer="c-2"),
            "nested value": lambda p: p["refund"].update(amount=9999),
            "nested list": lambda p: p["refund"]["items"].append({"sku": "b"}),
        }
        for name, change in changes.items():
            with self.subTest(name):
                payload = copy.deepcopy(ORIGINAL)
                rt = runtime(self.record)
                request = refund(payload, requires_review=True)
                rt.execute("run", request)
                change(payload)

                with self.assertRaisesRegex(ValueError, "different request"):
                    rt.execute("run", request, approved=True)

                state = rt.store.run("run")
                self.assertEqual(ReviewReason.APPROVAL, state.review_reason)
                self.assertFalse(state.approved)
                self.assertEqual(ORIGINAL, state.operation.payload)
                self.assertEqual([], self.received)

                state = rt.execute("run", refund(ORIGINAL, requires_review=True), approved=True)
                self.assertEqual(RunStatus.SUCCEEDED, state.status)
                self.assertEqual(ORIGINAL, self.received.pop())

    def test_the_caller_cannot_change_a_retry_or_a_resumed_run(self):
        def fail_then_record(payload):
            self.record(payload)
            self.payload["refund"]["amount"] += 1  # the caller still holds its own data
            if len(self.received) < 3:
                raise TransientToolError("connection refused")
            return "done"

        rt = runtime(fail_then_record, max_attempts=2)
        rt.execute("run", refund(self.payload))
        state = rt.resume("run", reviewer="reviewer-1")

        self.assertEqual(RunStatus.SUCCEEDED, state.status)
        self.assertEqual([ORIGINAL] * 3, self.received)

    def test_a_tool_cannot_change_what_the_next_attempt_or_the_lookup_receives(self):
        def careless(payload):
            self.record(payload)
            payload["refund"]["items"].clear()
            payload["customer"] = "changed"
            raise UnknownOutcomeError("no reply")

        def find(key, payload):
            self.record(payload)
            payload.clear()
            return Lookup(False)

        rt = runtime(Tool(careless, find_result=find), max_attempts=2)
        state = rt.execute("run", refund(self.payload))

        self.assertEqual([ORIGINAL] * 4, self.received)
        self.assertEqual((ORIGINAL, ORIGINAL), (state.operation.payload, self.payload))

    def test_reading_the_payload_for_review_cannot_change_it(self):
        state = runtime(self.record).execute("run", refund(self.payload, requires_review=True))
        state.operation.payload["refund"]["amount"] = 9999
        self.assertEqual(ORIGINAL, state.operation.payload)

    def test_a_payload_that_cannot_be_copied_exactly_is_refused_before_the_run_starts(self):
        circular = {}
        circular["self"] = circular
        for name, payload in {
            "object": {"value": object()},
            "number as key": {"nested": [{1: "a"}]},
            "not a number": {"value": float("nan")},
            "circular": circular,
        }.items():
            with self.subTest(name):
                rt = runtime(self.record)
                with self.assertRaisesRegex(ValueError, "plain JSON"):
                    rt.execute("run", refund(payload))
                self.assertEqual({}, rt.store.runs)
        self.assertEqual([], self.received)


class KeyBinding(unittest.TestCase):
    """A key that is reused for something else is refused, whatever state it is in."""

    OTHER_PAYLOAD = ToolRequest("create_ticket", {"title": "Something else"}, REQUEST.idempotency_key)
    OTHER_TOOL = ToolRequest("delete_ticket", REQUEST.payload, REQUEST.idempotency_key)

    def setUp(self):
        self.service = TicketService()
        self.deleted = []

    def runtime(self, create=None, **options):
        tools = {"create_ticket": create or self.service.create, "delete_ticket": self.deleted.append}
        return AgentRuntime(tools, sleeper=lambda _: None, **options)

    def assert_refused(self, rt):
        calls = self.service.calls
        for name, request in (("payload", self.OTHER_PAYLOAD), ("tool", self.OTHER_TOOL)):
            with self.subTest(different=name):
                state = rt.execute(f"other-{name}", request)
                self.assertEqual((RunStatus.FAILED, None, 0), (state.status, state.result, state.attempts))
                self.assertEqual(["idempotency_conflict"], kinds(state))
        self.assertEqual((calls, []), (self.service.calls, self.deleted))

    def test_after_the_operation_completed(self):
        # Before this fix, both requests received the first operation's ticket.
        rt = self.runtime()
        rt.execute("run", REQUEST)
        self.assert_refused(rt)
        self.assertEqual(456, rt.execute("same-operation", REQUEST).result)

    def test_while_the_operation_is_active(self):
        started, release = threading.Event(), threading.Event()

        def slow(payload):
            started.set()
            self.assertTrue(release.wait(timeout=2))
            return self.service.create(payload)

        rt = self.runtime(slow)
        worker = threading.Thread(target=rt.execute, args=("run", REQUEST))
        worker.start()
        try:
            self.assertTrue(started.wait(timeout=2))
            self.assert_refused(rt)
            self.assertEqual(RunStatus.WAITING, rt.execute("same-operation", REQUEST).status)
        finally:
            release.set()
            worker.join(timeout=2)
        self.assertEqual(RunStatus.SUCCEEDED, rt.store.run("run").status)

    def test_while_the_outcome_is_unknown_and_after_it_is_resolved(self):
        for happened in (True, False):
            with self.subTest(happened=happened):
                self.service = TicketService("lost" if happened else "unsent")
                rt = self.runtime()
                rt.execute("run", REQUEST)
                self.assert_refused(rt)
                rt.resolve_unknown("run", reviewer="reviewer-1", happened=happened, result=456)
                self.assertEqual("idempotency_conflict", kinds(rt.execute("later", self.OTHER_PAYLOAD))[-1])
                self.assertEqual(RunStatus.SUCCEEDED, rt.execute("same-operation", REQUEST).status)

    def test_after_the_operation_failed_and_released_the_key(self):
        self.service = TicketService("reject")
        rt = self.runtime()
        rt.execute("run", REQUEST)
        self.assert_refused(rt)

    def test_an_expired_lease_cannot_be_taken_over_by_another_operation(self):
        clock = ManualClock()
        store = InMemoryStore(lease_seconds=30, clock=clock)
        claim(store, REQUEST, "crashed-run")
        clock.now += 31
        self.assert_refused(self.runtime(store=store))
        same = claim(store, REQUEST, "recovery")
        self.assertEqual((ClaimStatus.ACQUIRED, True), (same.status, same.reclaimed))

    def test_an_approved_operation_does_not_receive_another_operations_result(self):
        rt = self.runtime()
        gated = ToolRequest("delete_ticket", {"id": 7}, REQUEST.idempotency_key, requires_review=True)
        rt.execute("gated", gated)
        rt.execute("run", REQUEST)  # uses the same key while the first is in review
        state = rt.execute("gated", gated, approved=True)
        self.assertEqual((RunStatus.FAILED, None, []), (state.status, state.result, self.deleted))

    def test_equal_json_in_another_order_is_the_same_operation(self):
        rt = self.runtime()
        rt.execute("a", refund({"x": 1, "y": {"b": 2, "a": [3]}}))
        repeat = rt.execute("b", refund({"y": {"a": (3,), "b": 2}, "x": 1}))
        self.assertEqual((RunStatus.SUCCEEDED, 456, 1), (repeat.status, repeat.result, self.service.calls))

    def test_true_and_one_are_different_operations(self):
        # Python treats them as equal, but a service may not.
        rt = self.runtime()
        rt.execute("a", refund({"notify": True}))
        self.assertEqual(["idempotency_conflict"], kinds(rt.execute("b", refund({"notify": 1}))))


if __name__ == "__main__":
    unittest.main()
