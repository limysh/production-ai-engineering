"""A run and its key belong to one operation, whatever happens to the request afterwards."""

import copy
import unittest

from ticket_service import runtime

from agent_runtime import (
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


if __name__ == "__main__":
    unittest.main()
