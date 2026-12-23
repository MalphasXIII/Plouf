import queue
import threading
import unittest
from types import SimpleNamespace

from server.reread import PLACEHOLDER, Reread, next_request

USER = {"role": "user", "content": "one"}
ANSWER = {"content": "two", "reasoning_content": "", "tool_calls": []}


class NextRequestTest(unittest.TestCase):
    def test_the_conversation_goes_on_with_one_token(self):
        body = {"messages": [USER], "stream": True, "max_tokens": 900, "seed": 3}
        follow = next_request(body, ANSWER)
        self.assertEqual(
            follow,
            {
                "messages": [
                    USER,
                    {"role": "assistant", "content": "two"},
                    {"role": "user", "content": PLACEHOLDER},
                ],
                "max_tokens": 1,
                "seed": 3,
            },
        )
        self.assertEqual(body["messages"], [USER])

    def test_reasoning_goes_back_only_where_the_client_sends_it(self):
        answer = ANSWER | {"reasoning_content": "why"}
        self.assertNotIn(
            "reasoning_content",
            next_request({"messages": [USER]}, answer)["messages"][1],
        )
        earlier = {"role": "assistant", "content": "x", "reasoning_content": "y"}
        follow = next_request({"messages": [USER, earlier, USER]}, answer)
        self.assertEqual(follow["messages"][3]["reasoning_content"], "why")

    def test_a_tool_call_or_no_answer_reads_nothing(self):
        for answer in (ANSWER | {"tool_calls": [{}]}, ANSWER | {"content": ""}):
            self.assertIsNone(next_request({"messages": [USER]}, answer))


class RereadTest(unittest.TestCase):
    def setUp(self):
        self.submitted, self.cancelled = threading.Event(), []
        self.job = SimpleNamespace(events=queue.Queue(), prompt_tokens=[1, 2, 3, 9, 8])
        self.other = SimpleNamespace(prompt_tokens=[1, 2, 3, 7, 8])
        backend = SimpleNamespace(
            active={},
            submit=lambda job: self.submitted.set(),
            cancel=self.cancel,
        )
        app = SimpleNamespace(
            backend=backend,
            request_timeout=5,
            prepare=lambda body, deadline: (
                self.job if body["messages"][-1]["content"] == PLACEHOLDER else self.other
            ),
        )
        self.enabled = True
        # As the server, which has its application after its making.
        server = SimpleNamespace(app=None)
        self.reread = Reread(server, lambda: self.enabled)
        server.app = app
        self.backend = backend

    def cancel(self, job):
        self.cancelled.append(job)
        job.events.put(("error", None))

    def start(self):
        thread = self.reread.answered({"messages": [USER]}, ANSWER, lambda: 0)
        self.assertTrue(self.submitted.wait(5))
        # The job is known once the lock its submission held is free.
        with self.reread._lock:
            pass
        return thread

    def test_off_or_busy_it_reads_nothing(self):
        self.enabled = False
        self.assertIsNone(self.reread.answered({"messages": [USER]}, ANSWER, lambda: 0))
        self.enabled, self.backend.active = True, {1: None}
        self.assertIsNone(self.reread.answered({"messages": [USER]}, ANSWER, lambda: 0))

    def test_the_same_conversation_lets_it_end(self):
        thread = self.start()
        said = {"role": "assistant", "content": "two"}
        self.reread.arrives({"messages": [USER, said, USER]})
        self.assertEqual(self.cancelled, [])
        self.job.events.put(("done", None))
        thread.join(5)
        self.assertEqual(self.job.prompt_tokens, [1, 2, 3])
        self.assertIsNone(self.reread._messages)

    def test_another_conversation_ends_it(self):
        thread = self.start()
        self.reread.arrives({"messages": [{"role": "user", "content": "else"}]})
        thread.join(5)
        self.assertEqual(self.cancelled, [self.job])
        self.assertIsNone(self.reread._messages)


if __name__ == "__main__":
    unittest.main()
