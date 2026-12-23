"""Reading a conversation again right after its answer, unless PLOUF_REREAD=0.

A client sends the whole conversation back with its next message, mostly
without the answer's reasoning, so its tokens leave those the engine kept
where the answer begins, or where its text encodes to other tokens. Prepared
right away with a placeholder for that next message, the conversation is in
the cache when the message comes."""

import threading

from .errors import APIError

# Two next messages, whose prompts part where the next message begins.
PLACEHOLDER, OTHER = ".", "?"


def shared(one, other):
    """How many tokens two prompts begin with alike."""
    for place, (mine, its) in enumerate(zip(one, other)):
        if mine != its:
            return place
    return min(len(one), len(other))


def next_request(body, answer):
    """The request the conversation's next message is expected to make, of one
    output token, or None where the next one comes by itself or cannot be
    told."""
    if answer.get("tool_calls") or not answer.get("content"):
        return None
    messages = body["messages"]
    said = {"role": "assistant", "content": answer["content"]}
    # A client that sent earlier reasoning back sends this one too.
    if answer.get("reasoning_content") and any(
        message.get("role") == "assistant" and message.get("reasoning_content")
        for message in messages
    ):
        said["reasoning_content"] = answer["reasoning_content"]
    follow = {
        key: value
        for key, value in body.items()
        if key not in ("stream", "stream_options", "max_completion_tokens", "timeout")
    }
    follow["messages"] = [*messages, said, {"role": "user", "content": PLACEHOLDER}]
    follow["max_tokens"] = 1
    return follow


class Reread:
    """At most one reading at a time, which another conversation's request
    ends."""

    def __init__(self, server, enabled):
        self._server = server
        self._enabled = enabled
        self._lock = threading.Lock()
        self._messages = None
        self._job = None

    @property
    def _app(self):
        # The server binds its address before it has its application.
        return self._server.app

    def answered(self, body, answer, clock):
        """Start reading `body`'s conversation with `answer`, unless a request
        waits; returns the thread that does, or None."""
        if not self._enabled():
            return None
        follow = next_request(body, answer)
        if follow is None or self._app.backend.active:
            return None
        with self._lock:
            if self._messages is not None:
                return None
            self._messages = follow["messages"][:-1]
        thread = threading.Thread(
            target=self._read, args=(follow, clock() + self._app.request_timeout), daemon=True
        )
        thread.start()
        return thread

    def arrives(self, body):
        """A request came in: one that does not go on with the conversation
        being read ends the reading."""
        messages = body.get("messages")
        with self._lock:
            if self._messages is None or (
                isinstance(messages, list)
                and messages[: len(self._messages)] == self._messages
            ):
                return
            self._messages = []
            job = self._job
        if job is not None:
            self._app.backend.cancel(job)

    def _read(self, follow, deadline):
        try:
            job = self._app.prepare(follow, deadline=deadline)
            other = {**follow, "messages": [*follow["messages"][:-1], {"role": "user", "content": OTHER}]}
            # The engine keeps a state at the last whole block of the prompt,
            # which must not hold the placeholder.
            kept = shared(
                job.prompt_tokens, self._app.prepare(other, deadline=deadline).prompt_tokens
            )
            if not kept:
                return
            job.prompt_tokens = job.prompt_tokens[:kept]
            with self._lock:
                # Ended while it was prepared.
                if not self._messages:
                    return
                self._app.backend.submit(job)
                self._job = job
            while job.events.get()[0] not in ("done", "error"):
                pass
        except APIError:
            # Such as a conversation that fills the context: its next message
            # is refused on its own.
            pass
        finally:
            with self._lock:
                self._messages = self._job = None
