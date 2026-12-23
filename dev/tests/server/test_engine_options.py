"""GET and POST /v1/engine-options: the options a client turns on and off, kept
in a file, and what each engine's environment takes of them."""

import http.client
import json
import tempfile
import unittest
from pathlib import Path

from dev.tests.server_fixtures import FakeRuntime, HarnessTestCase
from server.engine_options import OPTIONS, EngineOptions


class EngineOptionsTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "data" / "engine-options.json"

    def options(self, **environ):
        return EngineOptions(self.path, environ)

    def values(self, options):
        return {option["name"]: option["value"] for option in options.describe()}

    def test_the_defaults(self):
        options = self.options()
        self.assertEqual(
            options.environment(),
            {
                "PLOUF_MULTI": "1",
                "PLOUF_CONCURRENT": "0",
                "PLOUF_FUSE": "1",
                "PLOUF_ADAPTIVE": "0",
                "PLOUF_SMOOTH": "20",
                "PLOUF_PRUNE": "1",
                "PLOUF_SCORES": "1",
                "PLOUF_FRENCH": "0",
                "PLOUF_REREAD": "1",
                "PLOUF_STATS": "0",
            },
        )
        self.assertEqual(
            self.values(options), {option.name: option.default for option in OPTIONS}
        )

    def test_a_change_is_kept_for_the_next_server(self):
        self.assertTrue(
            self.options().update({"lookup": "2", "fuse_route": "1", "calibration": "0"})
        )
        environment = self.options().environment()
        self.assertEqual(environment["PLOUF_MULTI"], "2")
        self.assertEqual(environment["PLOUF_FUSE"], "3")
        self.assertEqual(environment["PLOUF_RECALIBRATE"], "0")
        self.assertFalse(self.options().update({"lookup": "2"}))
        self.assertEqual([p.name for p in self.path.parent.iterdir()], [self.path.name])

    def test_french_words_come_with_their_list(self):
        self.assertNotIn("PLOUF_FRENCH_LIST", self.options().environment())
        self.options().update({"french": "1"})
        environment = self.options().environment()
        self.assertEqual(environment["PLOUF_FRENCH"], "1")
        tokens = Path(environment["PLOUF_FRENCH_LIST"]).read_bytes()
        self.assertTrue(tokens and len(tokens) % (4 * 64) == 0)
        self.assertIn(
            "PLOUF_FRENCH_LIST", self.options(PLOUF_FRENCH="1").environment()
        )

    def test_a_variable_of_the_server_wins_and_locks(self):
        self.options().update({"lookup": "2", "fuse_norm": "1"})
        options = self.options(PLOUF_MULTI="1", PLOUF_FUSE="2")
        self.assertNotIn("PLOUF_MULTI", options.environment())
        self.assertNotIn("PLOUF_FUSE", options.environment())
        values = self.values(options)
        self.assertEqual(
            (values["lookup"], values["fuse_norm"], values["fuse_route"]),
            ("1", "0", "1"),
        )
        self.assertEqual(
            [option["name"] for option in options.describe() if option["locked"]],
            ["lookup", "fuse_norm", "fuse_route"],
        )
        with self.assertRaises(ValueError):
            options.update({"lookup": "0"})

    def test_a_bad_change_keeps_nothing(self):
        options = self.options()
        for changes in (
            {"stats": "1", "lookup": "3"},
            {"stats": "1", "turbo": "1"},
            {"stats": 1},
            {"stats": True},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                options.update(changes)
        self.assertFalse(self.path.exists())

    def test_a_file_it_cannot_use_leaves_the_defaults(self):
        self.path.parent.mkdir()
        for text in ("", "[]", '{"lookup": 2, "turbo": "1"}'):
            with self.subTest(text=text):
                self.path.write_text(text)
                self.assertEqual(self.values(self.options())["lookup"], "0")


class EngineOptionsRouteTests(HarnessTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.runtime = FakeRuntime()
        self.restarts = self.runtime.restarts
        self.server = self.harness(self.runtime).server
        self.server.engine_options = EngineOptions(
            Path(directory.name) / "options.json", {}
        )

    def request(self, method, body=None):
        connection = http.client.HTTPConnection(*self.server.server_address, timeout=3)
        self.addCleanup(connection.close)
        connection.request(
            method,
            "/v1/engine-options",
            None if body is None else json.dumps(body),
            {"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        return response.status, json.loads(response.read())

    def test_a_change_restarts_the_engine_once(self):
        status, answer = self.request("POST", {"lookup": "2"})
        self.assertEqual((status, answer["restarting"]), (202, True))
        self.assertEqual(self.restarts, ["new engine options"])
        status, answer = self.request("POST", {"lookup": "2"})
        self.assertEqual((status, answer["restarting"], answer["pending"]), (200, False, False))
        self.assertEqual(len(self.restarts), 1)
        status, answer = self.request("GET")
        self.assertEqual((status, answer["options"][0]["value"]), (200, "2"))

    def test_a_busy_engine_changes_nothing(self):
        backend = self.server.app.backend
        backend.active[1] = object()
        self.addCleanup(backend.active.clear)
        status, answer = self.request("POST", {"lookup": "2"})
        self.assertEqual((status, answer["error"]["code"]), (409, "engine_busy"))
        backend.active.clear()
        self.assertEqual(self.request("GET")[1]["options"][0]["value"], "0")
        self.assertEqual(self.restarts, [])

    def test_a_value_that_is_no_choice_is_refused(self):
        self.assertEqual(self.request("POST", {"lookup": "9"})[0], 400)
        self.assertEqual(self.restarts, [])


if __name__ == "__main__":
    unittest.main()
