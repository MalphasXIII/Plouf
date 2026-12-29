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
                "PLOUF_FAST": "1",
                "PLOUF_MTP_LAYER": "32",
                "PLOUF_MULTI": "1",
                "PLOUF_CONCURRENT": "0",
                "PLOUF_FUSE": "1",
                "PLOUF_ADAPTIVE": "0",
                "PLOUF_SMOOTH": "20",
                "PLOUF_PRUNE": "1",
                "PLOUF_SCORES": "1",
                "PLOUF_REREAD": "1",
                "PLOUF_STATS": "0",
                "PLOUF_FOLIO": "1",
                "PLOUF_FOLIO_DIR": str(self.path.parent / "folio"),
            },
        )
        self.assertEqual(
            self.values(options), {option.name: option.default for option in OPTIONS}
        )

    def test_no_choice_measured_on_qwen4_reaches_another_family(self):
        self.options().update({"lookup": "3", "fuse_route": "1", "stats": "1"})
        options = self.options()
        options.tune({"PLOUF_MTP": "30", "PLOUF_HEAD_SCREEN": "2048:128:5"}, {"32": "x"})
        for family in ("Qwen3.8-27B", "Qwen3.6-35B-A3B", "Flint", "Inkling-2-Mini"):
            options.serve(family)
            self.assertEqual(
                options.environment(),
                {
                    "PLOUF_FAST": "0",
                    "PLOUF_MTP_LAYER": "0",
                    "PLOUF_MULTI": "0",
                    "PLOUF_CONCURRENT": "0",
                    "PLOUF_FUSE": "0",
                    "PLOUF_ADAPTIVE": "0",
                    "PLOUF_SMOOTH": "100",
                    "PLOUF_PRUNE": "0",
                    "PLOUF_SCORES": "0",
                    "PLOUF_REREAD": "1",
                    "PLOUF_STATS": "1",
                    "PLOUF_FOLIO": "0",
                },
            )
            with self.assertRaises(ValueError):
                options.update({"lookup": "1"})
        held = {o["name"] for o in options.describe() if o["other_model"]}
        self.assertEqual(held, {o.name for o in OPTIONS} - {"calibration", "reread", "stats"})
        # The choices kept for Qwen4 come back with it.
        options.serve("Qwen4-35B-A3B")
        self.assertEqual(options.environment()["PLOUF_MULTI"], "3")
        self.assertEqual(options.environment()["PLOUF_MTP"], "30")

    def test_a_change_is_kept_for_the_next_server(self):
        self.assertTrue(
            self.options().update(
                {"lookup": "2", "fuse_route": "1", "calibration": "0"}
            )
        )
        environment = self.options().environment()
        self.assertEqual(environment["PLOUF_MULTI"], "2")
        self.assertEqual(environment["PLOUF_FUSE"], "3")
        self.assertEqual(environment["PLOUF_RECALIBRATE"], "0")
        self.assertFalse(self.options().update({"lookup": "2"}))
        self.assertEqual([p.name for p in self.path.parent.iterdir()], [self.path.name])

    def test_turning_the_folio_off_deletes_it_alone(self):
        tables = self.path.parent / "folio"
        tables.mkdir(parents=True)
        for name in ("one.folio", "one.folio.partial", "other"):
            (tables / name).write_text("x")
        options = self.options()
        options.update({"lookup": "2"})
        self.assertEqual(len(list(tables.iterdir())), 3)
        options.update({"folio": "0"})
        self.assertEqual({p.name for p in tables.iterdir()}, {"one.folio.partial", "other"})
        self.assertNotIn("PLOUF_FOLIO_DIR", options.environment())
        # A directory the server was started with is the caller's own.
        options = self.options(PLOUF_FOLIO_DIR="/elsewhere")
        options.update({"folio": "1"})
        self.assertNotIn("PLOUF_FOLIO_DIR", options.environment())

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

    def test_fast_sets_the_measured_variables_and_gives_them_back(self):
        measured = {"PLOUF_MTP": "30", "PLOUF_MULTI": "0", "PLOUF_FLOOR": "0.10"}
        options = self.options(PLOUF_FLOOR="0.2")
        self.assertNotIn("PLOUF_MTP", options.environment())
        options.tune(measured)
        environment = options.environment()
        self.assertEqual(
            (environment["PLOUF_MTP"], environment["PLOUF_MULTI"]), ("30", "0")
        )
        # The variable the server was started with wins.
        self.assertNotIn("PLOUF_FLOOR", environment)
        shown = {option["name"]: option for option in options.describe()}
        self.assertEqual(
            (
                shown["lookup"]["value"],
                shown["lookup"]["locked"],
                shown["lookup"]["chosen"],
            ),
            ("0", True, True),
        )
        self.assertFalse(shown["fast"]["locked"])
        self.assertTrue(options.update({"fast": "0"}))
        environment = options.environment()
        self.assertNotIn("PLOUF_MTP", environment)
        self.assertEqual(environment["PLOUF_MULTI"], "1")

    def test_the_mtp_layer_chosen_is_the_file_the_engine_reads(self):
        layers = {"8": Path("/r8"), "32": Path("/r32")}
        options = self.options()
        self.assertNotIn("PLOUF_MTP_WEIGHTS", options.environment())
        options.tune({"PLOUF_MTP": "30"}, layers)
        self.assertEqual(options.environment()["PLOUF_MTP_WEIGHTS"], "/r32")
        options.update({"mtp_layer": "8"})
        self.assertEqual(options.environment()["PLOUF_MTP_WEIGHTS"], "/r8")
        options.update({"mtp_layer": "0"})
        self.assertNotIn("PLOUF_MTP_WEIGHTS", options.environment())
        options.update({"mtp_layer": "32", "fast": "0"})
        self.assertNotIn("PLOUF_MTP_WEIGHTS", options.environment())
        own = self.options(PLOUF_MTP_WEIGHTS="/mine")
        own.tune({"PLOUF_MTP": "30"}, layers)
        self.assertNotIn("PLOUF_MTP_WEIGHTS", own.environment())

    def test_a_server_started_without_fast_keeps_it_off(self):
        options = self.options(PLOUF_FAST="0")
        options.tune({"PLOUF_MTP": "30"})
        self.assertNotIn("PLOUF_MTP", options.environment())

    def test_a_bad_change_keeps_nothing(self):
        options = self.options()
        for changes in (
            {"stats": "1", "lookup": "9"},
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
                self.assertEqual(self.values(self.options())["lookup"], "1")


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

    @staticmethod
    def lookup(answer):
        return next(o["value"] for o in answer["options"] if o["name"] == "lookup")

    def test_a_change_restarts_the_engine_once(self):
        status, answer = self.request("POST", {"lookup": "2"})
        self.assertEqual((status, answer["restarting"]), (202, True))
        self.assertEqual(self.restarts, ["new engine options"])
        status, answer = self.request("POST", {"lookup": "2"})
        self.assertEqual(
            (status, answer["restarting"], answer["pending"]), (200, False, False)
        )
        self.assertEqual(len(self.restarts), 1)
        status, answer = self.request("GET")
        self.assertEqual((status, self.lookup(answer)), (200, "2"))

    def test_a_busy_engine_changes_nothing(self):
        backend = self.server.app.backend
        backend.active[1] = object()
        self.addCleanup(backend.active.clear)
        status, answer = self.request("POST", {"lookup": "2"})
        self.assertEqual((status, answer["error"]["code"]), (409, "engine_busy"))
        backend.active.clear()
        self.assertEqual(self.lookup(self.request("GET")[1]), "1")
        self.assertEqual(self.restarts, [])

    def test_a_value_that_is_no_choice_is_refused(self):
        self.assertEqual(self.request("POST", {"lookup": "9"})[0], 400)
        self.assertEqual(self.restarts, [])


if __name__ == "__main__":
    unittest.main()
