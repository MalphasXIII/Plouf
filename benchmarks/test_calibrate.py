import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bench
import calibrate


class Calibration(unittest.TestCase):
    def test_histogram(self):
        def sample(n):
            return dict(
                widths=[dict(ms=n * 30, cycles=n)],
                phases=[],
                sources={},
                cycle_ms_ceil=[0] * 30 + [n],
            )

        d = bench.telemetry(sample(2), sample(5))
        self.assertEqual((d["cycles"], d["mean_ms"], d["p95_ms"]), (3, 30, 30))

    def test_histogram_edges(self):
        def sample(hist):
            return dict(widths=[], phases=[], sources={}, cycle_ms_ceil=hist)

        empty = sample([0] * 257)
        d = bench.telemetry(empty, sample([50, 45] + [0] * 254 + [5]))
        self.assertEqual((d["p50_ms"], d["p95_ms"], d["p99_ms"]), (0, 1, ">255"))
        with self.assertRaises(ValueError):
            bench.telemetry(empty, sample([1]))

    def test_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "runs"
            args = [
                "bench",
                "--model",
                tmp,
                "--out",
                str(out),
                "--profiles",
                "code",
                "--compare",
                "adaptive",
                "--runs",
                "2",
                "--grid",
                "--reverse",
            ]
            with (
                patch.object(sys, "argv", args),
                patch.object(calibrate, "server", lambda *_: contextlib.nullcontext()),
                patch.object(
                    bench, "trial", side_effect=lambda *a, **k: {"tok_s": 100}
                ) as trial,
                contextlib.redirect_stdout(io.StringIO()) as result,
            ):
                calibrate.main()
            self.assertEqual(trial.call_count, 72)
            self.assertEqual(len(json.loads(result.getvalue())), 12)
            rows = [json.loads(line) for line in out.read_text().splitlines()]
            self.assertEqual(len(rows), 48)
            self.assertEqual(rows[0]["mode"], "adaptive")
            self.assertEqual({r["seed"] for r in rows}, {1, 2})

    def test_budget(self):
        self.assertFalse(calibrate.settings(0, "off")["enable_thinking"])
        self.assertEqual(calibrate.settings(0.4, "128")["thinking_token_budget"], 128)
        self.assertEqual(calibrate.settings(0.4, "free")["thinking_token_budget"], -1)
