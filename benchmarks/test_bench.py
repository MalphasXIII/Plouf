import unittest
from unittest.mock import patch

import bench


def status(n):
    return dict(
        instance=dict(id="same", model="local/test"),
        active_requests=[],
        requests=dict(submitted=n),
        maximum_context_tokens=262144,
        metrics=dict(
            decode_wall_ms=500 * n,
            decode_output_tokens=50 * n,
            drafted_tokens=100 * n,
            accepted_draft_tokens=35 * n,
            capacity_failures=0,
            metal_failures=0,
        ),
    )


class TestBench(unittest.TestCase):
    def test_trial(self):
        reply = dict(usage=dict(prompt_tokens=20, completion_tokens=51))
        with patch.object(bench, "request", side_effect=[status(1), reply, status(2)]):
            result = bench.trial("test")
        self.assertEqual(result["tok_s"], 100)
        self.assertEqual(result["accept_pct"], 35)

    def test_overlap(self):
        with patch.object(bench, "request", side_effect=[status(1), {}, status(3)]):
            with self.assertRaises(ValueError):
                bench.trial("test")

    def test_restart(self):
        end = status(2)
        end["instance"]["id"] = "new"
        with self.assertRaises(ValueError):
            bench.measure(status(1), end)

    def test_bad_interval(self):
        for end in (0, 1):
            with self.assertRaises(ValueError):
                bench.measure(status(1), status(end))

    def test_ple(self):
        a, b = status(1), status(2)
        for i, s in enumerate((a, b), 1):
            s["streamed_table"] = dict(
                cache_bytes=500,
                decode=dict(
                    unique_rows=10 * i, hit_rows=7 * i, stage_ms=dict(total=5 * i)
                ),
            )
        result = bench.measure(a, b)
        self.assertEqual(result["ple_hit_pct"], 70)
        self.assertEqual(result["ple_stage_ms_per_token"], 0.1)
