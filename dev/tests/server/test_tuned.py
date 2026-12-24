"""Which model the fastest measured settings are for (server/tuned.py)."""

import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from server import tuned


class TunedTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "target").mkdir()
        self.config = b"{}"
        self.write([b"weight", b"scales", b"biases"])

    def write(self, parts):
        (self.root / "config.json").write_bytes(self.config)
        header, at = {"__metadata__": {"format": "mlx"}}, 0
        for name, data in zip(tuned.HEAD_TENSORS, parts):
            header[name] = {
                "dtype": "U8",
                "shape": [len(data)],
                "data_offsets": [at, at + len(data)],
            }
            at += len(data)
        text = json.dumps(header).encode()
        (self.root / "target/model.safetensors").write_bytes(
            struct.pack("<Q", len(text)) + text + b"".join(parts)
        )

    def recognized(self):
        with (
            mock.patch.object(
                tuned, "CONFIG_SHA256", hashlib.sha256(b"{}").hexdigest()
            ),
            mock.patch.object(
                tuned, "HEAD_SHA256", hashlib.sha256(b"weightscalesbiases").hexdigest()
            ),
        ):
            return tuned.recognizes(self.root)

    def test_the_measured_model_is_recognized(self):
        self.assertTrue(self.recognized())

    def test_another_head_or_configuration_is_not(self):
        self.write([b"weighT", b"scales", b"biases"])
        self.assertFalse(self.recognized())
        self.config = b"{ }"
        self.write([b"weight", b"scales", b"biases"])
        self.assertFalse(self.recognized())

    def test_a_model_that_cannot_be_read_so_is_not(self):
        path = self.root / "target/model.safetensors"
        for data in (
            b"",
            b"short",
            struct.pack("<Q", 5) + b"[1,2]",
            struct.pack("<Q", 2) + b"{}",
        ):
            with self.subTest(data=data):
                path.write_bytes(data)
                self.assertFalse(self.recognized())
        path.unlink()
        self.assertFalse(self.recognized())
        self.assertFalse(tuned.recognizes(self.root / "absent"))

    def test_the_files_it_names_are_there_and_whole(self):
        settings = tuned.settings()
        self.assertEqual(Path(settings["PLOUF_HEAD_ENERGY"]).stat().st_size, 2048 * 4)
        self.assertEqual(Path(settings["PLOUF_HEAD_BOUNDS"]).stat().st_size, 248320 * 8)
        self.assertGreater(Path(settings["PLOUF_FRENCH_LIST"]).stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
