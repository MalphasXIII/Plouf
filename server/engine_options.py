"""The engine options a client may turn on and off (/v1/engine-options), kept
across starts. The engine reads each from its environment as it starts, so a
change takes a new engine. A variable the server itself was started with wins
over the kept choice, and locks its options."""

import json
import os
import tempfile
import threading
from dataclasses import dataclass

from install import paths

ON_OFF = (("0", "Off"), ("1", "On"))
# The family the choices were measured on (install/families.py), which the
# installer finds from a model's own configuration, never from its name.
MEASURED_FAMILY = "Qwen4-35B-A3B"
# The directory the engine keeps its tables' copies in; none, it makes none.
FOLIO_DIR = "PLOUF_FOLIO_DIR"


@dataclass(frozen=True)
class Option:
    name: str
    variable: str
    label: str
    description: str
    default: str
    choices: tuple = ON_OFF
    # What the option may bring, for the page; None until measured.
    gain: str | None = None
    # The bit it adds to a variable several options share.
    bit: int | None = None
    # For a choice made on Qwen4's measures, the value another family's engine
    # takes in its place: the one it had before the option existed.
    elsewhere: str | None = None


OPTIONS = (
    Option(
        "fast",
        "PLOUF_FAST",
        "Fastest measured settings",
        "Turns on together the settings measured fastest on Qwen4-35B-A3B "
        "oQ3h, one request at a time: the MTP layer, French draft words, "
        "two-step vocabulary heads and fewer rows checked. They choose "
        "Repeated text, Steadier choice of length and Finer proposal scores "
        "themselves. No effect on another model. Uses about 1 GB more.",
        "1",
        elsewhere="0",
    ),
    Option(
        "mtp_layer",
        "PLOUF_MTP_LAYER",
        "MTP layer",
        "Which version of the model's MTP layer helps guess the next word: "
        "the model's own, or one retrained with a rank 8 or a rank 32 LoRA, "
        "merged into it. It changes the speed: the model itself still chooses "
        "every word. Needs Fastest measured settings.",
        "32",
        (
            ("0", "Original"),
            ("8", "Retrained, rank 8"),
            ("32", "Retrained, rank 32"),
        ),
        elsewhere="0",
    ),
    Option(
        "lookup",
        "PLOUF_MULTI",
        "Repeated text",
        "What to propose when the last words were already written before: "
        "what followed the latest time, what followed most often, two "
        "different continuations at once, or the most frequent and another.",
        "1",
        (
            ("0", "Latest"),
            ("1", "Vote"),
            ("2", "Two continuations"),
            ("3", "Vote and another"),
        ),
        elsewhere="0",
    ),
    Option(
        "concurrent",
        "PLOUF_CONCURRENT",
        "Parallel GPU work",
        "Lets the GPU run computations that do not depend on each other at "
        "the same time.",
        "0",
        elsewhere="0",
    ),
    Option(
        "fuse_norm",
        "PLOUF_FUSE",
        "Merge expert sum and normalization",
        "Runs two small GPU steps of each layer as one.",
        "1",
        bit=1,
        elsewhere="0",
    ),
    Option(
        "fuse_route",
        "PLOUF_FUSE",
        "Merge expert selection",
        "Runs the three small GPU steps that choose the experts as one.",
        "0",
        bit=2,
        elsewhere="0",
    ),
    Option(
        "adaptive",
        "PLOUF_ADAPTIVE",
        "Adjust timings while writing",
        "Refines, from real cycles, what one more proposed word costs to "
        "check, which decides how many are. One request at a time only.",
        "0",
        elsewhere="0",
    ),
    Option(
        "smooth",
        "PLOUF_SMOOTH",
        "Steadier choice of length",
        "Decides how many proposed words to check from more of the latest "
        "cycles, so that one lucky cycle moves it less. The number is the "
        "latest cycle's weight.",
        "20",
        (("100", "Off"), ("50", "50 %"), ("30", "30 %"), ("20", "20 %")),
        elsewhere="100",
    ),
    Option(
        "prune",
        "PLOUF_PRUNE",
        "Sort proposals as they come",
        "Leaves out the weak proposed words of each cycle on the GPU, from "
        "their own scores. One request at a time only.",
        "1",
        elsewhere="0",
    ),
    Option(
        "scores",
        "PLOUF_SCORES",
        "Finer proposal scores",
        "Scores a second or third choice of word by what the ones before it "
        "left. Above temperature 0 only.",
        "1",
        elsewhere="0",
    ),
    Option(
        "folio",
        "PLOUF_FOLIO",
        "Folio",
        "Keeps on the SSD a copy of the model's word table in which each entry "
        "is whole, on one page, so that a lookup is one read instead of three. "
        "The words do not change. Qwen4-35B-A3B in MLX alone. "
        "Takes 13 GB, made once at the next start, in seconds, if it leaves "
        "20 GB free; turning it off deletes it.",
        "1",
        gain="+1.3 %",
        elsewhere="0",
    ),
    Option(
        "calibration",
        "PLOUF_RECALIBRATE",
        "Timings at start",
        "Check the kept timings, measure them all again, or use them unchecked.",
        "auto",
        (("auto", "Check"), ("1", "Measure again"), ("0", "Use as kept")),
    ),
    Option(
        "reread",
        "PLOUF_REREAD",
        "Read ahead between messages",
        "Reads the conversation again right after each answer, so that your "
        "next message is answered sooner. Another conversation ends it.",
        "1",
    ),
    Option(
        "stats",
        "PLOUF_STATS",
        "Detailed statistics",
        "Adds cycle times and the source of each accepted word to /status. "
        "One request at a time only.",
        "0",
    ),
)
BY_NAME = {option.name: option for option in OPTIONS}


class EngineOptions:
    def __init__(self, path=None, environ=os.environ):
        self._path = path or paths.DATA / "engine-options.json"
        # The copies of streamed tables (runtime/model/Folio.hpp).
        self._copies = self._path.parent / "folio"
        self._environ = environ
        self._lock = threading.Lock()
        self._kept = self._read()
        # The measured model's own variables (server/tuned.py), none until the
        # server knows the model it serves.
        self._tuned = {}
        self._layers = {}
        self._measured_family = True

    def serve(self, family):
        """Take the name of the served model's family: on another than the
        measured one, no option measured on it applies."""
        with self._lock:
            self._measured_family = family == MEASURED_FAMILY

    def _elsewhere(self, option):
        """The value `option` is held to for the served family, if any."""
        if self._measured_family or option.variable in self._environ:
            return None
        return option.elsewhere

    def tune(self, variables, layers=None):
        """Take `variables` while "fast" is on, and of `layers`, files of
        retrained MTP tensors, the one "mtp_layer" names. A variable the
        server was started with still wins over each."""
        with self._lock:
            self._tuned = dict(variables)
            self._layers = dict(layers or {})

    def _chosen(self):
        """The variables "fast" sets now."""
        if (
            not self._measured_family
            or not self._tuned
            or self._value(BY_NAME["fast"]) != "1"
        ):
            return {}
        variables = dict(self._tuned)
        layer = self._layers.get(self._value(BY_NAME["mtp_layer"]))
        if layer is not None:
            variables["PLOUF_MTP_WEIGHTS"] = str(layer)
        return {
            name: value
            for name, value in variables.items()
            if name not in self._environ
        }

    def _read(self):
        """The kept choices; those this version does not know are left out."""
        try:
            kept = json.loads(self._path.read_text())
        except (OSError, ValueError):
            return {}
        if not isinstance(kept, dict):
            return {}
        return {
            name: value
            for name, value in kept.items()
            if name in BY_NAME and self._holds(BY_NAME[name], value)
        }

    @staticmethod
    def _holds(option, value):
        return any(value == choice for choice, _ in option.choices)

    def _value(self, option):
        held = self._elsewhere(option)
        if held is not None:
            return held
        started = self._environ.get(option.variable)
        if started is None:
            return self._kept.get(option.name, option.default)
        if option.bit is not None:
            bits = int(started) if started.isdecimal() else 0
            return "1" if bits & option.bit else "0"
        # As the engine reads one that is no choice.
        return started if self._holds(option, started) else option.default

    def value(self, name):
        with self._lock:
            return self._value(BY_NAME[name])

    def describe(self):
        with self._lock:
            chosen = self._chosen()
            return [
                {
                    "name": option.name,
                    "label": option.label,
                    "description": option.description,
                    "choices": [
                        {"value": value, "label": label}
                        for value, label in option.choices
                    ],
                    "value": chosen.get(option.variable, self._value(option)),
                    "default": option.default,
                    "locked": option.variable in self._environ
                    or option.variable in chosen
                    or self._elsewhere(option) is not None,
                    # Off because the served model is of another family.
                    "other_model": self._elsewhere(option) is not None,
                    # "fast" sets it, not the way the server was started.
                    "chosen": option.variable in chosen,
                    "gain": option.gain,
                }
                for option in OPTIONS
            ]

    def environment(self):
        """What the next engine's environment adds to the server's."""
        with self._lock:
            values = {}
            for option in OPTIONS:
                if option.variable in self._environ:
                    continue
                value = self._value(option)
                if option.bit is not None:
                    bits = int(values.get(option.variable, "0"))
                    values[option.variable] = str(
                        bits | (option.bit if value == "1" else 0)
                    )
                elif value != "auto":
                    values[option.variable] = value
            copy = BY_NAME["folio"]
            if (
                self._value(copy) == "1"
                and self._measured_family
                and FOLIO_DIR not in self._environ
            ):
                values[FOLIO_DIR] = str(self._copies)
            return values | self._chosen()

    def update(self, changes):
        """Keep `changes`, values by option name, all or none; returns whether
        any value changed. Raises ValueError for one that cannot be."""
        with self._lock:
            for name, value in changes.items():
                option = BY_NAME.get(name)
                if option is None:
                    raise ValueError(f"{name} is not an engine option")
                if self._elsewhere(option) not in (None, value):
                    raise ValueError(f"{name} applies to {MEASURED_FAMILY} alone")
                if not self._holds(option, value):
                    raise ValueError(
                        f"{name} must be one of "
                        + ", ".join(f'"{choice}"' for choice, _ in option.choices)
                    )
                if option.variable in self._environ and value != self._value(option):
                    raise ValueError(
                        f"{name} is set by {option.variable}, which the server "
                        "was started with"
                    )
            changed = {
                name: value
                for name, value in changes.items()
                if value != self._value(BY_NAME[name])
            }
            if changed:
                kept = self._kept | changed
                self._write(kept)
                self._kept = kept
                if changed.get("folio") == "0":
                    paths.discard_folio(self._copies)
            return bool(changed)

    def _write(self, kept):
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", dir=self._path.parent, prefix=".engine-options-", delete=False
        ) as file:
            try:
                json.dump(kept, file, indent=2, sort_keys=True)
                file.close()
                os.replace(file.name, self._path)
            except BaseException:
                os.unlink(file.name)
                raise
