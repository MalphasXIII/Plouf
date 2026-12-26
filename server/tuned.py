"""The settings measured on one model file and turned on for it alone
(engine_options, "fast"): the MTP layer beside the DFlash2 draft, French words
in the draft's vocabulary, vocabulary heads that screen at 2 bits before they
compute at 6, and draft rows left out under a fixed estimate.

The screen's margins were measured word by word on this checkpoint's own
hidden states. On another's they would let words be missed unseen, so a model
is recognized by the bytes of its configuration and of its vocabulary head."""

import hashlib
import json
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Jundot/Qwen4-35B-A3B-oQ3h-mtp
CONFIG_SHA256 = "6d798fb8168154716819440c871ea4e663086dcc830caf1b39501c6848460069"
HEAD_SHA256 = "d9910f123089a69026edc13381206af11571ab5161f31cbb622440a29a7b275e"
HEAD_TENSORS = tuple(
    f"language_model.lm_head.{part}" for part in ("weight", "scales", "biases")
)
# The mean energy of each of the head's 2,048 inputs, and for each word the
# screen's bias, then for each its error's spread; fp32.
ENERGY = HERE / "qwen4-35b-oq3h-energy.bin"
BOUNDS = HERE / "qwen4-35b-oq3h-bounds.bin"
FRENCH = HERE / "french-tokens.bin"
# The MTP layer's retrained tensors, by the rank of the LoRA merged into them
# (engine_options, "mtp_layer").
MTP_LAYERS = {
    "8": HERE / "qwen4-35b-oq3h-mtp-r8.safetensors",
    "32": HERE / "qwen4-35b-oq3h-mtp-r32.safetensors",
}


def _tensors(path):
    """The byte range in `path` of each tensor it holds, by name."""
    with path.open("rb") as file:
        length = struct.unpack("<Q", file.read(8))[0]
        if length > 100 << 20:
            raise ValueError(f"{path.name} has no safetensors header")
        header = json.loads(file.read(length))
    return {
        name: (
            8 + length + entry["data_offsets"][0],
            8 + length + entry["data_offsets"][1],
        )
        for name, entry in header.items()
        if name != "__metadata__"
    }


def recognizes(model_root):
    """Whether the model prepared in `model_root` is the measured one."""
    root = Path(model_root)
    try:
        config = (root / "config.json").read_bytes()
        if hashlib.sha256(config).hexdigest() != CONFIG_SHA256:
            return False
        places = {}
        for path in sorted((root / "target").glob("*.safetensors")):
            for name, span in _tensors(path).items():
                if name in HEAD_TENSORS:
                    places[name] = (path, span)
        digest = hashlib.sha256()
        for name in HEAD_TENSORS:
            path, (begin, end) = places[name]
            with path.open("rb") as file:
                file.seek(begin)
                while begin < end:
                    block = file.read(min(end - begin, 16 << 20))
                    if not block:
                        return False
                    digest.update(block)
                    begin += len(block)
        return digest.hexdigest() == HEAD_SHA256
    except (OSError, ValueError, KeyError, TypeError, AttributeError, struct.error):
        return False


def settings():
    """The engine's variables for the measured model, served one request at a
    time without a loop adapter, as it was measured."""
    return {
        "PLOUF_MTP": "30",
        "PLOUF_SHARP": "1.75",
        "PLOUF_ROWS": "8",
        "PLOUF_FLOOR": "0.10",
        "PLOUF_FRENCH": "1",
        "PLOUF_FRENCH_LIST": str(FRENCH),
        "PLOUF_HEAD_SCREEN": "2048:128:5",
        "PLOUF_HEAD_ENERGY": str(ENERGY),
        "PLOUF_HEAD_BOUNDS": str(BOUNDS),
        "PLOUF_HEAD_DRAW": "1",
        "PLOUF_DRAFT_SCREEN": "1024",
        # The three choices below were off when it was measured.
        "PLOUF_MULTI": "0",
        "PLOUF_SCORES": "0",
        "PLOUF_SMOOTH": "100",
    }
