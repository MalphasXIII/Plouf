"""Immutable program files and writable per-user data, for source or release."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGED = (ROOT / "release.json").is_file()


def data_directory(value):
    """The data directory PLOUF_DATA_DIR's `value` names, ~ and ~USER
    expanded; None for no value. A relative one, or one of a user who has no
    home, is refused: the models and the thinking key would move with each
    program's working directory."""
    if not value:
        return None
    path = Path(os.path.expanduser(value))
    if not path.is_absolute():
        raise SystemExit(
            f"error: PLOUF_DATA_DIR must be an absolute path, not {value!r}"
        )
    return path


_NAMED = data_directory(os.environ.get("PLOUF_DATA_DIR"))
_SUPPORT = Path.home() / "Library/Application Support/Plouf"
# The user's data, the thinking key and the models: the directory
# PLOUF_DATA_DIR names, else Application Support, where a source checkout
# keeps the key alone, its models in its tree.
DATA = _NAMED or _SUPPORT
MODELS = DATA / "models" if PACKAGED or _NAMED else ROOT / "install/models"
# The locks and serve records of the servers, which PLOUF_DATA_DIR never
# moves: every server, an upgrade (dev/tools/install.sh) and a source build see
# all of them, whatever data directory each runs with.
RUNTIME = _SUPPORT / "runtime" if PACKAGED else ROOT / "build/runtime"
# Whose each Hub cache pin is: the selection link its folder is named for
# (hub.pin_owner), recorded under that name by every models root of the user, a
# source checkout's too, so that one can tell another's that went
# (hub.release). PLOUF_DATA_DIR never moves it.
PIN_OWNERS = _SUPPORT / "pin-owners"
PYTHON = ROOT / ("python/bin/python3" if PACKAGED else ".venv/bin/python")
BINARY = ROOT / ("engine/plouf" if PACKAGED else "build/plouf")
# Folio's copies of the streamed tables (runtime/model/Folio.hpp).
FOLIO = DATA / "folio"


def discard_folio(directory=None):
    """Delete Folio's copies and return the bytes they took. An engine that
    reads one keeps it open until it ends, and one that needs a copy makes it
    again at its start."""
    freed = 0
    for path in (directory or FOLIO).glob("*.folio"):
        try:
            size = path.stat().st_size
            path.unlink()
        except OSError:
            continue
        freed += size
    return freed
