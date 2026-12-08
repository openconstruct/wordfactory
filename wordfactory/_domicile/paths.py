"""Minimal path constants required by vendored Domicile tools not enabled here."""
from pathlib import Path

_UNAVAILABLE = Path(__file__).resolve().parent / "_disabled"
BGTASK_DIR = _UNAVAILABLE / "bgtasks"
WAKEUP_CONFIG = _UNAVAILABLE / "wakeup.json"
COMPACT_REQUEST = _UNAVAILABLE / "compact-request"
