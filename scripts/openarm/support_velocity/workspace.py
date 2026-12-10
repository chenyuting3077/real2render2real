"""Locate the local experiment inputs and outputs for these replay scripts."""

from os import environ
from pathlib import Path


def local_repair_dir():
    path = environ.get("R2R2R_LOCAL_REPAIR_DIR")
    if not path:
        raise SystemExit("Set R2R2R_LOCAL_REPAIR_DIR to the experiment's local-repair directory.")
    directory = Path(path).expanduser().resolve()
    if not directory.is_dir():
        raise SystemExit(f"Experiment directory does not exist: {directory}")
    return directory


def support_velocity_dir():
    return local_repair_dir() / "support-velocity"
