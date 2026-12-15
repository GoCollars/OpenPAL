"""Resolve bundled names while preserving explicit filesystem paths."""

from pathlib import Path

TASKS = {"cat_context": "catmeows", "dog_behavior": "dogmove"}
ROOT = Path(__file__).parent / "tasks"


def task_path(value):
    if isinstance(value, str) and value in TASKS:
        return ROOT / f"{value}.yaml"
    return Path(value)


def split_path(value, adapter):
    if isinstance(value, str) and value in TASKS.values():
        if value != adapter:
            raise ValueError(f"Roster {value} does not match adapter {adapter}")
        return ROOT / f"{value}_split.json"
    return Path(value)
