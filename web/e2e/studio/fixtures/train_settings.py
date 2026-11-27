"""Seed a Train step whose stored Adam optimizer holds a B1 that is not a number, as a hand-written file can."""

import json
from pathlib import Path

from feedbax.desktop.release import AppPaths
from tests.support.browser_seed_actions import HomeSeed, print_action
from tests.support.managed_train_fixture import managed_train_project

from web.e2e.studio.fixtures.canonical_evaluate import _seed


def seed_invalid_b1(home: str, project_id: str):
    raw = managed_train_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    seeded = _seed(home, project_id, raw)
    step = AppPaths.resolve(instance_root=Path(home)).web / "projects" / project_id / "steps/train.json"
    stored = json.loads(step.read_bytes())
    stored["base"]["inline"]["settings"]["optimizer"] = {"type": "adam", "b1": "text"}
    step.write_text(json.dumps(stored))
    return seeded


ACTIONS = {"seed-invalid-b1": HomeSeed(seed_invalid_b1, damage="Adam's B1 holds text")}


if __name__ == "__main__":
    print_action(ACTIONS)
