"""Prepare and reopen the browser proof's real Project folder."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from feedbax.contracts.project_io import dump_text_project
from feedbax.contracts.project_io import load_text_project
from tests.support.browser_seed_actions import FolderSeed, NonSeed
from tests.support.managed_train_fixture import managed_train_project
from tests.support.saved_project import save_project
from tests.support.application_registry import application_regions


def seed(root: Path) -> None:
    project = managed_train_project()
    root.mkdir(parents=True)
    save_project(root, project)


def read(root: Path) -> None:
    reopened = load_text_project(root)
    train = reopened.project.steps["train"].base.inline
    print(json.dumps({"revision": reopened.revision, "batch": train["training_config"]["batch_size"]}))


def write_batch(root: Path, batch: str) -> None:
    """Rewrite the Train step's file with another batch size, as an editor outside Studio would, in one rename."""
    text = load_text_project(root)
    text.project.steps["train"].base.inline["training_config"]["batch_size"] = int(batch)
    path = root / "steps" / "train.json"
    written = dump_text_project(text.project, text.configuration, registries=application_regions())[str(path.relative_to(root))]
    staging = path.with_name(path.name + ".outside")
    staging.write_bytes(written)
    os.replace(staging, path)


ACTIONS = {
    "seed": FolderSeed(seed),
    "read": NonSeed(read, "reads the existing project after the browser edits it"),
    "write-batch": NonSeed(write_batch, "changes the existing project from outside Studio"),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=ACTIONS)
    parser.add_argument("root", type=Path)
    parser.add_argument("arguments", nargs="*")
    args = parser.parse_args()
    ACTIONS[args.action].command(args.root, *args.arguments)
