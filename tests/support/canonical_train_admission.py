"""Builders shared by the tests of canonical train admission."""

from feedbax.contracts.studio_project import StudioProjectCreateFiles
from feedbax.planner.project_plan import RunKey
from tests.support.managed_train_fixture import managed_stored_train_payload


def saved_step(folders, snapshot, name, step):
    return folders.create_files(
        snapshot.project_id,
        StudioProjectCreateFiles.model_validate(
            {
                "revision": snapshot.revision,
                "files": [{"kind": "step", "id": name, "step": step}],
            }
        ),
    ).snapshot


CHAIN_UPDATES = 4


def saved_chain(folders, *, updates=CHAIN_UPDATES, every=2):
    """A saved prefix Train of ``updates`` updates with a checkpoint every ``every``, and a child continuing it."""
    snapshot = folders.new("saved-chain").snapshot
    payload = managed_stored_train_payload(batches=updates)
    payload["settings"]["optimizer"] = {"type": "adam", "learning_rate": {"type": "constant_schedule", "value": 0.002}}
    payload["training_config"]["checkpoints"] = [{"every": every}]
    snapshot = saved_step(
        folders,
        snapshot,
        "prefix",
        {
            "label": "Train",
            "kind": "train",
            "base": {"inline": payload},
        },
    )
    snapshot = saved_step(
        folders,
        snapshot,
        "child",
        {
            "label": "Train",
            "kind": "train",
            "base": {"step": "prefix"},
            "inputs": {"checkpoint": {"step": "prefix", "checkpoint": "last"}},
            "deltas": [
                {
                    "layer_id": "initialize",
                    "patches": [
                        {
                            "path": "checkpoint_initialization",
                            "op": "add",
                            "value": "initialize_from",
                        },
                        {"path": "seed", "op": "add", "value": 7},
                        {
                            "path": "settings.optimizer.learning_rate.value",
                            "value": 0.0005,
                        },
                    ],
                }
            ],
        },
    )
    prefix = RunKey("default", "prefix", "default")
    child = RunKey("default", "child", "default")
    reviewed = folders.read_plan(snapshot.project_id, revision=snapshot.revision)
    assert not reviewed.plan.diagnostics, reviewed.plan.diagnostics
    return reviewed, prefix, child
