"""Builders shared by the tests of canonical evaluate admission."""

from feedbax.contracts.model_address import ModelAddress
from feedbax.persistence.canonical_evaluate import ROLLOUT_TYPE


def managed_evaluation_definition():
    from feedbax.contracts.project_sweep import model_field_path
    from tests.support.document_train_pair import authored_documents, document_project

    raw = document_project(authored_documents(), evaluation=True)
    baseline = raw["steps"]["baseline"]
    mass = model_field_path(ModelAddress.model_validate({
        "composites": [],
        "element": {"kind": "field", "parent": {"kind": "component", "id": "plant"}, "path": ["fields", "mass"]},
    }))
    sweep = {"axes": {"mass": {"values": {
        name: {"value": value, "patches": {mass: {"value": value}}}
        for name, value in (("nominal", 1), ("heavy", 2))
    }}}}
    raw["steps"].update(
        conditions=baseline | {"sweep": sweep},
        **{
            "unsupported-condition": baseline | {"base": {"inline": {
                "evaluation_type": ROLLOUT_TYPE,
                "params": baseline["base"]["inline"]["params"] | {
                    "variation": [{"path": "nodes.plant.params.damping", "op": "replace", "value": 1}],
                },
            }}},
            "unsupported": baseline | {
                "inputs": {"subject": {"step": "train", "checkpoint": {"best_by": "loss"}}},
            },
        },
    )
    return raw
