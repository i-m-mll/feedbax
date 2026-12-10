"""Builders shared by the tests of trial set fields."""

from feedbax.contracts.model_document import ModelDocument
from feedbax.contracts.task_document import TaskDocument
from tests.support.document_train_pair import authored_documents, document_project


def intervention_fixture(attachments, variables):
    model = ModelDocument.model_validate({
        "step_seconds": 0.01,
        "ports": {
            "inputs": [{"id": "drive", "name": "drive", "type": {"shape": [2]}}],
            "outputs": [{"id": "command", "name": "command", "type": {"shape": [2]}}],
        },
        "interior": {
            "components": {"relay": {"kind": "leaf", "name": "Relay", "type": "feedbax.Input"}},
            "wires": {
                "in": {"source": {"owner": "inputs", "port": "drive"},
                       "target": {"owner": "component", "component": "relay", "port": "input"}},
                "out": {
                    "source": {"owner": "component", "component": "relay", "port": "output"},
                    "target": {"owner": "outputs", "port": "command"},
                    "attachments": attachments,
                },
            },
        },
    })
    task = TaskDocument.model_validate({
        "id": "task", "fixed_steps": 5,
        "variables": variables,
        "epochs": [{"id": "move", "name": "Move", "end": {"kind": "length", "length": {
            "kind": "literal", "value": 5, "unit": "st",
        }}}],
        "signals": [{
            "id": "drive", "name": "drive", "type": {"base": "real", "shape": [2]},
            "cells": [{"id": "drive", "first_epoch": "move", "last_epoch": "move", "value": {
                "kind": "call", "function": "vector",
                "args": [{"kind": "literal", "value": value} for value in (1.0, 2.0)],
            }}],
        }],
    })
    return model, task


def conditioned_project(sampling):
    authored = authored_documents()
    raw = document_project(authored)
    task = raw["documents"]["task"]["payload"]
    task["variables"]["trial-kind"] = {
        "label": "trial_kind", "type": {"base": "integer"},
        "value": "choice(0, 1, 2)",
    }
    placements = {}
    for kind, axis in enumerate(("reach", "hold")):
        bank = f"{axis}-bank"
        raw["documents"][bank] = {"label": "Document", "schema": "feedbax.set_document.v2", "payload": {
            "entries": {"first": {"label": "First"}, "second": {"label": "Second"}},
        }}
        placements[axis] = {
            "axis": {"set": bank}, "sampling": sampling,
            "condition": f"'trial-kind' == {kind}",
        }
    raw["steps"]["train"]["set_fields"] = placements
    return authored[0], raw


def bank_evaluate(seeds=1, *, fields="keep", **sweep):
    """The ``set_entries`` Evaluate ``baseline`` over ``seeds`` seeds, its step-wide Set use kept or replaced, and its
    sweep given ``sweep``'s members beside the seed axis."""
    from tests.support.compile_projects import set_entries

    raw = set_entries(2, seeds).model_dump(mode="json", by_alias=True, exclude_unset=True)
    baseline = raw["steps"]["baseline"]
    if fields != "keep":
        baseline["set_fields"] = fields
        if not fields:
            del baseline["set_fields"]
    for member, value in sweep.items():
        baseline["sweep"].setdefault(member, {}).update(value)
    return raw


def bank_axis(patches):
    return {"banked": {"optional": True, "label": "Bank", "values": {"on": {"label": "With bank", "patches": patches}}}}
