"""Builders shared by the tests of request identity."""

from __future__ import annotations

from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.request_specs import DocumentTrainingRequestSpec
from feedbax.planner.project_plan import compile_project
from tests.support.managed_train_fixture import managed_train_project
from tests.support.application_registry import application_registries


def managed_train():
    plan = compile_project(managed_train_project(), application_registries())
    (data,) = plan.requests.values()
    spec = decode_request(data, plan.documents.__getitem__).spec
    assert isinstance(spec, DocumentTrainingRequestSpec)
    return spec
