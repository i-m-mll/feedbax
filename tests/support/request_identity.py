"""Builders shared by the tests of request identity."""

from __future__ import annotations

from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.request_specs import DocumentTrainingRequestSpec
from feedbax.planner.project_plan import compile_project
from tests.support.managed_train_fixture import managed_train_project


def managed_train():
    plan = compile_project(managed_train_project())
    (data,) = plan.requests.values()
    spec = decode_request(data, plan.documents.__getitem__).spec
    assert isinstance(spec, DocumentTrainingRequestSpec)
    return spec
