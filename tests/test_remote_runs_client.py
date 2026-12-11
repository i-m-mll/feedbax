"""A project backend's requests reach the app's owner of machines with their text intact."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from fastapi import FastAPI

from feedbax.contracts.refusal import Refused
from feedbax.contracts.jobs import RemoteQuoteRequest, StudioMachineQuoteRow, StudioSavedTrainKey
from feedbax.desktop.remote_control import RemoteRunsClient, register_remote_runs_control
from feedbax.jobs import JobConflict
from tests.support.uvicorn_thread import serving

LABEL = "Hold adversary · A, random window · 20261207"


class _EchoOwner:
    """Refuses every quote with the label it received."""

    def quote_machine(self, body: RemoteQuoteRequest):
        raise JobConflict(body.rows[0].label)


def test_a_quote_carries_a_non_ascii_label_to_the_owner():
    app = FastAPI()
    register_remote_runs_control(app, _EchoOwner(), lambda: None)
    with TemporaryDirectory(prefix="fbx-", dir="/tmp") as short, serving(app, uds=str(address := Path(short) / "s.sock")):
        request = RemoteQuoteRequest(
            project="project", target="machine", environment=None,
            rows=[StudioMachineQuoteRow(key=StudioSavedTrainKey(variant="default", step="train", row="default"), label=LABEL, axes={})],
        )
        with pytest.raises(Refused) as refused:
            RemoteRunsClient(address).quote_machine(request)
    (conflict,) = refused.value.refusals
    assert (conflict.code, conflict.detail) == ("job_conflict", LABEL)
