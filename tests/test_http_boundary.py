"""What a failed request answers over HTTP: its refusals by kind, or a defect's ref that the log has."""

import logging

from fastapi.testclient import TestClient

from feedbax.contracts.refusal import Place, Refused, ValueMissing
from feedbax.host import HostClient
from feedbax.job_requests import JobConflict
from feedbax.web.app import create_app


def test_a_refusal_and_a_defect_cross_the_backends_http_boundary_in_their_forms(tmp_path, caplog):
    """Caught: a refusal answered without its record or with a status that does not follow its kind, a family not yet
    converted answered as a defect, a defect that shows the exception's text or leaves a ref the log does not have, and
    a body outside its route's contract answered as the user's refusal."""
    app = create_app(projects_dir=tmp_path, automatic_run="off", host=HostClient(tmp_path / "host", interpreter=None))

    def refused() -> None:
        raise Refused(ValueMissing(at=Place(pointer="/name")))

    def conflicted() -> None:
        raise JobConflict("The run is already queued.")

    def failed() -> None:
        raise RuntimeError("an internal sentence")

    for path, answer in (("/refused", refused), ("/conflicted", conflicted), ("/failed", failed)):
        app.add_api_route(path, answer, methods=["POST"])

    with TestClient(app) as client, caplog.at_level(logging.ERROR):
        answered = client.post("/refused")
        assert (answered.status_code, answered.json(), answered.headers["cache-control"]) == (
            422, {"refusals": [{"code": "value_missing", "at": {"pointer": "/name"}}]}, "no-store",
        )
        answered = client.post("/conflicted")
        assert (answered.status_code, answered.json()) == (
            409, {"refusals": [{"code": "job_conflict", "detail": "The run is already queued."}]},
        )
        defects = [client.post("/failed"), client.post("/api/studio/errors", json={"ref": 1})]

    for defect in defects:
        assert defect.status_code == 500 and defect.json().keys() == {"defect"}
        assert "an internal sentence" not in defect.text
        assert any(defect.json()["defect"] in record.getMessage() for record in caplog.records)
