"""The authoring command can select a registry or authored document family."""

import json

from feedbax.contracts.figure_document import STORED_FIGURE_DOCUMENT_SCHEMA_ID
from tests.support.commands import command


def test_describe_selects_current_registry_and_document_family(tmp_path, backend_at):
    state = backend_at(tmp_path)
    code, out, _ = command(state, "describe", "registry:operations")
    assert code == 0
    assert {"feedbax.aligned_velocity", "feedbax.summarize"} <= {
        item["key"] for item in json.loads(out)["entries"]
    }
    code, out, _ = command(state, "describe", STORED_FIGURE_DOCUMENT_SCHEMA_ID)
    assert code == 0
    assert json.loads(out)["schema_id"] == STORED_FIGURE_DOCUMENT_SCHEMA_ID

    code, out, err = command(state, "describe", "receipt")
    assert code == 2
    assert not out
    assert "receipt" in err
