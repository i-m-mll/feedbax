"""Operations asked of an app's table without the wire."""

from __future__ import annotations

import re

from pydantic import BaseModel

from feedbax.web.operations import invoke

_PATH = re.compile(r"/api/(?:projects/(?P<project>[^/]+)/)?op/(?P<id>\w+)")


def invoked(client, path: str, body: dict) -> BaseModel:
    """The record operation ``path`` of the app ``client`` serves answers for ``body``, as its handler returned it.

    The wire leaves out each tag that has a default and was not stated, which the page's reader fills in; a test that
    reads a record of its own models back asks the operation, which has no wire to leave it out of.
    """
    named = _PATH.fullmatch(path)
    if named is None:
        raise ValueError(f"{path} is not an operation path")
    backend = client.app.state
    operation = backend.operations[named["id"]]
    return invoke(backend, operation.id, operation.request.model_validate(body), project=named["project"])
