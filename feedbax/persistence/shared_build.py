"""What the launches built in one admission share."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping
from typing import Any

from feedbax.contracts.effective_success import RequestObject
from feedbax.contracts.model_input import (
    DOCUMENT_INPUT_MEDIA_TYPES,
    DocumentInput,
    decode_document_input,
    document_input_object,
)
from feedbax.contracts.request_identity import DecodedRequest, decode_request, restore_request
from feedbax.contracts.request_refs import ContentRef, RequestId, RequestInputs
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider, RootedImports
from feedbax.persistence.effective_success import request_object


class SharedBuild:
    """The reads and writes that the launches built together share: each request decoded once, each document input
    decoded and validated once, each check of a value they share made once, and every object they import stored once
    and retained in one Store transaction at `commit`.

    ``planned`` requests are a compile's own and are restored without encoding them again; others are decoded and
    checked.
    """

    def __init__(self, store: ImmutableArtifactBlobProvider, documents: Mapping[str, bytes], *, planned: bool):
        self.store = store
        self.documents = documents
        self.planned = planned
        self.imports = RootedImports(store)
        self._requests: dict[RequestId, tuple[DecodedRequest, dict[str, bytes]]] = {}
        self._inputs: dict[tuple[str, str | None], DocumentInput] = {}
        self._once: dict[Hashable, Any] = {}

    def request(self, request_id: RequestId, data: bytes) -> tuple[DecodedRequest, Mapping[str, bytes]]:
        """The decoded request ``request_id`` and the documents it reads, by digest."""
        if (known := self._requests.get(request_id)) is None:
            read: dict[str, bytes] = {}

            def read_document(digest: str) -> bytes:
                read[digest] = raw = self.documents[digest]
                return raw

            decoded = (
                restore_request(request_id, data, read_document) if self.planned else decode_request(data, read_document)
            )
            known = self._requests[request_id] = decoded, read
        return known

    def document_input(self, content: ContentRef) -> DocumentInput:
        """The document input ``content`` names, decoded and validated once."""
        key = content.sha256, content.media_type
        if (value := self._inputs.get(key)) is None:
            value = self._inputs[key] = decode_document_input(content, self.documents[document_input_object(content).sha256])
        return value

    def store_document_inputs(self, inputs: RequestInputs) -> None:
        """Retain the authored bytes of the direct document inputs of ``inputs``."""
        for members in inputs.values():
            for member in members:
                content = member.reference
                if not isinstance(content, ContentRef) or content.media_type not in DOCUMENT_INPUT_MEDIA_TYPES:
                    continue
                self.document_input(content)
                exact = document_input_object(content)
                if self.imports.add(self.documents[exact.sha256], "project-document-input") != exact:
                    raise ValueError("Planned document input differs from its immutable reference")

    def request_object(self, request_id: RequestId, data: bytes) -> RequestObject:
        """The Store objects of request ``request_id``, which only `store_request` retains."""
        return request_object(request_id, data, self.request(request_id, data)[1])

    def store_request(self, request_id: RequestId, data: bytes) -> RequestObject:
        """Retain request ``request_id`` and the documents it reads."""
        return request_object(request_id, data, self.request(request_id, data)[1], self.imports.add)

    def once[T](self, key: Hashable, make: Callable[[], T]) -> T:
        """``make()``, called once per ``key``: for a check or a read whose result every launch with that key shares."""
        if key not in self._once:
            self._once[key] = make()
        return self._once[key]

    def commit(self) -> None:
        """Store and retain every object added since the last commit, in one transaction."""
        self.imports.commit()
