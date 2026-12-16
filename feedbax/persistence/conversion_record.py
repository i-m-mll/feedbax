"""The record a past conversion of request ids left in a Store, read for what the Host's settling needs of it.

No release converts a Store. A Store converted by an earlier release holds the ref `RECORD_REF`, which names a record
of each request the conversion restated, with its old and new id, and of each it set aside. The Host marks the rows of
its database that were submitted before the record was written (`feedbax.host.conversions`).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from feedbax.contracts.store_closure import StoreClosureRef
from feedbax.contracts.strict_json import strict_json_loads
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider

RECORD_REF = "conversions/request-ids"


@dataclass(frozen=True, slots=True)
class ConversionRecord:
    at: datetime
    """When the record was written."""
    unchanged: frozenset[str]
    """The requests the conversion left under their own id."""


def read_conversion(store: ImmutableArtifactBlobProvider) -> ConversionRecord | None:
    """The record at `RECORD_REF`; nothing for a Store no conversion wrote a record in."""
    if (value := store.read_ref(RECORD_REF)) is None:
        return None
    record = strict_json_loads(store.get_object(StoreClosureRef.model_validate(value).roots[0]))
    return ConversionRecord(
        at=datetime.fromisoformat(record["at"]),
        unchanged=frozenset(item["old"] for item in record["converted"] if item["old"] == item["new"]),
    )
