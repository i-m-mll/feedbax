"""Writing the record a past conversion of request ids left in a Store, which no release writes any longer."""

from collections.abc import Mapping
from datetime import UTC, datetime

from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.store_closure import StoreClosureRef
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.conversion_record import RECORD_REF


def write_conversion(
    store: ImmutableArtifactBlobProvider, *, ids: Mapping[str, str] = {}, left: Mapping[str, str] = {},
    retired: frozenset[str] = frozenset(),
) -> None:
    """Record in ``store`` that a conversion restated ``ids``, set aside ``left`` and made before it the retirements
    ``retired``, as of now."""
    data = canonical_json_v2_bytes({
        "schema_version": "feedbax.request_id_conversion.v1",
        "converted": [{"old": old, "new": new} for old, new in sorted(ids.items())],
        "left": [{"request": request, "reason": reason} for request, reason in sorted(left.items())],
        **({"retired": sorted(retired)} if retired else {}),
        "at": datetime.now(UTC).isoformat(),
    })
    store.compare_and_swap_ref(
        RECORD_REF, expected=store.read_ref(RECORD_REF),
        replacement=StoreClosureRef(roots=(store.store_object(data),)).model_dump(mode="json"),
    )
