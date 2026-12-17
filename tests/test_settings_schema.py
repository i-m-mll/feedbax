"""Provider schemas remain exact when independent callers load scalar unions in different orders."""

from typing import Annotated, Union

import pytest
from pydantic import StrictBool, StrictFloat, StrictInt, StrictStr, create_model

from feedbax.analysis.operations import DatasetOutput, OperationDeclaration, OperationRegistry
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.operation import DatasetInputPort, DatasetPort
from feedbax.dataset import Dataset
from feedbax.host.light_jobs import AdmittedDeclaration
from feedbax.plugins.declarations import DistributionSource


def _declaration(types):
    settings = create_model("ScalarSettings", value=(Union[types], ...))
    source = DatasetInputPort(kind="dataset", label="Source", schema_ids=("test.source",))
    result = DatasetOutput("dataset", DatasetPort(schema_ids=("test.source",)), label="Result")

    def copy(dataset: Annotated[Dataset, source], params: settings) -> Annotated[Dataset, result]:
        return dataset

    registry = OperationRegistry()
    registry.register_declaration(
        copy, OperationDeclaration(settings_model=settings), key="test.scalar",
        source=DistributionSource("test", "test", "1"),
    )
    return registry.resolve("test.scalar")


@pytest.mark.parametrize("reverse_first", [False, True])
def test_provider_publication_ignores_the_order_of_scalar_union_members(reverse_first):
    """Unequal wire schemas would make one process refuse another's otherwise identical settings."""
    first = (StrictStr, StrictInt, StrictFloat, StrictBool, type(None))
    permuted = (StrictStr, StrictBool, StrictInt, StrictFloat, type(None))
    a, b = (_declaration(order) for order in ((permuted, first) if reverse_first else (first, permuted)))
    admitted = AdmittedDeclaration.of(a)
    json_a = canonical_json_v2_bytes(admitted.model_dump(mode="json"))
    json_b = canonical_json_v2_bytes(AdmittedDeclaration.of(b).model_dump(mode="json"))
    assert json_a == json_b
    admitted.require_resolved(b)
    with pytest.raises(ValueError, match="changed"):
        admitted.require_resolved(_declaration(first[:-1]))
