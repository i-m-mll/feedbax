"""An operation whose stacked inputs share a label that some rows lack is one request per value, each pairing the
members of each input that have that value ([issue:7b870db])."""

from tests.support.list_inputs import two_model_definition
from tests.support.map_dims import MASSES, _card, _compile, _plan, operations_of


def _paired(whole):
    """`paired` takes `network` and `reference`, both the two Evaluates' runs; `train_b`'s runs carry `rate` and
    `train`'s lack it."""
    definition = two_model_definition(MASSES)
    analysis = definition["documents"]["velocity-analysis"]["payload"]
    analysis["inputs"]["reference"] = {"kind": "dataset"}
    definition["steps"]["analyze"]["inputs"]["reference"] = [{"step": "conditions"}, {"step": "conditions_b"}]
    analysis["operations"]["paired"] = {
        "label": "Paired", "operation": "map_probe.pair_over",
        "params": operations_of(definition)["align"]["params"] | {"whole": whole},
        "inputs": {"network": {"input": "states"}, "reference": {"input": "reference"}},
    }
    return definition


def test_rows_that_lack_a_shared_label_pair_with_each_other():
    requests = _card(_plan(_paired(["source", "mass"]))).requests("paired")
    assert sorted(
        (request.names["model"][request.mapped["model"].value_id].key, "rate" in request.mapped) for request in requests
    ) == [("train", False), ("train_b", True)]
    for request in requests:
        network, reference = ({binding.member.key for binding in request.inputs[role]} for role in ("network", "reference"))
        assert network == reference and len(network) == 4


def test_a_select_of_a_stack_before_a_mapped_port_is_refused_rather_than_read_whole_by_every_request():
    """`feedbax.select` takes its input whole, so its output holds the labels the reader is mapped on."""
    definition = _paired(["source", "mass"])
    operations = operations_of(definition)
    operations["nominal"] = {
        "label": "Nominal", "operation": "feedbax.select", "inputs": {"dataset": {"input": "reference"}},
        "params": {"dimension": "member", "selection": {"kind": "values", "coordinate": "mass", "values": ["nominal"]}},
    }
    operations["paired"]["inputs"]["reference"] = {"element": "nominal", "product": "dataset"}
    (problem,) = (problem for problem in _compile(definition).diagnostics if problem.element == "paired")
    assert problem.path == "payload.operations.paired.inputs.reference"
