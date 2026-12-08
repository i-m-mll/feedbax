"""The built-in operations that run as mapped calls: their Datasets against those recorded before they did, and their
predicted memory against the measured peak."""

import json
import subprocess
import sys
from pathlib import Path

import jax
import numpy as np
import pytest

from feedbax.analysis.operation_inputs import sample_operation_task
from feedbax.analysis.operations import computed
from feedbax.builtins.dynamics_operations import FixedPointParameters, fixed_points
from feedbax.builtins.linear_operations import LinearizeParameters, TrialGainParameters, linearize, trial_gain
from feedbax.contracts.objective_document import StoredObjectiveDocument
from feedbax.contracts.stored_model import StoredModelDocument
from feedbax.mapped_call import Ran, prepare
from tests import test_stability_operations as stability
from tests import test_trial_gain as gains
from tests.support.hang import HANG_SECONDS

RECORDED = Path(__file__).parent / "fixtures" / "analysis_calls.npz"
"""Each operation's Dataset on these fixtures, recorded when it ran once per member in Python (develop 60ce4ae44)."""


def _fields(dataset):
    return {name: np.asarray(dataset.data(name)) for name in (*dataset.descriptor.variables, *dataset.descriptor.coords)}


def _recorded(prefix):
    recorded = np.load(RECORDED)
    return {name.split("/", 1)[1]: recorded[name] for name in recorded.files if name.startswith(f"{prefix}/")}


def test_linearize_and_trial_gain_equal_their_recorded_datasets():
    objective = StoredObjectiveDocument.model_validate({
        "id": "weighted-output",
        "terms": {"response": {"measure": "sqnorm(outputs.response)", "weight": "command", "reduction": "sum"}},
    }).lower()
    with jax.enable_x64(True):
        pair = gains._pair(gains._model(), gains._task(5), objective=objective)
        sampled = sample_operation_task(pair, seed=38)
        settings = dict(inputs=(gains._DRIVE,), outputs=(gains._RESPONSE, "objective"), noise="realised", seed=38)
        products = {
            "linearize": computed(linearize(pair.executable.graph, sampled, LinearizeParameters(**settings))),
            "trial_gain": computed(trial_gain(pair.executable.graph, sampled, TrialGainParameters(**settings))),
        }
    for prefix, dataset in products.items():
        fields, recorded = _fields(dataset), _recorded(prefix)
        assert fields.keys() == recorded.keys()
        for name, values in recorded.items():
            np.testing.assert_array_equal(fields[name], values, err_msg=f"{prefix}/{name}")


def test_fixed_points_equal_their_recorded_dataset_to_a_few_ulps():
    with jax.enable_x64(True):
        pair = stability._pair(task=stability._validation_task())
        roots = computed(fixed_points(
            pair.executable.graph, sample_operation_task(pair, seed=0), FixedPointParameters(max_updates=1800),
        ))
    fields, recorded = _fields(roots), _recorded("fixed_points")
    assert fields.keys() == recorded.keys()
    for name, values in recorded.items():
        if np.issubdtype(values.dtype, np.floating):
            np.testing.assert_allclose(fields[name], values, rtol=0, atol=16 * np.finfo(values.dtype).eps, err_msg=name)
        else:
            np.testing.assert_array_equal(fields[name], values, err_msg=name)


def _measure(operation: str, width: int, members: int) -> dict:
    """The predicted and measured bytes of one operation's call, whole, on a plant `width` states wide."""
    model = gains._model(noise=False).model_dump(mode="json", exclude_none=True)
    interior = model["interior"]
    interior["components"]["plant"]["fields"].update(
        A=(-4 * np.eye(width)).tolist(), B=np.full((width, 1), 8.).tolist(), initial_state=[.2] * width,
    )
    interior["components"]["measurement-noise"] = gains._component("RandomSample", "Measurement noise", shape=[width])
    interior["components"]["measurement"] = gains._component("Multiply", "Noisy measurement")
    interior["wires"].update({
        "measure": gains._wire("plant.state", "measurement.in_0"),
        "measure-noise": gains._wire("measurement-noise.output", "measurement.in_1"),
        "response": gains._wire("measurement.output", "outputs.response"),
    })
    model["ports"]["outputs"]["response"]["type"]["shape"] = [width]
    with jax.enable_x64(True):
        pair = gains._pair(StoredModelDocument.model_validate(model), gains._task(members, steps=12))
        sampled = sample_operation_task(pair, seed=11)
        graph = pair.executable.graph
        call = (
            fixed_points(graph, sampled, FixedPointParameters(max_updates=50)) if operation == "fixed_points"
            else linearize(graph, sampled, LinearizeParameters(
                inputs=(gains._DRIVE,), outputs=(gains._RESPONSE,), noise="realised", seed=11,
            ))
        )
        prepared = prepare(call.call)
        ran = prepared.run(prepared.need)
        assert isinstance(ran, Ran)
        return {"predicted": ran.predicted, "measured": ran.measured}


@pytest.mark.real_process("The rise in a process's peak resident memory is clean only in a process that ran nothing else.")
@pytest.mark.parametrize(("operation", "width", "members"), [("linearize", 128, 32), ("fixed_points", 128, 128)])
def test_a_compiled_operations_prediction_is_within_a_tenth_of_its_measured_peak(operation, width, members):
    done = subprocess.run(
        [sys.executable, "-c", "import json; from tests.test_analysis_calls import _measure; "
                               f"print(json.dumps(_measure({operation!r}, {width}, {members})))"],
        capture_output=True, text=True, timeout=HANG_SECONDS,
    )
    assert done.returncode == 0, done.stderr
    measured = json.loads(done.stdout.splitlines()[-1])
    print(operation, measured)
    assert measured["measured"] == pytest.approx(measured["predicted"], rel=0.1), measured
