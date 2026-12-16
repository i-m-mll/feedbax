"""Early command response built from general operations, against the arithmetic written out plainly.

An Analysis document of Difference, Compute, Window at an event, Select, Arrange by and Fit is validated, planned from
its ports, and run element by element on synthetic rollouts. Nothing in it knows of this analysis: the operations take
the changed command of each disturbed trial from its undisturbed partner, sample it from the feedback after the
disturbance, state it along and across the reach, and fit how its size grows with the disturbance's size.
"""

import itertools

import numpy as np

from feedbax.analysis.operation_inputs import dataset_port
from feedbax.contracts.analysis_document import AnalysisDocument
from feedbax.contracts.dataset import FieldDescriptor
from feedbax.dataset import Dataset, Variable
from feedbax.host.operation_runtime import run_operation
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from tests.support.application_registry import application_registries

REPLICATES, STEPS, DT = 4, 60, 0.01
DELAY, SAMPLES = 5, 3
ANGLES, LEVELS, ONSETS = (0.0, 1.5, 3.0, 4.5), (0.0, 0.5, 1.0), (0.05, 0.15, 0.4)
SIZES = {"undisturbed": (-1.0,), "push": (1.0, 2.0, 4.0), "sensed-velocity": (1.0, 2.0), "kick": (-1.0,)}
UNDELAYED = ("sensed-velocity",)
DISTURBED = ("push", "sensed-velocity", "kick")


def _field(array, dims, **metadata) -> Variable:
    dtype = {"f": "float", "b": "bool", "U": "text"}[array.dtype.kind]
    return Variable.from_field(array, FieldDescriptor(dims=dims, dtype=dtype, **metadata), dims)


def _rollouts():
    """Trials in a shuffled order, and the rows that say what each is. A size of -1 means the trial has none."""
    rng = np.random.default_rng(0)
    rows = [
        (entry, size, angle, level, onset)
        for entry, sizes in SIZES.items() for size in sizes
        for angle, level, onset in itertools.product(ANGLES, LEVELS, ONSETS)
    ]
    rows = [rows[i] for i in rng.permutation(len(rows))]
    trials = len(rows)
    entry = np.array([row[0] for row in rows])
    size, angle, level, onset = (np.array([row[i] for row in rows]) for i in (1, 2, 3, 4))
    origin = rng.normal(size=(REPLICATES, trials, 2)) * 0.01 + [0.1, 0.3]
    goal = origin[0] + 0.2 * np.stack([np.cos(angle), np.sin(angle)], -1)
    shared = {}
    command = np.empty((REPLICATES, trials, STEPS, 2))
    for t, (name, trial_size, a, s, o) in enumerate(rows):
        base = shared.setdefault((a, s, o), rng.normal(size=(REPLICATES, STEPS, 2)))
        gain = 0.0 if name == "undisturbed" else (trial_size if trial_size > 0 else 1.5) ** 1.3 * (1 + s)
        command[:, t] = base + gain * np.abs(rng.normal(size=(REPLICATES, STEPS, 2))) * 0.1
    dataset = Dataset.from_arrays(
        {
            "command": _field(command, ("replicate", "trial", "step", "xy")),
            "origin": _field(origin, ("replicate", "trial", "xy"), units="m", space="point", frame="world"),
            "target": _field(goal, ("trial", "xy"), units="m", space="point", frame="world"),
            "undelayed": _field(np.isin(entry, UNDELAYED), ("trial",)),
        },
        coords={
            "trial": _field(np.arange(trials, dtype=float), ("trial",)),
            "step": _field(np.arange(STEPS) * DT, ("step",), units="s"),
            "entry": _field(entry, ("trial",)),
            "size": _field(size, ("trial",)),
            "angle": _field(angle, ("trial",)),
            "level": _field(level, ("trial",)),
            "onset": _field(onset, ("trial",), units="s"),
        },
        schema_id="tests.rollouts",
    )
    return dataset, rows, command, origin, goal


def _reference(rows, command, origin, goal):
    """For each disturbed trial: the command change along and across the reach, its size, its size per unit of the
    disturbance, and the exponent of its growth with the disturbance, each a plain loop over trials."""
    partner = {(a, s, o): t for t, (name, _, a, s, o) in enumerate(rows) if name == "undisturbed"}
    changes, sized = {}, {}
    for t, (name, size, a, s, o) in enumerate(rows):
        if name == "undisturbed":
            continue
        first = round(o / DT) + (0 if name in UNDELAYED else DELAY + 1)
        change = command[:, t, first:first + SAMPLES] - command[:, partner[a, s, o], first:first + SAMPLES]
        reach = goal[t] - origin[:, t]
        ahead = reach / np.linalg.norm(reach, axis=-1, keepdims=True)
        left = np.stack([-ahead[:, 1], ahead[:, 0]], -1)
        magnitude = np.linalg.norm(change, axis=-1)
        changes[name, size, a, s, o] = {
            "along": np.einsum("rsx,rx->rs", change, ahead),
            "across": np.einsum("rsx,rx->rs", change, left),
            "change_size": magnitude,
            "change_per_size": magnitude / size if size > 0 else np.full_like(magnitude, np.nan),
        }
        if size > 0:
            sized.setdefault((name, a, s, o), []).append((size, magnitude))
    for group, members in sized.items():
        x = np.log([size for size, _ in members])
        y = np.log(np.stack([magnitude for _, magnitude in members]))
        exponent = np.array([[np.polyfit(x, y[:, r, k], 1)[0] for k in range(SAMPLES)] for r in range(REPLICATES)])
        for size, _ in members:
            changes[group[0], size, *group[1:]]["size_exponent"] = exponent
    return changes


def _analysis() -> dict:
    def element(label, operation, params, **inputs):
        return {"label": label, "operation": operation, "params": params, "inputs": inputs}

    return {
        "inputs": {"rollouts": {"kind": "dataset"}},
        "operations": {
            "difference": element(
                "Command change from the undisturbed trial", "feedbax.difference",
                {"variable": "command", "baseline": {"coordinate": "entry", "value": "undisturbed"},
                 "pair_by": ["angle", "level", "onset"]},
                dataset={"input": "rollouts"},
            ),
            "feedback": element(
                "Frame and feedback time", "feedbax.compute",
                {"values": {
                    "command_change": "difference",
                    "reach": "target - origin",
                    "heading": "reach / norm(reach)",
                    "feedback_at": "onset + where(undelayed, 0 s, 0.06 s)",
                }, "names": {
                    "target": {"input": "rollouts", "variable": "target"},
                    "origin": {"input": "rollouts", "variable": "origin"},
                    "undelayed": {"input": "rollouts", "variable": "undelayed"},
                }},
                dataset={"element": "difference", "product": "difference"}, rollouts={"input": "rollouts"},
            ),
            "window": element(
                "First feedback samples", "feedbax.window_at_event",
                {"time": "step", "event": "feedback_at", "measured_in": "step", "samples": SAMPLES, "name": "feedback_sample",
                 "variables": ["command_change", "heading"]},
                dataset={"element": "feedback", "product": "values"},
            ),
            "disturbed": element(
                "Disturbed trials", "feedbax.select",
                {"dimension": "trial", "selection": {"kind": "values", "coordinate": "entry", "values": list(DISTURBED)}},
                dataset={"element": "window", "product": "windowed"},
            ),
            "measures": element(
                "Along, across and size", "feedbax.compute",
                {"values": {
                    "along": "dot(command_change, heading)",
                    "across": "cross(heading, command_change)",
                    "change_size": "norm(command_change)",
                }},
                dataset={"element": "disturbed", "product": "dataset"},
            ),
            "arranged": element(
                "By condition", "feedbax.arrange_by",
                {"by": ["entry", "size", "angle", "level", "onset"]},
                dataset={"element": "measures", "product": "values"},
            ),
            "sized": element(
                "Trials with a size", "feedbax.select",
                {"dimension": "size", "selection": {"kind": "range", "coordinate": "size", "minimum": 0.0}},
                dataset={"element": "arranged", "product": "arranged"},
            ),
            "growth": element(
                "Per size and logarithms", "feedbax.compute",
                {"values": {
                    "change_per_size": "change_size / size",
                    "log_change": "log(change_size)",
                    "log_size": "log(size)",
                }},
                dataset={"element": "sized", "product": "dataset"},
            ),
            "exponent": element(
                "Growth exponent", "feedbax.fit", {"y": "log_change", "x": "log_size", "over": "size"},
                dataset={"element": "growth", "product": "values"},
            ),
        },
    }


def _opened(dataset: Dataset):
    return dataset_port(
        dataset, selected=tuple(dataset.descriptor.variables), selected_coordinates=tuple(dataset.descriptor.coords),
    )


def _run(document: AnalysisDocument, rollouts: Dataset, tmp_path) -> dict[str, Dataset]:
    """Each element planned from the ports of its inputs, then run; the result must have the dimensions planned."""
    bundle = application_registries()
    artifacts = ImmutableArtifactBlobProvider(tmp_path)
    ports = {("rollouts",): _opened(rollouts)}
    data = {("rollouts",): rollouts}
    results = {}
    for key, element in document.operations.items():
        operation = bundle.operations.resolve(element.operation)
        params = operation.value.parameter_model.model_validate(element.params)
        wired = {
            role: ("rollouts",) if hasattr(source, "input") else (source.element, source.product)
            for role, source in element.inputs.items()
        }
        planned = operation.value.resolve_outputs({role: ports[source] for role, source in wired.items()}, params)
        assert not isinstance(planned, tuple), (key, planned)
        ((product, port),) = planned.items()
        result = run_operation(
            operation, params, {}, {role: data[source] for role, source in wired.items()},
            registry=bundle, artifacts=artifacts,
        )[product]
        for name, field in port.variables.items():
            assert result.descriptor.variables[name].dims == field.dims, (key, name)
        ports[key, product], data[key, product], results[key] = port, result, result
    return results


def _at(result: Dataset, variable: str, **labels) -> np.ndarray:
    """The variable at the labelled members of its dimensions, the other dimensions in replicate, sample order."""
    dims = result.descriptor.variables[variable].dims
    picked = tuple(np.flatnonzero(result.data(dim) == labels[dim])[0] if dim in labels else slice(None) for dim in dims)
    rest = [dim for dim in dims if dim not in labels]
    return np.transpose(np.asarray(result.data(variable))[picked], [rest.index(d) for d in ("replicate", "feedback_sample")])


def test_early_command_response_composed_from_general_operations_equals_the_arithmetic_written_out(tmp_path):
    """Caught: an operation pairs a trial with the wrong undisturbed partner, windows from the wrong sample, takes the
    along or across component with the wrong sign or frame, mixes up trials when arranging, or fits through the wrong
    sizes, so that a disturbed trial's response differs from what its definition gives."""
    document = AnalysisDocument.model_validate(_analysis())
    rollouts, rows, command, origin, goal = _rollouts()
    results = _run(document, rollouts, tmp_path)
    expected = _reference(rows, command, origin, goal)

    arranged, growth, exponent = results["arranged"], results["growth"], results["exponent"]
    assert set(DISTURBED) == set(arranged.data("entry"))
    compared = 0
    for (name, size, a, s, o), values in expected.items():
        labels = dict(entry=name, size=size, angle=a, level=s, onset=o)
        for variable in ("along", "across", "change_size"):
            np.testing.assert_allclose(_at(arranged, variable, **labels), values[variable], rtol=1e-12, atol=1e-12)
        if size > 0:
            np.testing.assert_allclose(
                _at(growth, "change_per_size", **labels), values["change_per_size"], rtol=1e-12, atol=1e-12,
            )
            np.testing.assert_allclose(
                _at(exponent, "slope", entry=name, angle=a, level=s, onset=o), values["size_exponent"],
                rtol=1e-12, atol=1e-12,
            )
        else:
            assert name == "kick" and np.isnan(values["change_per_size"]).all()
        compared += 1
    assert compared == sum(1 for row in rows if row[0] != "undisturbed")
    axis = exponent.descriptor.variables["slope"].dims.index("entry")
    kick = np.flatnonzero(exponent.data("entry") == "kick")[0]
    assert np.isnan(np.take(np.asarray(exponent.data("slope")), kick, axis=axis)).all()
