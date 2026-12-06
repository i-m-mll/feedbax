"""A causal linear controller on the measurement history as an editable signal graph."""

from pydantic import PositiveInt

from feedbax.contracts.base import StrictModel
from feedbax.contracts.graph import ComponentSpec, GraphSpec, WireSpec
from feedbax.contracts.portable import ComponentOptions, GraphTemplate


class HistoryControllerSettings(StrictModel):
    states: PositiveInt = 4
    commands: PositiveInt = 2
    measurements: PositiveInt = 4
    steps: PositiveInt = 60


def _node(component, inputs, output="output", **fields):
    return ComponentSpec(
        type=f"feedbax.{component}", params=fields, input_ports=list(inputs), output_ports=[output],
    )


def _gain(component: str, outputs: int, steps: int | None = None) -> ComponentSpec:
    gain = {"kind": "parameter", "outputs": outputs}
    if steps is not None:
        gain["steps"] = steps
    return _node(component, ("input",), gain=gain)


class HistoryController(GraphTemplate):
    """Command from the initial offset and every measurement of the trial so far.

    command[t] = P[t] (x0 - X r) + sum over s <= t of F[t, s] (y[s] - Y r).
    """

    config = HistoryControllerSettings
    model_name = "History Controller"
    model_input_defaults = {"reference": [0.0]}
    input_port_labels = {"measurement": "Measurement", "reference": "Reference"}
    output_port_labels = {"command": "Command"}
    member_labels = {
        "F": "Measurement history gain",
        "P": "Initial offset gain",
        "X": "Reference state",
        "Y": "Reference measurement",
        "x0": "Initial state",
        "unit": "One",
        "initial": "Initial offset",
        "deviation": "Measurement deviation",
        "command": "Command",
    }
    component_options = ComponentOptions(
        is_composite=True,
        template_id="feedbax.templates.history_controller",
        template_kind="executable",
    )

    @classmethod
    def expand(cls, config: HistoryControllerSettings) -> GraphSpec:
        nodes = {
            "F": _gain("HistoryGain", config.commands, config.steps),
            "P": _gain("MatrixGain", config.commands, config.steps),
            "X": _gain("MatrixGain", config.states),
            "Y": _gain("MatrixGain", config.measurements),
            "x0": _gain("MatrixGain", config.states),
            "unit": _node("Constant", (), value=[1.0]),
            "reference": _node("Input", ("input",)),
            "initial": _node("Subtract", ("a", "b"), "out"),
            "deviation": _node("Subtract", ("a", "b"), "out"),
            "command": _node("Sum", ("in_0", "in_1")),
        }
        connections = (
            ("unit.output", "x0.input"),
            ("reference.output", "X.input"),
            ("reference.output", "Y.input"),
            ("x0.output", "initial.a"),
            ("X.output", "initial.b"),
            ("initial.out", "P.input"),
            ("Y.output", "deviation.b"),
            ("deviation.out", "F.input"),
            ("P.output", "command.in_0"),
            ("F.output", "command.in_1"),
        )
        wires = []
        for source, target in connections:
            source_node, source_port = source.split(".")
            target_node, target_port = target.split(".")
            wires.append(WireSpec(
                source_node=source_node, source_port=source_port, target_node=target_node, target_port=target_port,
            ))
        return GraphSpec(
            nodes=nodes, wires=wires,
            input_ports=["measurement", "reference"], output_ports=["command"],
            input_bindings={"measurement": ("deviation", "a"), "reference": ("reference", "input")},
            output_bindings={"command": ("command", "output")},
        )
