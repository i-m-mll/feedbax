"""An observer and state-feedback regulator as an editable signal graph."""

from pydantic import PositiveInt

from feedbax.builtins.templates.templates import recurrent_node_output_initializer
from feedbax.contracts.base import StrictModel
from feedbax.contracts.graph import ComponentSpec, GraphSpec, WireSpec
from feedbax.contracts.portable import ComponentOptions, GraphTemplate


class LinearControllerSettings(StrictModel):
    states: PositiveInt = 4
    commands: PositiveInt = 2
    measurements: PositiveInt = 4
    steps: PositiveInt = 60


def _node(component, inputs, output="output", **fields):
    return ComponentSpec(
        type=f"feedbax.{component}", params=fields, input_ports=list(inputs), output_ports=[output],
    )


def _gain(outputs: int, steps: int | None = None) -> ComponentSpec:
    gain = {"kind": "parameter", "outputs": outputs}
    if steps is not None:
        gain["steps"] = steps
    return _node("MatrixGain", ("input",), gain=gain)


class LinearController(GraphTemplate):
    """Estimate state from measurements and apply a scheduled feedback gain."""

    config = LinearControllerSettings
    model_name = "Linear Controller"
    model_input_defaults = {"reference": [0.0]}
    input_port_labels = {"measurement": "Measurement", "reference": "Reference"}
    output_port_labels = {"command": "Command", "estimate": "Estimate"}
    component_options = ComponentOptions(
        is_composite=True,
        template_id="feedbax.templates.linear_controller",
        template_kind="executable",
    )

    @classmethod
    def expand(cls, config: LinearControllerSettings) -> GraphSpec:
        nodes = {
            "A": _gain(config.states),
            "B": _gain(config.states),
            "H": _gain(config.measurements),
            "L": _gain(config.states, config.steps),
            "K": _gain(config.commands, config.steps),
            "X": _gain(config.states),
            "Y": _gain(config.measurements),
            "x0": _gain(config.states),
            "unit": _node("Constant", (), value=[1.0]),
            "reference": _node("Input", ("input",)),
            "initial": _node("Subtract", ("a", "b"), "out"),
            "estimate": _node("Input", ("input",)),
            "prediction": _node("Sum", ("in_0", "in_1", "in_2"), n_inputs=3),
            "expected-measurement": _node("Sum", ("in_0", "in_1")),
            "innovation": _node("Subtract", ("a", "b"), "out"),
            "command": _node("Scale", ("input",), scale=-1.0, fixed=True),
        }
        connections = (
            ("unit.output", "x0.input"),
            ("reference.output", "X.input"),
            ("reference.output", "Y.input"),
            ("x0.output", "initial.a"),
            ("X.output", "initial.b"),
            ("estimate.output", "A.input"),
            ("estimate.output", "H.input"),
            ("estimate.output", "K.input"),
            ("K.output", "command.input"),
            ("command.output", "B.input"),
            ("H.output", "expected-measurement.in_0"),
            ("Y.output", "expected-measurement.in_1"),
            ("expected-measurement.output", "innovation.b"),
            ("innovation.out", "L.input"),
            ("A.output", "prediction.in_0"),
            ("B.output", "prediction.in_1"),
            ("L.output", "prediction.in_2"),
        )
        wires = []
        for source, target in connections:
            source_node, source_port = source.split(".")
            target_node, target_port = target.split(".")
            wires.append(WireSpec(
                source_node=source_node, source_port=source_port, target_node=target_node, target_port=target_port,
            ))
        wires.append(WireSpec(
            id="estimate-register", source_node="prediction", source_port="output",
            target_node="estimate", target_port="input",
            recurrent_initializer=recurrent_node_output_initializer("initial", "out", state_slot="estimate"),
        ))
        return GraphSpec(
            nodes=nodes, wires=wires,
            input_ports=["measurement", "reference"], output_ports=["command", "estimate"],
            input_bindings={"measurement": ("innovation", "a"), "reference": ("reference", "input")},
            output_bindings={"command": ("command", "output"), "estimate": ("estimate", "output")},
        )
