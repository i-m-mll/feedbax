"""Noise on a signal, built from Random sample, Sum and Multiply."""

from abc import abstractmethod
from typing import ClassVar

from pydantic import BaseModel, ConfigDict

from feedbax.contracts.graph import ComponentSpec, GraphSpec, WireSpec
from feedbax.contracts.portable import ComponentOptions, GraphTemplate


class _NoiseConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


def _node(component: str, inputs: tuple[str, ...], **fields) -> ComponentSpec:
    return ComponentSpec(type=f"feedbax.{component}", params=fields, input_ports=list(inputs), output_ports=["output"])


def _noise_graph(terms: tuple[tuple[str, bool], ...]) -> GraphSpec:
    """``signal`` plus each term: a Random sample shaped like the signal, scaled by it where the term says so."""
    nodes = {"signal": ComponentSpec(type="feedbax.Input", input_ports=["input"], output_ports=["output"])}
    wires = []
    operands = [("signal", "signal.output")]
    for sample, scaled in terms:
        nodes[sample] = _node("RandomSample", ("like",))
        wires.append((f"{sample}-like", "signal.output", f"{sample}.like"))
        if scaled:
            product = f"{sample}-scaled"
            nodes[product] = _node("Multiply", ("in_0", "in_1"))
            wires += [
                (f"{product}-signal", "signal.output", f"{product}.in_0"),
                (f"{product}-{sample}", f"{sample}.output", f"{product}.in_1"),
            ]
            operands.append((product, f"{product}.output"))
        else:
            operands.append((sample, f"{sample}.output"))
    nodes["sum"] = _node("Sum", tuple(f"in_{index}" for index in range(len(operands))), n_inputs=len(operands))
    wires += [(f"sum-{term}", source, f"sum.in_{index}") for index, (term, source) in enumerate(operands)]

    def wire(key: str, source: str, target: str) -> WireSpec:
        (source_node, source_port), (target_node, target_port) = source.split("."), target.split(".")
        return WireSpec(
            id=key, source_node=source_node, source_port=source_port, target_node=target_node, target_port=target_port,
        )

    return GraphSpec(
        nodes=nodes, wires=[wire(*triple) for triple in wires],
        input_ports=["input"], output_ports=["output"],
        input_bindings={"input": ("signal", "input")}, output_bindings={"output": ("sum", "output")},
    )


class _NoiseTemplate(GraphTemplate):
    config = _NoiseConfig
    member_labels: ClassVar = {"sum": "Sum"}
    boundary_wire_ids: ClassVar = {"output": "sum-output"}
    input_port_labels = {"input": "Input"}
    output_port_labels = {"output": "Output"}

    @classmethod
    @abstractmethod
    def terms(cls) -> tuple[tuple[str, bool], ...]:
        """Each sample's node id, and whether the signal scales it."""

    @classmethod
    def expand(cls, config) -> GraphSpec:
        return _noise_graph(cls.terms())


class AdditiveNoise(_NoiseTemplate):
    """A signal plus a sample shaped like it."""

    model_name = "Additive noise"

    @classmethod
    def terms(cls):
        return (("noise", False),)

    exposed_members = ("noise",)
    member_labels = _NoiseTemplate.member_labels | {"noise": "Noise"}
    component_options = ComponentOptions(
        is_composite=True, template_id="feedbax.templates.additive_noise", template_kind="executable",
    )


class MultiplicativeNoise(_NoiseTemplate):
    """A signal plus its product with a sample shaped like it."""

    model_name = "Multiplicative noise"

    @classmethod
    def terms(cls):
        return (("noise", True),)

    exposed_members = ("noise",)
    member_labels = _NoiseTemplate.member_labels | {"noise": "Noise", "noise-scaled": "Scaled noise"}
    component_options = ComponentOptions(
        is_composite=True, template_id="feedbax.templates.multiplicative_noise", template_kind="executable",
    )


class AdditiveMultiplicativeNoise(_NoiseTemplate):
    """A signal plus its product with one sample and plus another sample, each shaped like it."""

    model_name = "Additive-multiplicative noise"

    @classmethod
    def terms(cls):
        return (("multiplicative", True), ("additive", False))

    exposed_members = ("multiplicative", "additive")
    member_labels = _NoiseTemplate.member_labels | {
        "multiplicative": "Multiplicative noise", "multiplicative-scaled": "Scaled noise", "additive": "Additive noise",
    }
    component_options = ComponentOptions(
        is_composite=True, template_id="feedbax.templates.additive_multiplicative_noise", template_kind="executable",
    )
