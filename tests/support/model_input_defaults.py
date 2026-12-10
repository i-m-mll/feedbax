"""Builders shared by the tests of model input defaults."""

from feedbax.contracts.model_document import ModelDocument


def endpoint(text):
    owner, port = text.split(".")
    if owner in {"inputs", "outputs"}:
        return {"owner": owner, "port": port}
    return {"owner": "component", "component": owner, "port": port}


def _wire(source, target):
    return {"source": endpoint(source), "target": endpoint(target)}


def _model(driven):
    result = {"id": "result", "name": "Result", "type": {"shape": [1]}}
    source = {"id": "source", "name": "Source", "type": {"shape": [1]}}
    inside = {
        "kind": "composite", "name": "Adder",
        "ports": {
            "inputs": [source | {"default": {"value": [.25]}}],
            "outputs": [result],
        },
        "interior": {
            "components": {
                "offset": {"kind": "leaf", "name": "Offset", "type": "feedbax.Constant", "fields": {"value": [3.75]}},
                "sum": {"kind": "leaf", "name": "Sum", "type": "feedbax.Sum"},
            },
            "wires": {
                "source": _wire("inputs.source", "sum.in_0"),
                "offset-feed": _wire("offset.output", "sum.in_1"),
                "result": _wire("sum.output", "outputs.result"),
            },
        },
    }
    wires = {"result": _wire("adder.result", "outputs.result")}
    if driven:
        wires["source"] = _wire("inputs.source", "adder.source")
    return ModelDocument.model_validate({
        "step_seconds": .01, "ports": {
            "inputs": [source | {"default": {"value": [2.5]}}] if driven else [], "outputs": [result],
        },
        "interior": {"components": {"adder": inside}, "wires": wires},
    })
