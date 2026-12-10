"""Builders shared by the tests of model document plan."""

from copy import deepcopy

from feedbax.builtins.templates.mechanics_templates import two_link_arm_6muscle_template_graph


def _end(component, port):
    return {"owner": "component", "component": component, "port": port}


def _wire(source, target, attachments=()):
    return {"source": source, "target": target, **({"attachments": list(attachments)} if attachments else {})}


def _port(id_, name, *, shape=None):
    return {"id": id_, "name": name, "type": {"shape": shape}}


def nested_model() -> dict:
    leaves = {
        "cell": {"kind": "leaf", "name": "Cell", "type": "feedbax.GRU", "fields": {
            "hidden_size": 100, "dtype": "float32",
        }},
        "readout": {"kind": "leaf", "name": "Readout", "type": "feedbax.Linear", "fields": {
            "output_size": 2, "use_bias": True, "activation": "identity",
            "initialization": "random", "dtype": "float32", "trainable": False,
        }},
        "plant": {"kind": "leaf", "name": "Plant", "type": "feedbax.PointMass", "fields": {"mass": 1.0}},
    }
    delay = {"kind": "delay", "id": "carry", "delay": {"value": 1, "unit": "st"}}
    network = {"kind": "composite", "name": "Controller", "ports": {
        "inputs": [_port("target", "Target", shape=[2])],
        "outputs": [_port("force", "Force", shape=[2])],
    }, "interior": {"components": {key: leaves[key] for key in ("cell", "readout")}, "wires": {
        "target": _wire({"owner": "inputs", "port": "target"}, _end("cell", "input")),
        "carry": _wire(_end("cell", "hidden"), _end("cell", "hidden"), (delay,)),
        "decode": _wire(_end("cell", "output"), _end("readout", "input")),
        "read": _wire(_end("readout", "output"), {"owner": "outputs", "port": "force"}),
    }}}
    wrapper = {"kind": "composite", "name": "Wrapper", "ports": deepcopy(network["ports"]), "interior": {
        "components": {"controller": network}, "wires": {
            "pass-target": _wire({"owner": "inputs", "port": "target"}, _end("controller", "target")),
            "pass-force": _wire(_end("controller", "force"), {"owner": "outputs", "port": "force"}),
        },
    }}
    return {
        "step_seconds": 0.01,
        "ports": {"inputs": [_port("task-input", "reach_target", shape=[2])],
                  "outputs": [_port("effector", "effector")]},
        "interior": {"components": {"wrapper": wrapper, "plant": leaves["plant"]}, "wires": {
            "task-wire": _wire({"owner": "inputs", "port": "task-input"}, _end("wrapper", "target")),
            "plant-wire": _wire(_end("wrapper", "force"), _end("plant", "force")),
            "effector-wire": _wire(_end("plant", "effector"), {"owner": "outputs", "port": "effector"}),
        }},
    }


def model_project() -> dict:
    from tests.support.document_train_pair import authored_documents, document_project

    return document_project(authored_documents(), evaluation=True)


def use_initial_evaluation(raw):
    trial = raw["steps"]["train"]["base"]["inline"]["trial_documents"]
    evaluation = raw["steps"]["baseline"]
    evaluation["inputs"] = {
        "subject": {"kind": "initial_model", "source": trial["model"]},
        "task": {"kind": "task", "source": trial["task"]},
        "objective": {"kind": "objective", "source": trial["objective"]},
    }
    evaluation["base"]["inline"]["params"]["input_bindings"] = dict(trial["input_bindings"])


def attachment_owner(wire):
    return {
        "composites": ["wrapper", "controller"],
        "element": {"kind": "wire", "id": wire},
    }


def scale_attachment(factor):
    return {"kind": "intervention", "operation": "Scale", "operands": {"factor": {"kind": "value", "value": factor}}}


def add_attachment(owner, identity, after, factor=0.5):
    return {"op": "add", "address": attachment_address(owner, identity), "attachment": scale_attachment(factor), "after": after}


def attachment_address(owner, identity):
    return owner | {"element": {"kind": "attachment", "parent": owner["element"], "id": identity}}


def model_controller(raw):
    return raw["documents"]["reach-model"]["payload"]["interior"]["components"]["wrapper"]["interior"][
        "components"
    ]["controller"]["interior"]


def planar_arm():
    spec = two_link_arm_6muscle_template_graph()
    nodes = {
        key: {"kind": "leaf", "name": key, "type": node.type, "fields": dict(node.params)}
        for key, node in spec.nodes.items() if key not in {"effector", "state"}
    }
    nodes["sensor"] = {
        "kind": "leaf", "name": "Position", "type": "feedbax.SensorOutput",
        "fields": {"quantity": "position"},
    }
    return {
        "kind": "composite", "name": "Arm", "substeps": 2,
        "ports": {"inputs": [_port("drive", "Drive", shape=[6])], "outputs": [_port("pos", "Position", shape=[2])]},
        "interior": {
            "physical_domain": "planar_multibody", "components": nodes,
            "connections": {
                f"frame-{i}": {"a": _end(*edge.a), "b": _end(*edge.b)}
                for i, edge in enumerate(spec.connections)
            },
            "wires": {
                "actuate": _wire({"owner": "inputs", "port": "drive"}, _end("excitation", "u")),
                "sense": _wire(_end("sensor", "y"), {"owner": "outputs", "port": "pos"}),
            },
        },
    }
