"""An Evaluate of a Model whose mechanism lies in a composite and whose effector is a root output."""

from tests.support.browser_seed_actions import HomeSeed, print_action
from web.e2e.studio.fixtures.canonical_evaluate import _evaluation_project, _seed


def _end(component: str, port: str) -> dict:
    return {"owner": "component", "component": component, "port": port}


def project() -> dict:
    """The canonical Train and its Baseline Evaluate, which keeps the Model's outputs and not its states, with the
    Model's point mass inside the composite `body`, whose effector, a position among others, is the Model's root
    output `effector`."""
    raw = _evaluation_project()
    raw["steps"] = {name: raw["steps"][name] for name in ("train", "baseline")}
    raw["steps"]["baseline"]["keep_outputs"] = {
        "/v1/model/state/": False, "/v1/model/carry/": False, "/v1/model/output/": True,
    }
    model = raw["documents"]["reach-model"]["payload"]
    components, wires = model["interior"]["components"], model["interior"]["wires"]
    components["body"] = {
        "kind": "composite", "label": "Body",
        "ports": {
            "inputs": {"force": {"label": "force", "type": {"base": "real", "shape": [2]}}},
            "outputs": {"effector": {"label": "effector", "type": {}}},
        },
        "interior": {
            "components": {"plant": components.pop("plant")},
            "wires": {
                "force": {"source": {"owner": "inputs", "port": "force"}, "target": _end("plant", "force")},
                "effector": {"source": _end("plant", "effector"), "target": {"owner": "outputs", "port": "effector"}},
            },
        },
    }
    wires["plant-wire"]["target"] = _end("body", "force")
    wires["hand-wire"] = {"source": _end("body", "effector"), "target": {"owner": "outputs", "port": "effector"}}
    model["ports"]["outputs"]["effector"] = {"label": "effector", "type": {}}
    task = raw["documents"]["task"]["payload"]
    task["links"] = {f"body/{address}": variable for address, variable in task["links"].items()}
    return raw


def seed(home: str, project_id: str):
    return _seed(home, project_id, project())


ACTIONS = {"seed": HomeSeed(seed)}


if __name__ == "__main__":
    print_action(ACTIONS)
