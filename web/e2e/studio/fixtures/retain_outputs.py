"""An Evaluate of a Model whose mechanism lies in a composite and whose effector is a root output."""

from feedbax.contracts.project import Project
from tests.support.browser_seed_actions import HomeSeed, print_action
from tests.support.environment_project import rollout_project
from web.e2e.studio.fixtures.canonical_evaluate import _seed


def _end(component: str, port: str) -> dict:
    return {"owner": "component", "component": component, "port": port}


def project() -> Project:
    """The shipped point mass with its plant inside the composite `body`, whose effector, a position among others, stays
    the Model's root output; and one rollout of it."""
    raw = rollout_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    model = raw["documents"]["point-mass"]["payload"]
    components, wires = model["interior"]["components"], model["interior"]["wires"]
    plant = components.pop("plant")
    components["body"] = {
        "kind": "composite", "label": "Body",
        "ports": {
            "inputs": {"force": {"label": "force", "type": {"base": "real", "shape": [2]}}},
            "outputs": {"effector": {"label": "effector", "type": {}}},
        },
        "interior": {
            "components": {"plant": plant},
            "wires": {
                "force": {"source": {"owner": "inputs", "port": "force"}, "target": _end("plant", "force")},
                "effector": {"source": _end("plant", "effector"), "target": {"owner": "outputs", "port": "effector"}},
            },
        },
    }
    for wire in wires.values():
        for end in (wire["source"], wire["target"]):
            if end.get("component") == "plant":
                end["component"] = "body"
    task = raw["documents"]["simple-reaches-task"]["payload"]
    task["links"] = {f"body/{address}": variable for address, variable in task["links"].items()}
    return Project.model_validate(raw)


def seed(home: str, project_id: str):
    return _seed(home, project_id, project().model_dump(mode="json", by_alias=True, exclude_unset=True))


ACTIONS = {"seed": HomeSeed(seed)}


if __name__ == "__main__":
    print_action(ACTIONS)
