"""Seed just the requested Train or Synthesize steps of the shipped reaching project."""

from tests.support.browser_seed_actions import HomeSeed, print_action

from web.e2e.studio.fixtures.canonical_evaluate import _seed


def _seed_steps(home: str, project_id: str, *steps: str):
    from feedbax.examples import load_shipped_projects

    raw = load_shipped_projects()["point-mass-reaching"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    raw["steps"] = {step: raw["steps"][step] for step in steps}
    raw.pop("sweep", None)
    return _seed(home, project_id, raw)


def seed(home: str, project_id: str):
    return _seed_steps(home, project_id, "simple-reaches")


def seed_linear(home: str, project_id: str):
    return _seed_steps(home, project_id, "synthesize-controller", "controller-reaches")


ACTIONS = {"seed": HomeSeed(seed), "seed_linear": HomeSeed(seed_linear)}


if __name__ == "__main__":
    print_action(ACTIONS)
