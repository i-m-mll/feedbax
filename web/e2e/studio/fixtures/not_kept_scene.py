"""The canonical Evaluate project with Baseline keeping only its Task's fields, so its Scene's positions are not kept."""

from tests.support.browser_seed_actions import HomeSeed, print_action
from web.e2e.studio.fixtures.canonical_evaluate import _evaluation_project, _seed


def seed(home: str, project_id: str):
    raw = _evaluation_project()
    raw["steps"]["baseline"] |= {"keep": False, "keep_outputs": {"/v1/task/": True}}
    return _seed(home, project_id, raw)


ACTIONS = {"seed": HomeSeed(seed)}


if __name__ == "__main__":
    print_action(ACTIONS)
