"""An Evaluate of the untrained point mass whose states an Analyze aligns (Align) and then summarizes (Summarize)."""

from tests.support.browser_seed_actions import HomeSeed, print_action
from tests.support.held_outputs import _definition
from web.e2e.studio.fixtures.canonical_evaluate import _seed


def seed(home: str, project_id: str):
    return _seed(home, project_id, _definition(producer_kept=True))


ACTIONS = {"seed": HomeSeed(seed)}


if __name__ == "__main__":
    print_action(ACTIONS)
