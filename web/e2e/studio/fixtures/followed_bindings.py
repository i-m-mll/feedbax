"""Seed a Train whose arms each read one calibration's budget, an Analyze that follows each arm's run, and one to author.

`replay` reads each `campaign` network, and follows the run it came from for its budget and its Scale. `probe` reads
`campaign`'s runs only for their definition, and binds nothing else yet.
"""

from tests.support.browser_seed_actions import HomeSeed, print_action

from web.e2e.studio.fixtures.canonical_evaluate import _seed


def seed(home: str, project_id: str):
    from tests.support.followed_bindings import _campaign, following, _replay

    raw = following(_campaign(), {"of": "adversary", "value": "settings.grad_clip"})
    replay = raw["steps"].pop("replay")
    analysis = raw["documents"].pop("replay-analysis")
    _replay(raw, {"adversary": {"kind": "definition"}}, {"adversary": {"step": "campaign"}},
            {"axes": {"adversary": {"input": "adversary"}}})
    raw["steps"]["probe"] = raw["steps"].pop("replay") | {"label": "Probe"}
    raw["documents"]["probe-analysis"] = raw["documents"].pop("replay-analysis") | {"label": "Probe"}
    raw["steps"]["probe"]["base"] = {"document": "probe-analysis"}
    raw["steps"]["replay"] = replay
    raw["documents"]["replay-analysis"] = analysis
    return _seed(home, project_id, raw)


ACTIONS = {"seed": HomeSeed(seed)}


if __name__ == "__main__":
    print_action(ACTIONS)
