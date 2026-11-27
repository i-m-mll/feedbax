"""Read the trial fields sent by the replay and sampling endpoints in tests."""

from feedbax.contracts.trial_record import TrialRecords


def trial_rows(drawn):
    if isinstance(drawn, TrialRecords):
        drawn = drawn.model_dump(mode="json")
    assert drawn["kind"] == "trials"
    return [_combine(drawn["shared"], row) for row in drawn["trials"]]


def _combine(shared, own):
    combined = shared | own
    for key in shared.keys() & own.keys():
        first, second = shared[key], own[key]
        assert isinstance(first, dict) and first and isinstance(second, dict) and second, key
        combined[key] = _combine(first, second)
    return combined
