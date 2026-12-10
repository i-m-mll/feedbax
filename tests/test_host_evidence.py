from feedbax.host_evidence import KeptHostEvidence

TRAIN = "train:on-a-machine"


class _Host:
    """A Host that runs no job of the Train asked, which runs on a machine and holds checkpoints in this Store."""

    def jobs_snapshot(self, **_):
        return {
            "cursor": 1, "oldest_cursor": 0, "jobs": [], "requests": [TRAIN],
            "checkpoint_catalogs": {TRAIN: [2, 4]}, "finished_checkpoints": {}, "retained_checkpoints": {TRAIN: [0, 2]},
        }

    def touched_requests(self, **_):
        return {"cursor": 1, "requests": []}


def test_kept_evidence_gives_the_checkpoints_of_an_asked_train_with_no_job_here():
    """Caught: an Evaluate of a checkpoint held from a Train running on a machine waits for the Train, as the kept
    evidence dropped the checkpoints of an asked Train that has no job on this Host."""
    kept = KeptHostEvidence()
    for _ in range(2):
        snapshot = kept.read(_Host(), project="p", root="store", store_id=None, requests=[TRAIN])
        assert snapshot["checkpoint_catalogs"] == {TRAIN: [2, 4]}
        assert snapshot["retained_checkpoints"] == {TRAIN: [0, 2]}
