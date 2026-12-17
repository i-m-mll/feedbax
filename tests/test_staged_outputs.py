import json

from feedbax.contracts.live_evaluate import live_point_scope
from feedbax.host.protocol import EVALUATE_ENTRYPOINT, TRAINING_ENTRYPOINT
from feedbax.host.store import Store, dump
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.evidence import stage_outputs
from tests.support.host_rows import job_rows


def _named(store: ImmutableArtifactBlobProvider) -> set[str]:
    """Every digest any ref of the Store mentions."""
    return {
        digest for path in (store.root / "refs").rglob("*") if path.is_file()
        for digest in _digests(json.loads(path.read_bytes()))
    }


def _digests(value) -> set[str]:
    if isinstance(value, str):
        return {value} if len(value) == 64 else set()
    items = value.values() if isinstance(value, dict) else value if isinstance(value, list) else ()
    return {digest for item in items for digest in _digests(item)}


def test_an_evaluate_with_live_points_that_fails_releases_what_its_points_staged_and_unlinks_nothing(tmp_path):
    """Caught: an Evaluate whose live points were staged and that ends without success keeps their staged refs, and so
    their outputs, for good; or the release reaches the points of another Evaluate whose id it begins, or unlinks."""
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    host = Store(tmp_path / "host.sqlite")
    staged = {}
    with store._exclusive_lock():
        for job in ("evaluate", "evaluate-2"):
            staged[job] = store.store_object(f"{job} point states".encode())
            stage_outputs(store, live_point_scope(job, "tx-1"), staged[job])
    launch = dump({"warm_entrypoint": EVALUATE_ENTRYPOINT, "payload": {"manifest_root": str(store.root)}})
    with host.db:
        job_rows(host.db).executemany(
            """INSERT INTO job_rows(id,project,request,launch,slot,data,state,delivery)
               VALUES (?, 'project', ?, ?, 'compute', '{}', ?, 1)""",
            [("train", "train:request", dump({"warm_entrypoint": TRAINING_ENTRYPOINT}), "running"),
             ("evaluate", "evaluate:request", launch, "queued")],
        )
        host.db.execute("INSERT INTO live_evaluations VALUES ('evaluate', 'train', 1)")
        host.finished(host.get("evaluate"), {"outcome": "failed", "error": {"code": "worker_exit"}})

    remaining = sorted(path.name for path in (store.root / "refs" / "execution" / "staged").iterdir())
    assert remaining == [live_point_scope("evaluate-2", "tx-1")]
    assert staged["evaluate"].sha256 not in _named(store)
    assert all(store.object_path(ref).exists() for ref in staged.values())
