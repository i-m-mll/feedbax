import json

from feedbax.contracts.live_evaluate import live_point_scope
from feedbax.host.protocol import EVALUATE_ENTRYPOINT, LIGHT_ENTRYPOINT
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


def test_a_job_that_ends_without_success_releases_what_it_staged_and_unlinks_nothing(tmp_path):
    """Caught: a light job or an Evaluate that stops after staging and before publication keeps its staged ref, and so
    its outputs, for good; or the Host's release reaches a staged ref of another job whose id it begins, or unlinks."""
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    host = Store(tmp_path / "host.sqlite")
    staged = {}
    with store._exclusive_lock():
        for job in ("light", "evaluate", "evaluate-2"):
            staged[job] = store.store_object(f"{job} output".encode())
            stage_outputs(store, job, staged[job])
        for job in ("evaluate", "evaluate-2"):
            staged[f"{job} point"] = store.store_object(f"{job} point states".encode())
            stage_outputs(store, live_point_scope(job, "tx-1"), staged[f"{job} point"])
    with host.db:
        for job, entrypoint in (("light", LIGHT_ENTRYPOINT), ("evaluate", EVALUATE_ENTRYPOINT)):
            job_rows(host.db).execute("""INSERT INTO job_rows(id,project,request,launch,slot,data,state,delivery)
                   VALUES (?, 'project', ?, ?, 'compute', '{}', 'running', 1)""",
                (job, f"{job}:request", dump({
                    "warm_entrypoint": entrypoint, "payload": {"manifest_root": str(store.root)},
                })),
            )
        host.finished(host.get("light"), {"outcome": "stopped"})
        host.finished(host.get("evaluate"), {"outcome": "failed", "error": {"code": "worker_exit"}})

    remaining = sorted(path.name for path in (store.root / "refs" / "execution" / "staged").iterdir())
    assert remaining == ["evaluate-2", live_point_scope("evaluate-2", "tx-1")]
    unnamed = {staged[name].sha256 for name in ("light", "evaluate", "evaluate point")}
    assert not unnamed & _named(store)
    assert all(store.object_path(ref).exists() for ref in staged.values())
