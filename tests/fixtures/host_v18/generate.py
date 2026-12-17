"""Make `host.sql`, the Host's database at version 18, from the code that wrote version 18.

Run once with `uv run python tests/fixtures/host_v18/generate.py`; it refuses at any other version, so no later
schema can overwrite the dump. The database is made by `Store`, which gives the schema as it is, and rows are inserted
in the forms the Host's writers give them. Every value is fixed or drawn from a generator seeded with 18, so a rerun
writes the same bytes. `tests/test_host_v18_fixture.py` states what the dump holds.
"""

from contextlib import closing
from pathlib import Path
import json
import random
import sqlite3
import tempfile

from feedbax.contracts.refusal import (
    AdmittedByEarlierRelease, CheckoutRemoved, OutputUnreadable, ProjectMissing, Refused,
)
from feedbax.host import ladder
from feedbax.host.protocol import EVALUATE_ENTRYPOINT, LIGHT_ENTRYPOINT, TRAINING_ENTRYPOINT
from feedbax.host.store import Store
from feedbax.persistence.completion import refused_error

OUTPUT = Path(__file__).with_name("host.sql")
BASE_MS = 1_797_000_000_000
RNG = random.Random(18)

PROJECT_A = "external-" + "a" * 64
PROJECT_B = "external-" + "b" * 64
STORE_A = "5a2f0000-0000-4000-8000-00000000000a"
STORE_B = "5a2f0000-0000-4000-8000-00000000000b"
ROOT = {PROJECT_A: "/fixture/a/results", PROJECT_B: "/fixture/b/results"}
STORE = {PROJECT_A: STORE_A, PROJECT_B: STORE_B}
PYTHON = "/fixture/checkout/.venv/bin/python"


def dump(value) -> str:
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def digest() -> str:
    return "%064x" % RNG.getrandbits(256)


def request(kind: str, name: str) -> str:
    return f"{kind}:{name * 64}"[: len(kind) + 65]


def refusal(value) -> dict:
    return refused_error(Refused(value))


def launch(kind: str, project: str, request_id: str, *, bulk: int = 0, collected_resume: str | None = None) -> dict:
    payload: dict = {"request_id": request_id, "manifest_root": ROOT[project], "project_id": project}
    entry = {"train": TRAINING_ENTRYPOINT, "evaluate": EVALUATE_ENTRYPOINT, "light": LIGHT_ENTRYPOINT}.get(kind)
    if kind == "train":
        payload["canonical_request"] = {"request": [digest(), 29397], "documents": [[digest(), 163]]}
        payload["spec"] = {"trial_documents": {"model": {"filler": "".join(RNG.choices("abcdef0123456789", k=bulk))}}}
    elif kind == "evaluate":
        payload["canonical_request"] = {"request": [digest(), 510], "checkpoint": {"role": "checkpoint"}}
    elif kind == "light":
        payload["operation"] = {"name": "analyze", "filler": "".join(RNG.choices("abcdef0123456789", k=bulk))}
    if collected_resume is not None:
        payload["collected_resume"] = collected_resume
    return {
        "argv": [PYTHON], "env": {"JAX_PLATFORMS": "cpu"}, "cwd": "/fixture/checkout", "payload": payload,
        "warm_entrypoint": entry, "preload": [], "project_root": "/fixture/a" if entry else None,
        "environment_root": None,
    }


class Fixture:
    def __init__(self, db: sqlite3.Connection) -> None:
        self.db = db
        self.clock = BASE_MS
        self.cursor = 0

    def tick(self, seconds: float = 1.0) -> int:
        self.clock += int(seconds * 1000)
        return self.clock

    def event(self, job: str, project: str, kind: str, data: dict, at: int | None = None) -> None:
        self.db.execute(
            "INSERT INTO events(job, project, kind, data, time) VALUES (?,?,?,?,?)",
            (job, project, kind, dump(data), (at or self.tick(0.25)) / 1000),
        )

    def job(
        self, id: str, project: str, kind: str, state: str, *, request_id: str, run_key: str | None = None,
        outcome: dict | None = None, checkpoint: dict | None = None, continues: str | None = None,
        delivery: int = 0, stop_mode: str | None = None, event_error: str | None = None, seen: bool = False,
        before_conversion: bool = False, bulk: int = 600, progress: dict | None = None, collected_resume: str | None = None,
        events: int = 0, store: bool = True, phase: dict | None = None,
    ) -> None:
        submitted = self.tick(2)
        live = state in ("queued", "assigned", "running", "stopping")
        data = {"manifest_root": ROOT[project], "runtime": PYTHON, "label": kind.title(), "actor": {"client": "studio"}}
        if run_key is not None:
            data |= {"run_key": run_key, "stage_id": run_key, "scenario_id": "default", "coordinates": {}}
        self.db.execute(
            """INSERT INTO jobs(id, project, store_id, request, launch, slot, continues, data, state, stop_mode, phase,
                                progress, checkpoint, outcome, event_error, delivery, worker_pid, worker_token,
                                submitted_at_ms, ended_at_ms, before_conversion)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                id, project, STORE[project] if store else None, request_id,
                dump(launch(kind, project, request_id, bulk=bulk, collected_resume=collected_resume)),
                "light" if kind == "light" else "compute", continues, dump(data), state, stop_mode,
                dump(phase) if phase else None, dump(progress) if progress else None,
                dump(checkpoint) if checkpoint else None, dump(outcome) if outcome else None, event_error, delivery,
                4000 + len(id) if state in ("assigned", "running", "stopping") else None,
                digest()[:32] if state in ("assigned", "running", "stopping") else None,
                submitted, None if live else self.tick(RNG.randint(1, 40)), int(before_conversion),
            ),
        )
        self.event(id, project, "queued", {}, submitted)
        for number in range(events):
            self.event(id, project, "progress", {"fraction": number / max(events, 1), "completed": number, "total": events})
        if not live:
            ended = {"outcome": state}
            if outcome and ("exit" in outcome or "signal" in outcome):
                ended["error"] = outcome["error"]
            self.event(id, project, "reused" if state == "reused" else "terminal", ended)
        if seen:
            self.db.execute("INSERT INTO records VALUES (?,?)", (f"activity/seen/{id}", dump({"seen": True})))

    def edge(self, job: str, parent: str, *, satisfied: bool, completion: bool = False, publication: str = "") -> None:
        binding = dump({"dependency_job_id": parent, "checkpoint_selection": {"requested": [2, 4]}}) if completion else None
        self.db.execute(
            "INSERT INTO edges(job, parent, publication, satisfied, authenticated_completion, binding) VALUES (?,?,?,?,?,?)",
            (job, parent, publication, int(satisfied), int(completion), binding),
        )

    def reads(self, job: str, *requests: str) -> None:
        self.db.executemany(
            "INSERT INTO job_reads(job, request, store_id) SELECT ?, ?, store_id FROM jobs WHERE id=?",
            [(job, read, job) for read in requests],
        )


def populate(db: sqlite3.Connection) -> None:
    f = Fixture(db)
    train_1, train_2, train_3, train_4, train_5 = (request("train", c) for c in "12345")
    eval_1, eval_2, eval_3, eval_4, eval_5 = (request("evaluate", c) for c in "12345")
    light = [request("light", c) for c in "123456"]
    address = dump(["default", "baseline", "default"])

    # A Train interrupted with a checkpoint, resumed by an attempt that succeeded, with the events of a long run.
    f.job("t1", PROJECT_A, "train", "interrupted", request_id=train_1, run_key="train", delivery=1, events=40, bulk=40_000,
          outcome={"outcome": "interrupted", "signal": 9, "error": {"code": "worker_interrupted", "message": "Worker exited on SIGKILL."}},
          checkpoint={"checkpoint_root": f"{ROOT[PROJECT_A]}/checkpoints/t1", "completed_updates": 6},
          progress={"fraction": 0.75, "completed": 6, "total": 8}, phase={"phase": "running"})
    f.job("t1b", PROJECT_A, "train", "succeeded", request_id=train_1, run_key="train", continues="t1", delivery=1,
          events=12, seen=True, bulk=40_000, outcome={"outcome": "succeeded", "completed_updates": 8,
                                                      "receipt": {"manifest_id": "feedbax-training-run:t1b", "manifest_sha256": digest()}})
    # Trains that ended: failed with a checkpoint (resumable), stopped before a delivery (resumable), stopped later.
    f.job("t2", PROJECT_A, "train", "failed", request_id=train_2, run_key="train-2", delivery=1, events=6,
          outcome={"outcome": "failed", "exit": 137, "error": {"code": "worker_exit", "message": "Worker exited with status 137."}},
          checkpoint={"checkpoint_root": f"{ROOT[PROJECT_A]}/checkpoints/t2", "completed_updates": 2})
    f.job("t3", PROJECT_A, "train", "stopped", request_id=train_3, run_key="train-3", stop_mode="interrupt", outcome={"outcome": "stopped"})
    # Live jobs: a Train running, one stopping, an Evaluate queued for the running one, a light job queued on an edge.
    f.job("t4", PROJECT_A, "train", "running", request_id=train_4, run_key="train-4", delivery=2, events=8,
          checkpoint={"checkpoint_root": f"{ROOT[PROJECT_A]}/checkpoints/t4", "completed_updates": 4},
          progress={"fraction": 0.5, "completed": 4, "total": 8}, phase={"phase": "running"})
    f.job("t5", PROJECT_B, "train", "stopping", request_id=train_5, run_key="train-5", delivery=1, stop_mode="interrupt", events=3)
    f.job("e6", PROJECT_A, "evaluate", "queued", request_id=eval_5, run_key="live-evaluate")
    f.edge("e6", "t4", satisfied=False, completion=True)
    db.execute("INSERT INTO live_evaluations VALUES ('e6','t4',2)")
    f.job("l_wait", PROJECT_A, "light", "queued", request_id=light[5], run_key="analyze-wait")
    f.edge("l_wait", "t4", satisfied=False)
    f.job("a1", PROJECT_B, "light", "assigned", request_id=light[4], run_key="analyze-assigned", delivery=1)

    # Evaluates at one address, several attempts: one succeeded and seen, a rerun, and a failed rerun.
    f.job("e1", PROJECT_A, "evaluate", "succeeded", request_id=eval_1, run_key="baseline", delivery=1, seen=True, events=4,
          outcome={"outcome": "succeeded", "receipt": {"manifest_id": "feedbax-evaluate-attempt:e1"}, "store_success": [digest(), 6204]})
    f.edge("e1", "t1", satisfied=True, completion=True)
    f.job("e1b", PROJECT_A, "evaluate", "succeeded", request_id=eval_1, run_key="baseline", delivery=1, events=4,
          outcome={"outcome": "succeeded", "receipt": {"manifest_id": "feedbax-evaluate-attempt:e1b"}, "store_success": [digest(), 6204]})
    f.job("e1c", PROJECT_A, "evaluate", "failed", request_id=eval_1, run_key="baseline", delivery=1, events=2,
          outcome={"outcome": "failed", "error": {"code": "worker_exception",
                                                  "message": "'NoneType' object has no attribute 'shape'"}})
    f.job("e1r", PROJECT_A, "evaluate", "reused", request_id=eval_1, run_key="baseline", seen=True,
          outcome={"outcome": "reused", "retained_attempt": "e1b"})
    db.execute("INSERT INTO address_requests VALUES (?,?,?,?)", (PROJECT_A, ROOT[PROJECT_A], address, eval_1))
    db.execute("INSERT INTO address_requests VALUES (?,?,?,?)", (PROJECT_A, ROOT[PROJECT_A], dump(["default", "other", "default"]), eval_2))
    for job in ("e1", "e1b", "e1c", "e1r"):
        db.execute("INSERT INTO attempt_addresses VALUES (?,?,?,?)", (PROJECT_A, ROOT[PROJECT_A], address, job))
    f.event("e1", PROJECT_A, "redefined", {})
    f.job("e2", PROJECT_A, "evaluate", "succeeded", request_id=eval_2, run_key="other", delivery=1, events=2,
          outcome={"outcome": "succeeded", "receipt": {"manifest_id": "feedbax-evaluate-attempt:e2"}, "store_success": [digest(), 6204]})
    db.execute("INSERT INTO attempt_addresses VALUES (?,?,?,?)", (PROJECT_A, ROOT[PROJECT_A], dump(["default", "other", "default"]), "e2"))
    db.execute("INSERT INTO evaluation_points VALUES ('e1', 1, ?)", (dump({"completed_updates": 2}),))

    # One ended job for each writer of a job's error: a declared Refusal and an undeclared {code, message}.
    f.job("w_declared", PROJECT_A, "light", "failed", request_id=light[0], run_key="analyze-1", delivery=1,
          outcome={"outcome": "failed", "error": refusal(ProjectMissing(project="gone"))})
    f.job("w_cannot", PROJECT_A, "light", "failed", request_id=light[1], run_key="analyze-2", delivery=1, seen=True,
          outcome={"outcome": "failed", "error": {"code": "cannot_run", "path": "/steps/analyze/source", "message": "No such source."}})
    f.job("w_params", PROJECT_A, "light", "failed", request_id=light[2], run_key="analyze-3", delivery=1,
          outcome={"outcome": "failed", "error": {"code": "operation_parameters_invalid", "message": "window must be positive"}})
    f.job("w_import", PROJECT_A, "evaluate", "failed", request_id=eval_3, run_key="import", delivery=1,
          outcome={"outcome": "failed", "error": {"code": "worker_import_failed", "message": "No module named 'rlrmp'"}})
    f.job("l_launch", PROJECT_A, "evaluate", "interrupted", request_id=eval_4, run_key="signal", delivery=1,
          outcome={"outcome": "interrupted", "signal": 15, "error": {"code": "worker_interrupted", "message": "Worker exited on SIGTERM."}})
    f.job("d_checkout", PROJECT_A, "evaluate", "failed", request_id=request("evaluate", "6"), run_key="checkout",
          outcome={"outcome": "failed", "error": refusal(CheckoutRemoved(path="/fixture/checkout"))})
    f.job("d_blocked", PROJECT_A, "evaluate", "blocked", request_id=request("evaluate", "7"), run_key="unreadable",
          outcome={"outcome": "blocked", "error": refusal(OutputUnreadable(producer="t1", output="checkpoint"))})
    f.job("d_stopped", PROJECT_A, "evaluate", "interrupted", request_id=request("evaluate", "8"), run_key="service", delivery=1,
          stop_mode="interrupt", outcome={"outcome": "interrupted", "error": {"code": "service_stopped", "message": "The background service stopped."}})
    f.job("s_publication", PROJECT_A, "evaluate", "failed", request_id=request("evaluate", "9"), run_key="publication", delivery=1,
          outcome={"outcome": "failed", "receipt": None, "error": {"code": "publication_failed", "message": "[Errno 2] No such file: '/fixture/a/results/x'"}})
    f.job("s_events", PROJECT_A, "evaluate", "failed", request_id=request("evaluate", "a"), run_key="events", delivery=1,
          event_error="Worker event exceeds size limit.",
          outcome={"outcome": "failed", "error": {"code": "worker_event_protocol", "message": "Worker event exceeds size limit."}})
    f.job("s_request", PROJECT_A, "evaluate", "blocked", request_id=request("evaluate", "b"), run_key="invalid",
          outcome={"outcome": "blocked", "error": {"code": "invalid_request", "message": "bad selection"}})
    f.job("s_protocol", PROJECT_A, "evaluate", "failed", request_id=request("evaluate", "c"), run_key="protocol",
          outcome={"outcome": "failed", "error": {"code": "live_evaluation_protocol", "message": "Train gave no checkpoint."}})
    f.job("r_explicit", PROJECT_A, "evaluate", "blocked", request_id=request("evaluate", "d"), run_key="explicit",
          outcome={"outcome": "blocked", "error": {"code": "explicit_run_required", "message": "This request requires explicit Run."}})
    f.job("r_unconfirmed", PROJECT_A, "evaluate", "blocked", request_id=request("evaluate", "e"), run_key="unconfirmed",
          outcome={"outcome": "blocked", "error": {"code": "runs_unconfirmed", "message": "Evaluate was not confirmed to start: too slow."}})
    f.job("g_earlier", PROJECT_B, "evaluate", "failed", request_id=request("evaluate", "f"), run_key="earlier",
          outcome={"outcome": "failed", "error": {"code": "admitted_by_earlier_release", "message": AdmittedByEarlierRelease().text()}})
    f.job("g_blocked", PROJECT_A, "evaluate", "blocked", request_id=request("evaluate", "0"), run_key="after",
          outcome={"outcome": "blocked", "error": {"code": "dependency_ended", "message": "A prerequisite ended before satisfying this job."}})
    f.edge("g_blocked", "w_import", satisfied=False)
    f.job("n1", PROJECT_A, "light", "not_chosen", request_id=request("light", "7"), run_key="not-chosen", outcome={"outcome": "not_chosen"})
    f.job("bare", PROJECT_B, "train", "failed", request_id="failing", store=False, delivery=1,
          outcome={"outcome": "failed", "exit": 3, "error": {"code": "worker_exit", "message": "Worker exited with status 3."}})

    # A queued job whose reuse of a result is deferred, in each policy, and one that read held outputs.
    f.job("d1", PROJECT_A, "evaluate", "queued", request_id=eval_1, run_key="baseline")
    receipt = dump({"manifest_id": "feedbax-evaluate-attempt:e1b", "manifest_sha256": digest()})
    db.execute("INSERT INTO deferred_reuses VALUES ('d1','e1b',?,'selected',30.0,?,0)",
               (receipt, dump([ROOT[PROJECT_A]])))
    f.job("d2", PROJECT_B, "evaluate", "queued", request_id=eval_2, run_key="automatic")
    db.execute("INSERT INTO deferred_reuses VALUES ('d2','e2',?,'automatic',5.0,?,1)", (receipt, dump([ROOT[PROJECT_B]])))
    f.job("l1", PROJECT_A, "light", "succeeded", request_id=light[3], run_key="analyze-4", delivery=1, events=2,
          outcome={"outcome": "succeeded", "products": {"result": [{"role": "dataset", "name": "result"}]}})
    for role, name, size in (("dataset", "result", 4096), ("model", "final", 99_000), ("dataset", "summary", 512)):
        db.execute("INSERT INTO held_outputs VALUES (?,?,?,?,?,?,?)", (STORE_A, light[3], role, name, "l1", digest(), size))
    f.reads("e6", train_4)
    f.reads("l_wait", train_4, eval_1)
    f.reads("t4", eval_2)
    f.reads("w_params", eval_1, eval_2, light[3])
    f.reads("e1c", train_1)

    # Rows from before a Store's conversion, which every read hides.
    f.job("c1", PROJECT_A, "evaluate", "failed", request_id=request("evaluate", "1")[:-1] + "9", run_key="converted", before_conversion=True,
          outcome={"outcome": "failed", "error": {"code": "worker_exit", "message": "Worker exited with status 1."}})
    f.job("c2", PROJECT_A, "train", "interrupted", request_id=request("train", "9"), run_key="converted-train", before_conversion=True,
          delivery=1, outcome={"outcome": "interrupted", "error": {"code": "admitted_by_earlier_release", "message": "run it again"}})
    # A job continuing an attempt collected from another Host: it names it in its launch and has no row for it.
    f.job("k1", PROJECT_B, "train", "failed", request_id=request("train", "8"), run_key="collected", delivery=1,
          collected_resume="collected-attempt", outcome={"outcome": "failed", "error": {"code": "worker_exit", "message": "Worker exited with status 2."}},
          checkpoint={"checkpoint_root": f"{ROOT[PROJECT_B]}/checkpoints/k1", "completed_updates": 3})

    # Other tables.
    db.execute("UPDATE session_stream SET id=?", ("%032x" % RNG.getrandbits(128),))
    for key, cursor in (("t1", 1), ("t1", 2), ("t1b", 3)):
        db.execute("INSERT OR IGNORE INTO publications VALUES (?,?,?,?)", (key, f"checkpoint:{cursor}", cursor, dump({"updates": cursor})))
    db.execute("INSERT INTO records VALUES ('activity/layout', ?)", (dump({"columns": 3}),))
    db.execute("INSERT INTO memory_limit VALUES (1, ?)", (8 << 30,))
    db.execute("INSERT INTO memory_claims(job, delivery, claim, need, least, device_limit, granted) VALUES ('t4',2,1,766446480,766446480,NULL,766446480)")
    # A rejected completion of a job from before a conversion, which a real record holds.
    db.execute("INSERT INTO completion_rejections VALUES ('c1','t2',?,'completion','The checkpoint has no manifest.')", ("t2-candidate",))
    db.execute("INSERT INTO completion_rejections VALUES ('e6','t2',?,'completion','The checkpoint has no manifest.')", ("t2-candidate",))
    db.execute("INSERT INTO viewer_holds VALUES (?,?,?)", (STORE_A, light[3], (BASE_MS + 600_000) / 1000))
    for token, jobs in (("submit-1", ["t1", "e1"]), ("submit-2", ["e1b"])):
        record = {"project": PROJECT_A, "command": {"store": ROOT[PROJECT_A]}, "runs": {}}
        db.execute("INSERT INTO submissions VALUES (?,?,?)", (
            digest()[:32], token, dump({"record": record, "items": [{"job_id": job, "disposition": "admitted"} for job in jobs]}),
        ))
    # An unrelated project's address and an old Evaluate's address, whose current request was redefined.
    db.execute("INSERT INTO address_requests VALUES (?,?,?,?)", (PROJECT_B, ROOT[PROJECT_B], dump(["default", "automatic", "default"]), eval_2))
    db.execute("INSERT INTO attempt_addresses VALUES (?,?,?,?)", (PROJECT_B, ROOT[PROJECT_B], dump(["default", "automatic", "default"]), "d2"))
    for kind, data in (
        ("phase", {"phase": "importing"}), ("accepted", {}), ("binding", {"binding_path": f"{ROOT[PROJECT_A]}/checkpoints/t1/binding.json", "binding_sha256": digest()}),
        ("publication", {"key": "checkpoint:2", "elapsed_seconds": 2.0}), ("memory_claim", {"claim": 1, "need": 766446480, "least": 766446480}),
        ("memory_use", {"predicted": 1919888, "measured": 290914304}), ("frame", {"completed_updates": 2, "trajectory": {"n_steps": 80, "filler": "x" * 2000}}),
        ("log", {"stream": "stdout", "line": "out line", "truncated": False}), ("host_resumed", {}),
    ):
        f.event("t1", PROJECT_A, kind, data)
    f.event("t1b", PROJECT_A, "continued", {})
    f.event("e1", PROJECT_A, "evaluation_placement", {"location": "live", "reason": "within_budget"})
    f.event("e1", PROJECT_A, "dependency_bound", {"dependency_job_id": "t1", "checkpoint_selection": {"requested": [2, 4]}})
    # An address whose request names no attempt: a submission answered from the Store with no job.
    db.execute("INSERT INTO address_requests VALUES (?,?,?,?)", (PROJECT_A, ROOT[PROJECT_A], dump(["default", "answered", "default"]), eval_3))
    # Progress events kept after their job ended: a stopped Train's, beside the ended Evaluates'.
    for number in range(3):
        f.event("t3", PROJECT_A, "progress", {"fraction": number / 3, "completed": number, "total": 3})


def sql_dump(db: sqlite3.Connection) -> str:
    """The tables as the database holds them, each table's rows with named columns in a fixed order, then its indexes
    and triggers, which would otherwise count the rows again as they are restored."""
    lines = ["BEGIN TRANSACTION;"]
    master = db.execute(
        "SELECT type, name, tbl_name, sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
    ).fetchall()
    lines += [sql + ";" for kind, _, _, sql in master if kind == "table"]
    for table in (name for kind, name, _, _ in master if kind == "table"):
        columns = [row[1] for row in db.execute(f"PRAGMA table_xinfo({table})") if row[6] == 0]
        order = [row[1] for row in sorted(db.execute(f"PRAGMA table_info({table})"), key=lambda row: row[5]) if row[5]] or ["rowid"]
        expressions = ", ".join(f'quote("{column}")' for column in columns)
        for values in db.execute(f'SELECT {expressions} FROM "{table}" ORDER BY {", ".join(order)}'):
            lines.append(f'INSERT INTO "{table}"({", ".join(columns)}) VALUES({", ".join(values)});')
    lines += [sql + ";" for kind, _, _, sql in master if kind != "table"]
    lines += ["COMMIT;", f"PRAGMA user_version={ladder.VERSION};", ""]
    return "\n".join(lines)


def main() -> None:
    assert ladder.VERSION == 18, f"The Host database is at version {ladder.VERSION}; the dump of version 18 stays as it is."
    with tempfile.TemporaryDirectory() as directory:
        database = Path(directory) / "host.sqlite"
        Store(database).db.close()
        with closing(sqlite3.connect(database, isolation_level=None)) as db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN")
            populate(db)
            # The index a release before the ladder made, which a record whose jobs already named their Store kept
            # through every step to 18.
            db.execute(
                """CREATE UNIQUE INDEX one_live_job ON jobs(project, request)
    WHERE state IN ('queued','assigned','running','stopping')"""
            )
            db.execute("COMMIT")
            OUTPUT.write_text(sql_dump(db))


if __name__ == "__main__":
    main()
