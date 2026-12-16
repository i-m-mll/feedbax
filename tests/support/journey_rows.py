"""The journey's operations, the edits they make and the fixtures every journey test begins from."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from copy import deepcopy
import fcntl
import hashlib
import shutil
import json
import re
import uuid
from pathlib import Path

import pytest

import feedbax

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.persistence import artifact_custody
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from tests.support.journey import (
    CODE_PACKAGE, FORCE, STEPS, Journey, Reference, Saved, authored, code_installed, dataset_media, install_code, made, project_id,
    relocate, run_reference, write_code,
)
from feedbax.persistence.request_restatement import SET_ASIDE, _substituted
from feedbax.validity.source import plugin_packages
from tests.support.store_format import format_five, release_product

ROW = "conditions@mass=nominal--model=default"
"""One row of the not-kept Evaluate."""
READER = "resp:network=mass=nominal--model=default"
"""The row of the swept Analyze that reads `ROW`."""
FRESH = "nothing run"
"""The state of a project before its first Run, which begins a row's state."""


def _figure(definition: dict) -> None:
    definition["documents"]["velocity-figure"]["payload"]["theme"] = "plotly_dark"


def _peek(ddof: int) -> Callable[[dict], None]:
    """Add `peek`, an Analyze of each row of the not-kept Evaluate that reads its force, which no other step reads."""

    def edit(definition: dict) -> None:
        documents = definition["documents"]
        documents["peek-analysis"] = {"label": "Peek", "schema": documents["resp-analysis"]["schema"], "payload": {
            "inputs": {"states": {"kind": "dataset"}},
            "operations": {"force": {
                "label": "Force", "operation": "feedbax.summarize",
                "params": {"variable": FORCE, "over": ["trial"], "ddof": ddof},
                "inputs": {"dataset": {"input": "states"}},
            }},
        }}
        definition["steps"]["peek"] = {
            "label": "Peek", "kind": "analyze", "base": {"document": "peek-analysis"},
            "inputs": {"states": {"step": "conditions"}},
            "sweep": {"axes": {"network": {"label": "Network", "input": "states"}}},
        }

    edit.__name__ = f"peek_{ddof}"
    return edit


PEEK, PEEK_AGAIN = _peek(1), _peek(0)


def _unpeek(definition: dict) -> None:
    del definition["steps"]["peek"], definition["documents"]["peek-analysis"]


def _apply(journey: Journey, plan_command: tuple[str, ...], *options: str) -> None:
    plan = journey.succeeds(*plan_command)
    assert not plan.get("refusals"), plan
    journey.succeeds(*plan_command, "--apply", plan["plan"] if "plan" in plan else plan["id"], *options)


def edit_figure(journey: Journey) -> None:
    """Edit the figure: Run makes the figure and the Report again, and nothing else."""
    journey.edit(_figure)
    submission = journey.run()
    admitted = {
        json.JSONDecoder().raw_decode(item["run_key"])[0][1]
        for item in submission["items"] if item["disposition"] == "admitted"
    }
    assert admitted <= {"analyze", "report"}, admitted


def _resp(definition: dict) -> None:
    """Align `resp` to the target at the first transition, which changes what every `resp` row makes."""
    definition["documents"]["resp-analysis"]["payload"]["operations"]["align"]["params"]["target_transition"] = 1


def add_reader(journey: Journey) -> None:
    """Add a reader of a field of the not-kept Evaluate that nothing read: Run makes the Evaluate's rows again for it,
    and nothing else that read them before. A reader of those rows is admitted to wait for them and then reuses its
    result, so what Run made is read from the jobs' outcomes."""
    journey.edit(PEEK)
    submission = journey.run()
    outcomes = {job["id"]: job["state"] for job in journey.host.jobs()}
    made = {
        json.JSONDecoder().raw_decode(item["run_key"])[0][1]
        for item in submission["items"] if item["disposition"] == "admitted" and outcomes[item["job_id"]] != "reused"
    }
    assert made <= {"conditions", "peek"}, made


def _every_rate(definition: dict) -> None:
    """The Evaluate takes every run of the second Train, not only its high rate."""
    del definition["steps"]["conditions"]["inputs"]["subject"][1]["where"]


def add_subject(journey: Journey) -> None:
    """Add a run of the second Train to the Evaluate's subjects, a value of the axis the swept Analyze reads: Run makes
    the new Evaluate rows and the swept Analyze's rows that read them, and the steps that stack those rows, but no
    row of the swept Analyze it made before."""
    def responses() -> set[str]:
        return {result["request_id"] for result in journey.succeeds("result", "outputs", "resp")["results"]}

    before = responses()
    journey.edit(_every_rate)
    submission = journey.run()
    admitted = [
        json.JSONDecoder().raw_decode(item["run_key"])[0][1]
        for item in submission["items"] if item["disposition"] == "admitted"
    ]
    after = responses()
    assert set(admitted) <= {"conditions", "resp", "analyze", "report"}, admitted
    assert before < after and admitted.count("resp") == len(after - before), (admitted, before, after)


def _renamed_rate(definition: dict) -> None:
    """The second Train's rate ``high`` renamed ``fast``, its value unchanged, and the Evaluate's subject rule with it."""
    values = definition["steps"]["train_b"]["sweep"]["axes"]["rate"]["values"]
    values["fast"] = values.pop("high")
    (rate,) = definition["steps"]["conditions"]["inputs"]["subject"][1]["where"]["clauses"][0]["rate"]
    rate["id"] = "fast"


def rename_value(journey: Journey) -> None:
    """Rename a value of the second Train's axis, which the Evaluate reads one run of as a subject and the Best Evaluate
    ranks over: no Train and no Evaluate has a new request, and Run makes no Train and no Best Evaluate. It makes the
    Analyzes that stack the Evaluate's renamed runs, and what reads them; the Evaluate runs again only to make the
    outputs it does not keep for them."""
    def requests() -> set[str]:
        listed = journey.succeeds("result", "outputs", "train", "train_b", "train_c", "conditions", "best", "synth_eval")
        return {result["request_id"] for result in listed["results"]}

    before = requests()
    journey.edit(_renamed_rate)
    submission = journey.run()
    outcomes = {job["id"]: job["state"] for job in journey.host.jobs()}
    made = {
        json.JSONDecoder().raw_decode(item["run_key"])[0][1]
        for item in submission["items"] if item["disposition"] == "admitted" and outcomes[item["job_id"]] != "reused"
    }
    assert requests() == before
    assert made <= {"conditions", "resp", "analyze", "report"}, made


def _selected(definition: dict) -> None:
    """Add `selected`, an Analyze that reads the heavy runs of the not-kept Evaluate by a `where` rule, restricts them
    to their first condition with a select, and draws a field of the select's output that the select opens."""
    documents = definition["documents"]
    documents["selected-analysis"] = {"label": "Selected", "schema": documents["resp-analysis"]["schema"], "payload": {
        "inputs": {"states": {"kind": "dataset"}},
        "operations": {"first": {
            "label": "First condition", "operation": "feedbax.select", "inputs": {"dataset": {"input": "states"}},
            "params": {"dimension": "condition", "selection": {"kind": "position", "to": 1}},
        }},
        "views": {"totals": {"label": "Totals", "inputs": {"states": {"element": "first", "product": "dataset"}}, "figure": {
            "data": ["states"], "layout": {"panel": {"row": 1, "col": 1}}, "layers": {"total": {
                "role": "states", "panel": "panel", "mark": "points", "group": ["member", "checkpoint"],
                "encode": {"x": "condition", "y": "objective/total"},
            }},
        }}},
    }}
    definition["steps"]["selected"] = {
        "label": "Selected", "kind": "analyze", "base": {"document": "selected-analysis"},
        "inputs": {"states": [{"step": "conditions", "where": {"rule": "mass=heavy"}}]},
    }


def add_select_figure(journey: Journey) -> None:
    """Add a figure over a select of the not-kept Evaluate's runs chosen by a `where` rule, naming a field the select
    opens: Run makes the select and the figure, and each job succeeds."""
    journey.edit(_selected)
    submission = journey.run()
    admitted = {
        json.JSONDecoder().raw_decode(item["run_key"])[0][1]
        for item in submission["items"] if item["disposition"] == "admitted"
    }
    assert "selected" in admitted, admitted


def _identity_selects(definition: dict) -> None:
    """Add `same`, an Analyze of `resp`'s kept `align/velocity` with two chained selects that choose every condition,
    the second reading the first's dataset."""
    documents = definition["documents"]
    every = {"dimension": "condition", "selection": {"kind": "position"}}
    documents["same-analysis"] = {"label": "Same", "schema": documents["resp-analysis"]["schema"], "payload": {
        "inputs": {"states": {"kind": "dataset"}},
        "operations": {
            "first": {"label": "First", "operation": "feedbax.select", "inputs": {"dataset": {"input": "states"}}, "params": every},
            "second": {
                "label": "Second", "operation": "feedbax.select",
                "inputs": {"dataset": {"element": "first", "product": "dataset"}}, "params": every,
            },
        },
    }}
    definition["steps"]["same"] = {
        "label": "Same", "kind": "analyze", "base": {"document": "same-analysis"},
        "inputs": {"states": {"step": "resp", "element": "align", "product": "velocity"}},
    }


def add_identity_select(journey: Journey) -> None:
    """Add an Analyze whose second select reads the dataset of a first select that chose everything, so its output is
    byte-identical to the dataset it holds open while it publishes: Run admits `same`, and its jobs succeed.
    Caught: publishing an object already in the Store fails the reader of it with "canonical artifact identity changed
    during read"."""
    journey.edit(_identity_selects)
    submission = journey.run()
    admitted = {
        json.JSONDecoder().raw_decode(item["run_key"])[0][1]
        for item in submission["items"] if item["disposition"] == "admitted"
    }
    assert "same" in admitted, admitted


def stop_keeping_and_keep(journey: Journey) -> None:
    journey.succeeds("result", "stop-keeping", "resp/align")
    journey.succeeds("result", "keep", "resp/align")


def keep_field(journey: Journey) -> None:
    """Keep a field of the not-kept Evaluate that its readers read, then Run."""
    journey.succeeds("result", "keep", "conditions", "--output", "/v1/model/state/plant/effector~1velocity")
    journey.run()


def release(journey: Journey) -> None:
    """Stop keeping an Analyze's output and remove it from the Store, as Remove Kept Result does."""
    journey.succeeds("result", "stop-keeping", "resp/align", "--remove-kept")


def release_target(journey: Journey) -> None:
    """Stop keeping the field the not-kept Evaluate keeps, and release it with `store retire --not-kept`."""
    journey.succeeds("result", "stop-keeping", "conditions", "--output", "/v1/task/output/target_pos")
    _apply(journey, ("store", "retire", ".", "--not-kept"), "--reason", "journey")


def open_figure(journey: Journey) -> None:
    """Open the trial replay of the not-kept Evaluate's row, which draws its Task outputs where it can read them: one
    the Store does not keep and the Host does not hold is never opened as kept. When what it must draw is not kept,
    it is refused as not kept; Recompute Result makes it again, and the replay then draws."""
    step, row = ROW.split("@")
    key = {"variant": "default", "step": step, "row": row}
    (request,) = {
        result["request_id"] for result in journey.succeeds("result", "outputs", step)["results"] if result["address"] == ROW
    }
    with journey.api() as client:
        api = f"/api/projects/{project_id(journey.folder)}"
        revision = client.get(api).json()["revision"]

        def replay():
            view = SuccessView(journey.store)
            job = view.read_receipt(authored(view, request)).attempt
            return client.post(f"{api}/evaluate-replay", json={
                "revision": revision, "key": key, "job_id": job, "show": {"kind": "trials"},
            })

        shown = replay()
        if shown.status_code == 422:
            assert [refusal["code"] for refusal in shown.json()["refusals"]] == ["output_not_kept"], shown.text
            recomputed = client.post(f"{api}/result-keeping/recompute", json={
                "revision": revision, "token": "journey", "key": key, "request_ids": [request],
            })
            assert recomputed.status_code == 202, recomputed.text
            journey.settle(project_id(journey.folder))
            shown = replay()
        assert shown.status_code == 200, shown.text


def released(journey: Journey) -> set[str]:
    """The requests of the Analyze step `release` removes an output of."""
    return {result["request_id"] for result in journey.succeeds("result", "outputs", "resp")["results"]}


def read_figure_mean(journey: Journey) -> None:
    """Show the Analyze's figure on the trial clock under Mean, which reads the clock of the not-kept Evaluate behind
    the Analyze the figure reads: it draws, with no output of that Evaluate kept or held for it."""
    from feedbax.contracts.effective_success import read_effective_request
    from feedbax.contracts.figure_document import FigureDocument, reads_trial_clock

    def on_clock(receipt) -> bool:
        document = getattr(read_effective_request(receipt, journey.store.get_object).spec, "document", None)
        return isinstance(document, FigureDocument) and any(map(reads_trial_clock, document.layers))

    view = SuccessView(journey.store)
    renders = {view.read_receipt(ref).request.id for ref in view.attempt_refs().values()}
    (job,) = {
        receipt.attempt for receipt in (view.read_receipt(authored(view, request)) for request in renders
                                        if request.startswith("render:"))
        if on_clock(receipt)
    }
    with journey.api() as client:
        api = f"/api/projects/{project_id(journey.folder)}"
        drawn = client.post(f"{api}/figures/mean", json={
            "revision": client.get(api).json()["revision"], "job_id": job, "mean": {"align": "move"},
        })
    if drawn.status_code == 200:
        assert drawn.json()["figure"]["data"]
        return
    (refusal,) = drawn.json()["refusals"]
    assert drawn.status_code == 422 and refusal["code"] == "output_not_kept", drawn.text
    assert refusal["producer"] in released(journey), drawn.text


def collect(journey: Journey) -> None:
    """Apply a collection that keeps no past result, and empty the trash."""
    _apply(journey, ("store", "gc", ".", "--keep", "none"))
    journey.succeeds("store", "gc", ".", "--empty")


def retire(journey: Journey) -> None:
    """Retire the Report's result, which nothing reads, then Run, which makes it again."""
    listed = journey.succeeds("result", "outputs", "report")
    (request,) = {result["request_id"] for result in listed["results"]}
    _apply(journey, ("store", "retire", ".", "--request", request), "--reason", "journey")
    journey.run()


def _train_refs(store: ImmutableArtifactBlobProvider) -> dict[str, dict | None]:
    """The value of each ref that names a Train attempt's or request's progress."""
    return {
        f"{kind}/{path.name}": store.read_ref(f"{kind}/{path.name}")
        for kind in ("jobs", "held") for path in sorted((store.root / "refs" / kind).glob("*"))
    }


def _rewritten(journey: Journey, rewrite: Callable[[ImmutableArtifactBlobProvider], None]) -> None:
    """Rewrite the Store as an earlier format wrote it, as a Store an earlier release made is, and serve it. Its
    conversion gives back the Train refs it held."""
    journey.stop()
    held = _train_refs(journey.store)
    rewrite(journey.store)
    artifact_custody._opened.discard(journey.store.root.resolve())
    journey.serve("host")
    assert held and _train_refs(journey.store) == held


BEFORE = {"blocked-before-conversion": "blocked", "queued-before-conversion": "queued"}
"""The rows `format 5 Store and Host` adds, by id, with their states."""


REACHED = {
    "unreached-before-conversion": ("blocked", "project"),
    "copy-queued": ("queued", "copy"),
    "copy-interrupted": ("interrupted", "copy"),
    "absent-blocked": ("blocked", "absent"),
    "later-blocked": ("blocked", "later"),
}
"""The rows `format 5 Store and Host` adds of Stores the Host reaches only through them, by id, with their states and
the Store each names (`_reached_roots`)."""


def _reached_roots(journey: Journey) -> dict[str, Path]:
    """The Stores `REACHED` names: the project's, a copy of it, a path with nothing at it, and one a later release
    wrote."""
    return {
        "project": journey.folder / "results", "copy": journey.root / "copied-results",
        "absent": journey.root / "absent-results", "later": journey.root / "later-results",
    }


def _reached_columns(columns: list[str], job: str, root: Path) -> tuple[str, list[str]]:
    """The expressions of ``columns`` that copy a finished row as `REACHED`'s ``job`` of the Store at ``root``, and
    their parameters. A row of another Store is of another project."""
    state, store = REACHED[job]
    bound = {
        "id": job, "state": state, "launch": str(root),
        "request": hashlib.sha256(job.encode()).hexdigest() if store == "project" else None,
        "project": None if store == "project" else f"other-{store}",
        "outcome": json.dumps({"outcome": "blocked", "error": {
            "code": "dependency_ended", "message": "A prerequisite ended before satisfying this job.",
        }}) if state == "blocked" else None,
    }
    templates = {
        "launch": "json_set(launch, '$.payload.manifest_root', ?)", "request": "substr(request, 1, instr(request, ':')) || ?",
    }
    fixed = {
        "checkpoint": "NULL", "worker_pid": "NULL", "worker_token": "NULL", "unsatisfied_edges": "0", "store_id": "NULL",
        "outcome": "NULL", "ended_at_ms": "ended_at_ms" if state == "blocked" else "NULL",
    }
    expressions, parameters = [], []
    for name in columns:
        if bound.get(name) is not None:
            expressions.append(templates.get(name, "?"))
            parameters.append(bound[name])
        else:
            expressions.append(fixed.get(name, name))
    return ", ".join(expressions), parameters


def _store_bytes(root: Path) -> dict[str, bytes]:
    """The bytes of the Store at ``root``'s ``store.json`` and refs, which a conversion rewrites."""
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in [root / "store.json", *sorted((root / "refs").rglob("*"))] if path.is_file()
    }


def _format_five_with_host(journey: Journey) -> None:
    """Rewrite the Store as format 5 wrote it and the Host's rows as the release that wrote it left them: each row
    states its request's id and object as format 5 does. Two more rows are from before as well: a copy of an Evaluate
    blocked when a prerequisite ended, and a copy of an Analyze queued with nothing to wait for, whose request the
    Host's scheduler would decode. The stacked Analyze's summary, which a Train reads, is released as that release
    could (`release_product`). The Host also holds rows of other Stores (`REACHED`): unfinished rows of a copy of the
    Store at another path, and a blocked row each of a Store path with nothing at it and of a Store a later release
    wrote; and a blocked row of the Store whose request no ref reaches. The Host starts and converts no Store: it ends
    every unfinished row of the two format 5 Stores as admitted by an earlier release and leaves the other two rows.
    The project's Store converts on the first call from its project. Caught: the Host converts a Store reached through
    a job row; a row of a Store below the format, whose request no record lists, is left unfinished; a Store it cannot
    read stops the Host."""
    import sqlite3

    from feedbax.contracts.refusal import AdmittedByEarlierRelease
    from feedbax.persistence.artifact_custody import _encode_store_document

    journey.stop()
    done = format_five(journey.store)
    release_product(journey.store, "feedbax.summarize", SUMMARY["product"])
    earlier = {new: old for new, old in (done.strings | done.ids).items() if new != old}
    pattern = re.compile("|".join(map(re.escape, sorted(earlier, key=len, reverse=True))))

    def sized(text: str) -> str:
        """``text`` with each object it names by digest and size, as JSON, named by format 5's."""
        try:
            value = json.loads(text)
        except ValueError:
            return text
        return json.dumps(_substituted(value, done), separators=(",", ":")) if isinstance(value, dict | list) else text
    with sqlite3.connect(journey.root / "host" / "host.sqlite") as database:
        columns = [name for (_, name, *_) in database.execute("PRAGMA table_info(jobs)") if name != "seq"]
        texts = ("request", "launch", "data", "outcome", "checkpoint", "train_entry")
        for row in database.execute(f"SELECT id, {', '.join(texts)} FROM jobs").fetchall():
            database.execute(
                f"UPDATE jobs SET {', '.join(f'{name}=?' for name in texts)} WHERE id=?",
                (*(value and pattern.sub(lambda found: earlier[found[0]], sized(value)) for value in row[1:]), row[0]),
            )
        olds = {"evaluate": set(done.ids.values()), "analyze": set(earlier.values())}
        for job, kind in zip(BEFORE, ("evaluate", "analyze")):
            source = next(
                found for found, request in database.execute(
                    "SELECT id, request FROM jobs WHERE state='succeeded' AND request LIKE ? ORDER BY seq", (f"{kind}:%",),
                ) if request in olds[kind]
            )
            ended = BEFORE[job] == "blocked"
            copied = {
                "id": "?", "state": "?", "outcome": "?", "checkpoint": "NULL", "worker_pid": "NULL",
                "worker_token": "NULL", "unsatisfied_edges": "0", "ended_at_ms": "ended_at_ms" if ended else "NULL",
            }
            database.execute(
                f"INSERT INTO jobs ({', '.join(columns)}) SELECT {', '.join(copied.get(name, name) for name in columns)} "
                "FROM jobs WHERE id=?",
                (job, BEFORE[job], json.dumps({"outcome": "blocked", "error": {
                    "code": "dependency_ended", "message": "A prerequisite ended before satisfying this job.",
                }}) if ended else None, source),
            )
        roots = _reached_roots(journey)
        shutil.copytree(roots["project"], roots["copy"])
        roots["later"].mkdir()
        (roots["later"] / "store.json").write_bytes(_encode_store_document({"format": 99, "id": str(uuid.uuid4())}))
        source = database.execute("SELECT id FROM jobs WHERE state='succeeded' ORDER BY seq").fetchone()[0]
        for job, (_, store) in REACHED.items():
            selected, parameters = _reached_columns(columns, job, roots[store])
            database.execute(
                f"INSERT INTO jobs ({', '.join(columns)}) SELECT {selected} FROM jobs WHERE id=?", (*parameters, source),
            )
    held_bytes = {root: _store_bytes(path) for root, path in roots.items()}
    artifact_custody._opened.discard(roots["project"].resolve())
    journey.serve("host")
    assert {root: _store_bytes(path) for root, path in roots.items()} == held_bytes
    rows = {job["id"]: job for job in journey.jobs() if job["id"] in REACHED.keys() | BEFORE.keys()}
    admitted = ("failed", AdmittedByEarlierRelease().code)
    assert {job: (row["state"], row["outcome"]["error"]["code"]) for job, row in rows.items()} == {
        job: ("blocked", "dependency_ended") if REACHED.get(job, (None, "project"))[1] in ("absent", "later")
        else admitted for job in REACHED.keys() | BEFORE.keys()
    }, rows
    journey.failed |= BEFORE.keys() | {job for job, (_, store) in REACHED.items() if store == "project"}


def _set_aside_reader(definition: dict) -> None:
    """Add a Train that reads the stacked Analyze's summary, and a figure of the loss of a Train that reads its
    probe, whose request id the conversion changes."""
    steps = definition["steps"]
    train = deepcopy(steps["train"]) | {"label": "Trained on the released summary", "inputs": {"summary": SUMMARY}}
    train["base"]["inline"]["method"] = "journey_code.summary_read"
    steps["aside_train"] = train
    steps["probed"] = deepcopy(train) | {"label": "Trained on the probe", "inputs": {"summary": PROBE}}
    steps["loss_figure"] = {"label": "Loss", "kind": "analyze", "inputs": {"metrics": {"step": "probed"}}, "base": {"inline": {
        "inputs": {"metrics": {"kind": "dataset"}},
        "views": {"loss": {"label": "Loss", "inputs": {"metrics": {"input": "metrics"}}, "figure": {
            "data": ["metrics"], "layout": {"loss": {"row": 1, "col": 1}},
            "layers": {"loss": {
                "role": "metrics", "panel": "loss", "mark": "line", "encode": {"x": "update", "y": "train_loss"},
            }},
        }}},
    }}}


def add_set_aside_reader(journey: Journey) -> None:
    """Run a new Train that reads the stacked Analyze's summary, whose header states its members' step labels, and a
    figure of a new Train that reads its probe."""
    journey.edit(_set_aside_reader)
    journey.run("aside_train", "loss_figure")


SIDE_RUNS = ("probed", "aside_train")
"""The Trains `retire and side run` launches a side run of: one the conversion restates, one it sets aside."""


def retire_and_side_run(journey: Journey) -> None:
    """Retire the Report's result and Run it, which makes it again, then launch a side run of the Train that reads the
    probe and one of the Train that reads the stacked Analyze's summary."""
    (request,) = {result["request_id"] for result in journey.succeeds("result", "outputs", "report")["results"]}
    _apply(journey, ("store", "retire", ".", "--request", request), "--reason", "journey")
    journey.run("report")
    for step in SIDE_RUNS:
        launched = journey.succeeds("run", ".", step, "--set", "training_config.batch_size=3")
        journey.settle(launched["submission"]["project_id"])


def status_converted(journey: Journey) -> None:
    """Read the status and the jobs of a project whose Store converts on this first call from its project, while the Host
    holds rows from before: the Store converts, every command answers, the blocked and the queued row read as ended by an earlier release, and Resume continues the Train
    Run Until stopped before the conversion. The conversion set aside a figure and a Train that reads a summary not
    kept, and a collection of everything older than its grace removes none of their objects, before Resume. Caught: the Host decodes a
    request from before the conversion, in a read or in its scheduler, or Resume continues the row in place of the
    attempt the conversion restated; a reader of results reaches a result set aside, by a ref or an attempt file; a
    figure set aside takes the refs of the restated Train it reads with it; a collection removes an object of a result
    set aside, or one that the restated Train's Resume reads, which a row from before the conversion bound."""
    import os
    import time

    from feedbax.contracts.refusal import AdmittedByEarlierRelease
    from feedbax.persistence.request_restatement import read_conversion

    from feedbax.persistence.store_format import STORE_FORMAT

    code, out, err = journey.command("status", ".")
    assert code == 0, (out, err)
    assert json.loads((journey.folder / "results" / "store.json").read_text())["format"] == STORE_FORMAT
    _history_and_side_runs_converted(journey)
    with journey.api() as client:
        listed = client.get("/api/jobs", params={"project": project_id(journey.folder)})
    assert listed.status_code == 200 and not listed.json()["unreadable"], listed.text
    assert BEFORE.keys() <= {job["job_id"] for job in listed.json()["jobs"]}, listed.json()["jobs"]
    ended = {job["id"]: (job["state"], job["outcome"]["error"]["code"]) for job in journey.jobs() if job["id"] in BEFORE}
    assert ended == dict.fromkeys(BEFORE, ("failed", AdmittedByEarlierRelease().code)), ended
    conversion = read_conversion(journey.store)
    aside = journey.succeeds("store", "converted", ".")["set_aside"]
    assert {"train", "render"} <= {item["request"].partition(":")[0] for item in aside}, aside
    figures = {job["request"]: job["data"].get("label") for job in journey.jobs() if job["request"].startswith("render:")}
    assert any("Loss" in str(label) for request, label in figures.items() if request in conversion.left), figures
    (train,) = {result["request_id"] for result in journey.succeeds("result", "outputs", "probed")["results"]}
    assert any(old != train for old, new in conversion.ids.items() if new == train), train
    run = journey.store.read_ref(f"runs/train/{train}")
    receipt = json.loads(journey.store.get_object(ContentObjectRef(tuple(run["roots"][0]["receipt"]))))
    assert receipt["request"]["id"] == train and journey.store.read_ref(f"jobs/{receipt['attempt']}"), receipt["attempt"]
    held = conversion.held
    past = time.time() - 2 * 86400
    for path in (journey.store.root / "artifacts" / "sha256").rglob("*"):
        os.utime(path, (past, past))
    plan = journey.succeeds("store", "gc", ".", "--keep", "none")
    assert held and plan["unreferenced"] and not [gap for gap in plan["gaps"] if gap["blocks"] != "nothing"], plan
    collect(journey)
    assert all(journey.store.holds(ref) for ref in held), [ref.sha256 for ref in held if not journey.store.holds(ref)]
    resume_converted(journey)


def retire_set_aside(journey: Journey) -> None:
    """Retire the results the conversion set aside, once a status has converted the Store and the Host has settled
    the conversion, as on an owner's machine after the install, and the side run it restated is dismissed and retired
    as `status converted` does: the plan names each request `feedbax store converted` lists as set aside, and once applied the Store holds none of their
    refs or attempt files and only those of their objects the plan keeps as shared, and `feedbax store retired` shows
    the removal with its reason and requests. Caught: a set-aside result stays in the Store, its removal goes
    unrecorded, or it takes an object a converted result reads (the checks after it)."""
    from feedbax.persistence.request_restatement import SET_ASIDE_REF, read_conversion

    journey.succeeds("status", ".")
    journey.jobs()
    _history_and_side_runs_converted(journey)
    plan = journey.succeeds("store", "retire", ".", "--set-aside")
    left = {item["request"] for item in journey.succeeds("store", "converted", ".")["set_aside"]}
    assert left and not plan["refusals"] and set(plan["set_aside"]["requests"]) == left, (plan, left)
    held = read_conversion(journey.store).held
    applied = journey.succeeds(
        "store", "retire", ".", "--set-aside", "--apply", plan["plan"], "--reason", "set aside by the conversion",
    )
    assert not (journey.store.root / SET_ASIDE).exists() and journey.store.read_ref(SET_ASIDE_REF) is None
    kept = {item["path"].rsplit("/", 1)[1] for item in plan["keeps"]}
    assert [ref.sha256 for ref in held if journey.store.holds(ref)] == [ref.sha256 for ref in held if ref.sha256 in kept]
    shown = journey.succeeds("store", "retired", applied["record"])
    assert shown["reason"] == "set aside by the conversion" and set(shown["set_aside"]["requests"]) == left, shown


def _history_and_side_runs_converted(journey: Journey) -> None:
    """The retirement made before the conversion is unchanged, listed and not restored, and of the side runs made
    before it, the one whose request it restated is named by its new record id and states its new request, and the
    other is set aside with its request. Caught: the conversion reads or restates a retirement record, or refuses for its ids of
    results already gone; a retirement from before it is put back under ids this release does not read; a side run
    keeps its old request or a ref name that is no longer its id, or stays listed when its request is set aside."""
    from feedbax.contracts.refusal import RetiredBeforeConversion
    from feedbax.contracts.side_run import SideRunRecord
    from feedbax.persistence.request_restatement import read_conversion
    from tests.support.refusals import written_refusals

    conversion = read_conversion(journey.store)
    (retired,) = (journey.store.root / "refs" / "retired").iterdir()
    value = json.loads(retired.read_bytes())
    assert value["roots"][0][0] == retired.name == hashlib.sha256(
        journey.store.get_object(ContentObjectRef(tuple(value["roots"][0])))
    ).hexdigest(), value
    assert conversion.retired == {retired.name}, conversion.retired
    assert journey.succeeds("store", "retired", retired.name)["record"] == retired.name
    code, out, err = journey.command("store", "restore", retired.name, "--json")
    assert code == 2 and [type(refusal) for refusal in written_refusals(err)] == [RetiredBeforeConversion], (out, err)
    (side,) = (path for path in (journey.store.root / "refs" / "side-runs").rglob("*") if path.is_file())
    record = SideRunRecord.model_validate_json(
        journey.store.get_object(ContentObjectRef(tuple(json.loads(side.read_bytes())["roots"][0])))
    )
    assert record.step == SIDE_RUNS[0] and record.request_id in conversion.ids.values(), (record, conversion.ids)
    assert record.id == side.name, (record.id, side.name)
    side_request = record.request_id
    (aside,) = (path for path in (journey.store.root / SET_ASIDE / "refs" / "side-runs").rglob("*") if path.is_file())
    record = json.loads(journey.store.get_object(ContentObjectRef(tuple(json.loads(aside.read_bytes())["roots"][0]))))
    assert record["step"] == SIDE_RUNS[1] and record["request_id"] in conversion.left, (record, conversion.left)
    # Dismissed in the Store, since a copy of the journey is another project, whose side runs are under another scope.
    journey.store.compare_and_swap_ref(
        side.relative_to(journey.store.root / "refs").as_posix(), expected=json.loads(side.read_bytes()), replacement=None,
    )
    _apply(journey, ("store", "retire", ".", "--request", side_request), "--reason", "journey")


SUMMARY = {"step": "analyze", "element": "summarize", "product": "summary"}
"""The summary of the stacked Analyze, whose header states its members' step labels."""
PROBE = {"step": "analyze", "element": "probe", "product": "summary"}
"""What the project's own code makes of the same stack, whose header states them too."""
SUMMARY_READERS = ("summary_train", "summary_synthesize", "summary_select", "summary_eval")


def _summary_readers(definition: dict) -> None:
    """Add a Train and a Synthesize that read the stacked Analyze's summary, an Analyze that selects from it, and an
    Evaluate of the first Train's Model read only if its loss is finite."""
    documents, steps = definition["documents"], definition["steps"]
    train = deepcopy(steps["train"]) | {"label": "Trained on the summary", "inputs": {"summary": SUMMARY}}
    train["base"]["inline"]["method"] = "journey_code.summary_read"
    synthesize = deepcopy(steps["synthesize"]) | {"label": "Synthesized from the summary", "inputs": {"summary": SUMMARY}}
    synthesize["base"]["inline"]["method"] = "journey_code.summary_synthesized"
    documents["summary-select"] = {"label": "Summary select", "schema": documents["resp-analysis"]["schema"], "payload": {
        "inputs": {"summary": {"kind": "dataset"}},
        "operations": {"every": {
            "label": "Every member", "operation": "feedbax.select", "inputs": {"dataset": {"input": "summary"}},
            "params": {"dimension": "member", "selection": {"kind": "position"}},
        }},
    }}
    steps |= {
        "summary_train": train, "summary_synthesize": synthesize,
        "summary_select": {
            "label": "Summary selected", "kind": "analyze", "base": {"document": "summary-select"},
            "inputs": {"summary": SUMMARY},
        },
        "summary_eval": deepcopy(steps["best"]) | {"label": "Finite", "inputs": {"subject": {
            "step": "train", "checkpoint": "last", "where": {"rule": "train_loss < 1000000"},
        }}},
    }


def add_summary_readers(journey: Journey) -> None:
    """Add readers of the stacked Analyze's summary and an Evaluate of a Model read under a condition, then Run."""
    journey.edit(_summary_readers)
    journey.run()


def run_converted(journey: Journey) -> None:
    """Run the project whose Store a release of the old rule for request ids wrote, after its conversion: the record
    lists each converted request's old and new id, every request the project asks for but a figure or Report is a
    converted request, and Run makes no Train, Synthesize, Analyze or kept Evaluate again; among them, when the project
    has them, a Train and a Synthesize that read the stacked Analyze's summary, an Analyze that reads it, and an
    Evaluate of a Model read under a condition. It makes the figures and Reports the conversion left, and the outputs
    not kept that they read. `feedbax store converted` lists as left only those figures and Reports, as many as Run
    makes of each."""
    from feedbax.persistence.request_restatement import read_conversion

    conversion = read_conversion(journey.store)
    assert any(old != new for old, new in conversion.ids.items()), conversion.ids
    readers = SUMMARY_READERS if _summary_readers in journey.edits else ()
    listed = journey.succeeds("result", "outputs", *STEPS, *readers)
    asked = {
        result["request_id"] for result in listed["results"] if not result["request_id"].startswith(("render:", "report:"))
    }
    assert asked <= set(conversion.ids.values()), asked - set(conversion.ids.values())
    submission = journey.run()
    outcomes = {job["id"]: job["state"] for job in journey.host.jobs()}
    requests = {job["id"]: job["request"] for job in journey.host.jobs()}
    remade = [
        (json.JSONDecoder().raw_decode(item["run_key"])[0][1], requests[item["job_id"]].partition(":")[0])
        for item in submission["items"] if item["disposition"] == "admitted" and outcomes[item["job_id"]] != "reused"
    ]
    assert {kind for _, kind in remade} <= {"render", "report", "evaluate"}, remade
    assert {step for step, kind in remade if kind == "evaluate"} <= {"conditions", "synth_eval"}, remade
    left = journey.succeeds("store", "converted", ".")["set_aside"]
    assert {item["request"] for item in left}.isdisjoint(conversion.ids), left
    assert Counter(item["request"].partition(":")[0] for item in left) == Counter(
        kind for _, kind in remade if kind != "evaluate"
    ), (left, remade)
    code, text, err = journey.command("store", "converted", ".")
    assert code == 0 and text.splitlines()[0] == "The Store has been converted", (code, text, err)


def remake_restated(journey: Journey) -> None:
    """Make the stacked Analyze again, whose datasets the conversion restated to state its members' new step labels:
    each dataset it makes is the one the conversion stated, byte for byte. Caught: a restated dataset differs from what
    a run under the new rule writes, so its readers would find it changed and run again."""
    from feedbax.persistence.array_container import open_array_container
    from feedbax.persistence.request_restatement import read_conversion

    restated = set(read_conversion(journey.store).ids.values())
    requests = {
        result["request_id"] for result in journey.succeeds("result", "outputs", "analyze")["results"]
        if result["request_id"].startswith("analyze:")
    }
    assert requests and requests <= restated, requests - restated

    def datasets() -> dict[tuple[str, str, str], set[str]]:
        return {
            key: {output.product.recorded.sha256 for output in outputs}
            for key, outputs in made(journey.store).items() if key[0] in requests and all(map(dataset_media, outputs))
        }

    before = datasets()
    stating = set()
    for key, (digest,) in before.items():
        (output,) = made(journey.store)[key]
        with open_array_container(
            journey.store.object_path(output.ref), expected_descriptor_sha256=output.product.descriptor["descriptor_sha256"],
        ) as reader:
            if {"source", "model", "element"} & reader.descriptor.metadata["coords"].keys():
                stating.add(key)
    assert stating, before
    journey.run("analyze", again=True)
    assert datasets() == before


def run_until(journey: Journey) -> None:
    """Run everything, stopping the continued Train at its first update with a checkpoint."""
    journey.run(until=1)
    (train,) = [job for job in journey.jobs() if job["data"]["label"] == "Continued"]
    assert train["state"] == "stopped" and train["checkpoint"]["completed_updates"] == 1, train


def again_until(journey: Journey) -> None:
    """Run the finished continued Train again to its first update, stopping it there with a checkpoint."""
    journey.run("train_c", again=True, until=1)
    train = max(
        (job for job in journey.jobs() if job["data"]["label"] == "Continued"), key=lambda job: job["submitted_at_ms"],
    )
    assert train["state"] == "stopped" and train["checkpoint"]["completed_updates"] == 1, (
        train["state"], train["checkpoint"] and train["checkpoint"]["completed_updates"],
    )


def again_row_fails(journey: Journey) -> None:
    """Run the not-kept Evaluate's row again with its rollout failing: the row's earlier result stays its result."""
    from feedbax.host import evaluate_worker

    def failing(*args, **kwargs):
        raise RuntimeError("Failing on purpose.")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(evaluate_worker, "rollout_dataset", failing)
        submission = journey.succeeds("run", ".", ROW, "--start-long", "--again")
        assert "admitted" in {item["disposition"] for item in submission["items"]}, submission["items"]
        jobs = journey.settled(submission["project_id"])
    failed = {job["id"] for job in jobs if job["state"] == "failed"}
    assert failed and all(job["request"].startswith("evaluate:") for job in jobs if job["id"] in failed)
    journey.failed |= failed


def status(journey: Journey) -> None:
    """Read the saved status: a succeeded row's reason is its own result's, and no other attempt's."""
    code, out, err = journey.command("status", ".")
    assert code == 0, (out, err)
    header, *rows = out.splitlines()
    assert header.split("\t") == ["ADDRESS", "ROW", "STATE", "REASON"]
    reasons = {address: reason for address, _, state, reason in (row.split("\t", 3) for row in rows) if state == "succeeded"}
    assert ROW.split("@")[0] in " ".join(reasons) and not {key: value for key, value in reasons.items() if value}, reasons




def _held_evaluate(definition: dict) -> None:
    """Add `held`, an Evaluate of the continued Train's checkpoint at update 0, which it saved before Run Until stopped
    it, and which keeps what the not-kept Evaluate keeps."""
    steps = definition["steps"]
    if "held" not in steps:
        held = deepcopy(steps["conditions"])
        held["label"] = "Held"
        held["inputs"]["subject"] = {"step": "train_c", "checkpoint": {"at": 0}}
        del held["sweep"]["axes"]["model"]
        held.pop("keep_outputs", None)
        steps["held"] = held


def _held_reader(definition: dict) -> None:
    """Add a reader of `held`; the first edit adds `held` too."""
    _held_evaluate(definition)
    steps = definition["steps"]
    name = "held_read_b" if "held_read" in steps else "held_read"
    steps[name] = deepcopy(steps["resp"]) | {"label": name, "inputs": {"states": {"step": "held"}}}


def add_held_reader(journey: Journey) -> None:
    """Add a reader of a not-kept Evaluate of a Train's held checkpoint, then Run. Added a second time, the Evaluate
    is reserved for its new reader, which pins the held checkpoints, and runs again for it."""
    journey.edit(_held_reader)
    journey.run()


def _synthesized_train(definition: dict) -> None:
    """Add `synth_train`, a Train that starts from the Synthesize's Model."""
    train = deepcopy(definition["steps"]["train"])
    train["label"] = "Trained synthesized"
    train["base"]["inline"]["trial_documents"] = {
        "model": {"document": "point-mass"}, "task": {"document": "synth-task"},
        "objective": {"document": "synth-objective"},
    }
    train["base"]["inline"]["checkpoint_initialization"] = "initialize_from"
    train["inputs"] = {"checkpoint": {"step": "synthesize"}}
    definition["steps"]["synth_train"] = train


def add_synthesized_train(journey: Journey) -> None:
    """Add a Train that starts from the Synthesize's Model, then Run: on a project that has run nothing, the Train
    waits on the Synthesize in the same submission."""
    journey.edit(_synthesized_train)
    journey.run()


def again_synthesize(journey: Journey) -> None:
    """Run the Synthesize again: its Evaluate and that Evaluate's reader read its new result."""
    journey.run("synthesize", again=True)


def run_held_evaluate(journey: Journey) -> None:
    """Add the Evaluate of the stopped Train's held checkpoint and run it alone: with no reader, it keeps nothing of
    its fields."""
    journey.edit(_held_evaluate)
    journey.run("held")


def restart_host_without_deliveries(journey: Journey) -> None:
    """Restart the Host with the delivery folders of its assigned jobs removed while it is down, as a power loss after
    an assignment, or a copy of the home taken during one, leaves them."""
    from feedbax.host import logs
    from tests.support.host import wait_until
    from tests.support.inline_host import serving_at

    assigned = wait_until(lambda: [job["id"] for job in journey.jobs() if job["state"] == "assigned"] or None)
    assert assigned is not None
    host = serving_at(journey.host.root)
    assert host is not None
    deliveries = journey.host.root / logs.DELIVERIES
    host.restart(lambda: [shutil.rmtree(deliveries / job) for job in assigned])


def add_held_evaluate_waiting(journey: Journey) -> None:
    """Add the Evaluate of the stopped Train's held checkpoint and submit it alone, its jobs waiting to start: they pin
    the held checkpoints, since the Train is not run."""
    journey.edit(_held_evaluate)
    journey.submit_waiting("held")


def retire_train(journey: Journey) -> None:
    """Retire the continued Train's result, which a waiting Evaluate of its held checkpoint reads: refused, or applied
    with the checkpoints that job reads still held."""
    (request,) = {result["request_id"] for result in journey.succeeds("result", "outputs", "train_c")["results"]}
    code, plan, err = journey.json("store", "retire", ".", "--request", request)
    assert code in (0, 2) and (code == 0) == (not plan.get("refusals")), (code, plan, err)
    if not plan.get("refusals"):
        journey.succeeds("store", "retire", ".", "--request", request, "--apply", plan["plan"] if "plan" in plan else plan["id"], "--reason", "journey")


def _deep_reader(definition: dict) -> None:
    """Add `train_d`, based on the continued Train, with an axis `start` that starts it from the first Train or from a
    run of the second; `train_e`, based on `train_d`, which removes `start`; and `deep_eval`, an Evaluate of
    `train_e`."""
    steps = definition["steps"]
    second = deepcopy(steps["conditions"]["inputs"]["subject"][1])
    steps["train_d"] = {
        "label": "Restarted", "kind": "train", "base": {"step": "train_c"},
        "sweep": {"axes": {"start": {"label": "Start", "values": {
            "first": {"patches": {"inputs.checkpoint": {"value": {"step": "train", "checkpoint": "last"}}}},
            "second": {"patches": {"inputs.checkpoint": {"value": second}}},
        }}}},
    }
    steps["train_e"] = {"label": "Deep", "kind": "train", "base": {"step": "train_d"}, "sweep": {"axes": {"start": None}}}
    steps["deep_eval"] = {
        "label": "Deep evaluated", "kind": "evaluate", "base": {"step": "conditions"},
        "inputs": {"subject": {"step": "train_e", "checkpoint": "last"}},
    }


def run_deep_reader(journey: Journey) -> None:
    """Add an Evaluate of a Train three bases deep whose last base removes an axis that starts it from the second
    Train, and run the Evaluate alone: it is made, and the Run compiles the Evaluate and the two steps it reads, its
    Train and the first Train, not the second."""
    journey.edit(_deep_reader)
    code, out, err = journey.command("run", ".", "deep_eval", "--start-long")
    assert code == 0 and "and the 2 steps it reads" in err, (code, out, err)
    journey.settle(project_id(journey.folder))
    results = journey.succeeds("result", "outputs", "deep_eval")["results"]
    assert results and all(result["outputs"] for result in results), results


def _element_reader(definition: dict) -> None:
    """Add `spread`, an Analyze with an axis `ddof` that summarizes the elements of the swept `resp` stacked, and
    `deep`, an Analyze that selects every condition of `spread`'s summaries, one member per `spread` run."""
    documents, steps = definition["documents"], definition["steps"]
    spread = deepcopy(steps["analyze"]) | {"label": "Spread"}
    spread["sweep"] = {"axes": {"ddof": {"label": "Ddof", "values": {
        "one": {"patches": {"operations.summarize.params.ddof": {"value": 1}}},
        "zero": {"patches": {"operations.summarize.params.ddof": {"value": 0}}},
    }}}}
    steps["spread"] = spread
    documents["deep-analysis"] = {"label": "Deep", "schema": documents["resp-analysis"]["schema"], "payload": {
        "inputs": {"summary": {"kind": "dataset"}},
        "operations": {"every": {
            "label": "Every condition", "operation": "feedbax.select", "inputs": {"dataset": {"input": "summary"}},
            "params": {"dimension": "condition", "selection": {"kind": "position"}},
        }},
    }}
    steps["deep"] = {
        "label": "Deep", "kind": "analyze", "base": {"document": "deep-analysis"},
        "inputs": {"summary": {"step": "spread", "element": "summarize", "product": "summary"}},
    }


def _step_label_readers(definition: dict) -> None:
    """Add `mapped`, whose `each` is mapped over the source and model of the conditions and whose `whole` holds the one
    source as a scalar; `listed`, which stacks the two, so states two elements, two models and a source, and summarizes
    by model; `swept`, with one run per output of `each`; `swept_read`, a reader of those runs; and `scalar`, a reader
    of `whole` alone."""
    documents, steps = definition["documents"], definition["steps"]
    schema = documents["resp-analysis"]["schema"]
    align = documents["resp-analysis"]["payload"]["operations"]["align"]
    summarize = documents["velocity-analysis"]["payload"]["operations"]["summarize"]

    def analyze(step: str, operations: dict, states: object, **members: object) -> None:
        documents[f"{step}-analysis"] = {"label": step, "schema": schema, "payload": {
            "inputs": {"states": {"kind": "dataset"}}, "operations": operations,
        }}
        steps[step] = {
            "label": step, "kind": "analyze", "base": {"document": f"{step}-analysis"}, "inputs": {"states": states},
        } | members

    def summary(**params: object) -> dict:
        return deepcopy(summarize) | {
            "inputs": {"dataset": {"input": "states"}}, "params": summarize["params"] | params,
        }

    def output(step: str, element: str, product: str) -> dict:
        return {"step": step, "element": element, "product": product}

    analyze("mapped", {
        "each": deepcopy(align) | {
            "label": "Each", "operation": f"{CODE_PACKAGE}.align_over", "params": align["params"] | {"whole": ["mass"]},
        },
        "whole": deepcopy(align) | {"label": "Whole"},
    }, {"step": "conditions"})
    analyze(
        "listed", {"by_model": summary(over=["member", "trial"], by=["model"], ddof=0)},
        [output("mapped", "each", "velocity"), output("mapped", "whole", "velocity")],
    )
    analyze(
        "swept", {"by_trial": summary()}, output("mapped", "each", "velocity"),
        sweep={"axes": {"output": {"label": "Output", "input": "states"}}},
    )
    every = {
        "label": "Every condition", "operation": "feedbax.select", "inputs": {"dataset": {"input": "states"}},
        "params": {"dimension": "condition", "selection": {"kind": "position"}},
    }
    analyze("swept_read", {"every_run": every}, output("swept", "by_trial", "summary"))
    analyze("scalar", {"by_whole": summary()}, output("mapped", "whole", "velocity"))


BY_MODEL = ("by_model", "by_model_read")


def _by_model_readers(definition: dict) -> None:
    """Add `by_model`, which summarizes the swept `resp` stacked by the step label ``model``, and `by_model_read`,
    which reads that summary."""
    documents, steps = definition["documents"], definition["steps"]
    schema = documents["resp-analysis"]["schema"]
    summarize = deepcopy(documents["velocity-analysis"]["payload"]["operations"]["summarize"])
    summarize |= {
        "inputs": {"dataset": {"input": "states"}},
        "params": summarize["params"] | {"over": ["member", "trial"], "by": ["model"], "ddof": 0},
    }
    documents["by-model"] = {"label": "By model", "schema": schema, "payload": {
        "inputs": {"states": {"kind": "dataset"}}, "operations": {"by_model": summarize},
    }}
    documents["by-model-read"] = {"label": "By model read", "schema": schema, "payload": {
        "inputs": {"states": {"kind": "dataset"}}, "operations": {"every": {
            "label": "Every condition", "operation": "feedbax.select", "inputs": {"dataset": {"input": "states"}},
            "params": {"dimension": "condition", "selection": {"kind": "position"}},
        }},
    }}
    steps["by_model"] = {
        "label": "By model", "kind": "analyze", "base": {"document": "by-model"},
        "inputs": {"states": deepcopy(steps["analyze"]["inputs"]["states"])},
    }
    steps["by_model_read"] = {
        "label": "By model read", "kind": "analyze", "base": {"document": "by-model-read"},
        "inputs": {"states": {"step": "by_model", "element": "by_model", "product": "summary"}},
    }


def add_element_reader(journey: Journey) -> None:
    """Add an Analyze that reads an element of an Analyze that stacks the elements of a swept Analyze: Run admits both.
    Caught: the reader is refused because the entries of its members carry `element` ([issue:86e5470])."""
    journey.edit(_element_reader)
    submission = journey.run()
    admitted = {
        json.JSONDecoder().raw_decode(item["run_key"])[0][1]
        for item in submission["items"] if item["disposition"] == "admitted"
    }
    assert admitted == {"spread", "deep"}, admitted


def _pulse(wire: str) -> dict:
    """A Set entry that doubles ``wire`` for two steps of each trial it is drawn for."""
    window = {"spans": [{
        "kind": "interval", "start": {"anchor": {"kind": "trial", "edge": "start"}, "offset": "2 st"},
        "end": {"offset": "2 st"},
    }]}
    return {"label": "Pulse", "differences": {f"/interior/wires/{wire}/attachments": {"value": {"pulse": {
        "kind": "intervention", "operation": "scale", "window": window,
        "operands": {"factor": {"kind": "value", "value": 2}},
    }}}}}


def _set_in_trials_on_a_based_model(definition: dict) -> None:
    """Add a Model based on the first Train's, a Train of it, and `bank`, an Evaluate of both Trains that draws a Set
    of pulses on the plant's force in its trials: the case of [issue:4beddb0]."""
    documents, steps = definition["documents"], definition["steps"]
    documents["based-model"] = {
        "label": "Based model", "schema": documents["reach-model"]["schema"], "base": {"document": "reach-model"},
        "differences": {"/interior/components/plant/fields/mass": {"value": 2}},
    }
    documents["pulses"] = {"label": "Pulses", "schema": "feedbax.set_document.v2", "payload": {
        "entries": {"pulse": _pulse("plant-wire")},
    }}
    based = steps["train_based"] = deepcopy(steps["train"])
    based["label"] = "Train of the based Model"
    based["base"]["inline"]["trial_documents"]["model"] = {"document": "based-model"}
    bank = steps["bank"] = {
        "label": "Bank", "kind": "evaluate", "base": deepcopy(steps["conditions"]["base"]),
        "inputs": {"subject": [{"step": "train", "checkpoint": "last"}, {"step": "train_based", "checkpoint": "last"}]},
        "sweep": {"axes": {"model": {"input": "subject"}}},
        "set_fields": {"pulses": {"axis": {"set": "pulses"}, "sampling": {"kind": "weighted", "none": 1}}},
    }
    bank["base"]["inline"]["params"]["trial_set"] = {"kind": "sample", "count": 4}


def set_in_trials_on_a_based_model(journey: Journey) -> None:
    """Add an Evaluate that uses a Set in trials and takes a Train of a Model and a Train of a document based on it:
    Run makes one row of the Evaluate per Train, each on its own Train's Model. Caught: the step is refused because
    its subjects read different Models ([issue:4beddb0])."""
    journey.edit(_set_in_trials_on_a_based_model)
    submission = journey.run()
    admitted = sorted(
        json.JSONDecoder().raw_decode(item["run_key"])[0][1]
        for item in submission["items"] if item["disposition"] == "admitted"
    )
    assert admitted == ["bank", "bank", "train_based"], admitted


def edit_code(journey: Journey) -> None:
    """Edit the file the project's own code reads, which changes no value it makes: the Analyze that ran it is out
    of date, and the next Run makes it again."""
    journey.edited_code = True
    write_code(edited=True)
    code, out, err = journey.command("status", ".")
    assert code == 0, (out, err)
    states = {address: state for address, _, state, _ in (row.split("\t", 3) for row in out.splitlines()[1:])}
    assert {address for address, state in states.items() if state == "stale"} == {"analyze", "analyze/probe"}, states


def resume(journey: Journey) -> None:
    journey.succeeds("resume", ".", "train_c")
    journey.settle(journey.jobs()[-1]["project"])


def resume_converted(journey: Journey) -> None:
    """Resume the continued Train stopped at a checkpoint before its Store was converted, from that checkpoint, to the
    same result."""
    from feedbax.persistence.request_restatement import read_conversion

    conversion = read_conversion(journey.store)
    (request,) = {result["request_id"] for result in journey.succeeds("result", "outputs", "train_c")["results"]}
    assert request in conversion.ids.values(), (request, conversion.ids)
    resume(journey)
    (train,) = [
        job for job in journey.jobs() if job["data"]["label"] == "Continued" and job["state"] == "succeeded"
    ]
    assert train["checkpoint"] is None or train["checkpoint"]["completed_updates"] > 1, train


OPERATIONS: dict[str, Callable[[Journey], object]] = {
    "run": lambda journey: journey.run(),
    "again row": lambda journey: journey.run(ROW, again=True),
    "again train": lambda journey: journey.run("train", again=True),
    "again resp": lambda journey: journey.run("resp", again=True),
    "edit figure": edit_figure,
    "edit code": edit_code,
    "edit resp": lambda journey: journey.edit(_resp),
    "add reader": add_reader,
    "add subject": add_subject,
    "set in trials on a based Model": set_in_trials_on_a_based_model,
    "rename value": rename_value,
    "add select figure": add_select_figure,
    "add identity select": add_identity_select,
    "stop keeping and keep": stop_keeping_and_keep,
    "keep field": keep_field,
    "release": release,
    "release kept field": release_target,
    "open figure": open_figure,
    "read figure mean": read_figure_mean,
    "collect": collect,
    "retire": retire,
    "restart Host": Journey.restart,
    "restart Host without deliveries": restart_host_without_deliveries,
    "new Host home": Journey.new_home,
    "format 5 Store": lambda journey: _rewritten(journey, format_five),
    "format 5 Store and Host": _format_five_with_host,
    "add summary readers": add_summary_readers,
    "run converted": run_converted,
    "remake restated": remake_restated,
    "run until": run_until,
    "again until": again_until,
    "again row fails": again_row_fails,
    "status": status,
    "resume": resume,
    "resume converted": resume_converted,
    "status converted": status_converted,
    "retire set aside": retire_set_aside,
    "add set-aside reader": add_set_aside_reader,
    "retire and side run": retire_and_side_run,
    "add reader of the held checkpoint": add_held_reader,
    "add reader of an intermediate update": add_held_reader,
    "add synthesized train": add_synthesized_train,
    "again synthesize": again_synthesize,
    "run Evaluate of the held checkpoint": run_held_evaluate,
    "add Evaluate of the held checkpoint, waiting": add_held_evaluate_waiting,
    "again resp, waiting": lambda journey: journey.submit_waiting("resp", again=True),
    "retire train": retire_train,
    "run deep reader": run_deep_reader,
    "add element reader": add_element_reader,
}

WAITING = frozenset({"again resp, waiting", "add Evaluate of the held checkpoint, waiting"})
"""The operations that leave jobs waiting to start until the row delivers them."""

_CODE = (Path(feedbax.__file__).parent, Path(__file__).parent, Path(__file__).parents[2] / "uv.lock")


def code_digest() -> str:
    """The digest of what a journey's first runs read: the first-party code with its data, the test support that
    writes and runs the project, and the locked environment."""
    digest = hashlib.sha256()
    for root in _CODE:
        files = [root] if root.is_file() else sorted(
            path for path in root.rglob("*") if path.is_file() and "__pycache__" not in path.parts
        )
        for path in files:
            digest.update(str(path.relative_to(root.parent)).encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


FIRST_RUNS: dict[str, Callable[[Journey], object]] = {
    "first-run": lambda journey: journey.run(),
    "first-run-until": lambda journey: OPERATIONS["run until"](journey),
}
"""The first Runs of the project before any Run that rows start from: everything, and everything to the first update."""


@pytest.fixture(scope="session")
def journey_code(tmp_path_factory) -> None:
    """The project's own code, written once for the session; each fixture that starts a process of the journey puts it
    on the paths while it does (`code_installed`). The process has read the installed plugins before, as it has when
    other tests ran in it first, so a worker that keeps that reading records no file the project's code reads."""
    plugin_packages()
    install_code(tmp_path_factory.mktemp("journey-code"))


@pytest.fixture(scope="session")
def snapshots(request, journey_code) -> dict[str, Saved]:
    """The reference after its first run, and the project after each of its `FIRST_RUNS` on its first Host. They are kept in
    pytest's cache folder under the digest of the code they read, which only the same code reads; one entry is kept,
    and deleting it changes nothing but time. The first worker to ask makes them; every row works on a copy."""
    cache = Path(request.config.cache.mkdir("journey"))
    key = code_digest()
    entry = cache / key
    with (cache / "lock").open("w") as lock, pytest.MonkeyPatch.context() as patch:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (entry / "made.json").exists():
            for stale in cache.iterdir():
                if stale.is_dir():
                    shutil.rmtree(stale)
            patch.setenv("JAX_PLATFORMS", "cpu")
            patch.setenv("JAX_ENABLE_X64", "0")
            code_installed(patch)
            run_reference(entry / "reference")
            for name, first in FIRST_RUNS.items():
                with ExitStack() as stack:
                    journey = Journey(entry / name, kept=False, stack=stack)
                    journey.save()
                    journey.serve("host")
                    first(journey)
            (entry / "made.json").write_text(json.dumps({
                name: project_id(entry / name / "projects" / "journey") for name in ("reference", *FIRST_RUNS)
            }))
        ids = json.loads((entry / "made.json").read_text())
    return {name: Saved(entry / name, project, "host", [], 0, set()) for name, project in ids.items()}


@pytest.fixture(scope="session")
def reference(snapshots, tmp_path_factory) -> Iterator[Reference]:
    with pytest.MonkeyPatch.context() as patch, ExitStack() as stack:
        patch.setenv("JAX_PLATFORMS", "cpu")
        patch.setenv("JAX_ENABLE_X64", "0")
        root = tmp_path_factory.mktemp("reference") / "copy"
        saved = snapshots["reference"]
        relocate(saved.root, root, saved.project)
        with pytest.MonkeyPatch.context() as code:
            # Its Host keeps the paths it started with.
            code_installed(code)
            made = Reference(root, stack)
        yield made


@pytest.fixture(scope="session")
def states(snapshots, tmp_path_factory) -> Iterator[dict[tuple[str, ...], Saved]]:
    """Each state a row starts from, made once by this worker from the first Run and kept for the rows that start
    there, which run on this worker (`state_group`)."""
    kept: dict[tuple[str, ...], Saved] = {(): snapshots["first-run"], (FRESH, "run until"): snapshots["first-run-until"]}
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("JAX_PLATFORMS", "cpu")
        patch.setenv("JAX_ENABLE_X64", "0")
        yield kept


def state_group(state: tuple[str, ...]) -> list[pytest.MarkDecorator]:
    """The marks that send the rows starting from ``state`` to one worker, which makes the state once for them."""
    return [] if state in ((), (FRESH,)) else [pytest.mark.xdist_group(" > ".join(state))]


@pytest.fixture
def workspace(states, tmp_path_factory, tmp_path, monkeypatch) -> Iterator[Callable[[tuple[str, ...]], Journey]]:
    """Begin a row on a copy of the journey after ``state``'s operations: those after the first Run, or with
    ``FRESH`` first, those on the project before any Run, on a Host of its own."""
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    code_installed(monkeypatch)
    with ExitStack() as stack:

        def make(state: tuple[str, ...]) -> Saved:
            """``state``, made from the state before its last operation."""
            if state not in states:
                with ExitStack() as building:
                    root = tmp_path_factory.mktemp("state")
                    if state == (FRESH,):
                        journey = Journey(root, kept=False, stack=building)
                        journey.save()
                        journey.serve("host")
                    else:
                        journey = make(state[:-1]).begin(root / "copy", building)
                        OPERATIONS[state[-1]](journey)
                    states[state] = journey.saved()
            return states[state]

        def begin(state: tuple[str, ...]) -> Journey:
            if state == (FRESH,):
                journey = Journey(tmp_path / "work", kept=False, stack=stack)
                journey.save()
                journey.serve("host")
                return journey
            # Saving a state stops its Host, which would stop the jobs a waiting operation holds: the operations from
            # the first of those on run on the row's own copy.
            held = next((index for index, name in enumerate(state) if name in WAITING), len(state))
            journey = make(state[:held]).begin(tmp_path / "work", stack)
            for name in state[held:]:
                OPERATIONS[name](journey)
            return journey

        yield begin


@pytest.fixture
def journey(workspace) -> Journey:
    return workspace(())
