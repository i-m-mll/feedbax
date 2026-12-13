"""The journey test's project, shaped like the owner's, and what its Stores record of each output."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager as ContextManager, ExitStack, closing, contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shutil
import sqlite3
import stat
import time
import traceback
from typing import Any, cast

import numpy as np
from fastapi.testclient import TestClient
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.dataset import DATASET_MEDIA_TYPE
from feedbax.contracts.outputs import SUMMARY
from feedbax.contracts.rollout_dataset import EPOCH_FIELDS
from feedbax.contracts.method_checkpoint import TRAIN_METRIC_HISTORY_MEDIA_TYPE
from feedbax.dataset import Dataset
from feedbax.contracts.effective_success import NotKeptProduct, ReceiptProduct
from feedbax.contracts.project import Project
from feedbax.examples import load_shipped_projects
from feedbax.host import HostClient
from feedbax.persistence.dataset import dataset_member
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider, store_key
from feedbax.persistence.dataset import open_stored_dataset
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.request_restatement import read_conversion
from feedbax.persistence.train_metric_dataset import open_metric_dataset
from tests.support.commands import command_on, local_command
from tests.support.host import wait_until
from tests.support.inline_host import deliveries_held, inline_host_at
from tests.support.list_inputs import two_model_definition
from tests.support.map_dims import MASSES
from tests.support.saved_project import save_project

TARGET = "/v1/task/output/target_pos"
FORCE = "/v1/model/state/plant/effector~1force"
CLOCK_VIEW = "trials"
"""The Analyze's figure drawn on the trial clock of the Evaluate behind the Analyze it reads."""
CODE_PACKAGE = "journey_code"
"""The plugin that holds the project's own code (`tests.support.journey_code`)."""
_CODE = Path(__file__).with_name("journey_code.py").read_text()
_code_site: list[Path] = []
"""The folder the project's code is installed in, once `install_code` has run in this process."""


def install_code(site: Path) -> None:
    """Write the project's own code in ``site``, which `code_installed` puts on the paths."""
    import pytest

    from tests.support.probe_plugin import install_plugin

    with pytest.MonkeyPatch.context() as written:
        install_plugin(written, site, CODE_PACKAGE, _CODE)
    _code_site[:] = [site]


def code_installed(monkeypatch) -> None:
    """Put the project's own code on the paths of this process and the processes it starts, until ``monkeypatch``
    undoes it: a process another test starts on this worker reads no distribution of the journey."""
    (site,) = _code_site
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, (str(site), os.environ.get("PYTHONPATH")))))


def write_code(*, edited: bool) -> None:
    """Make the file the project's code reads the original or the edited one. A changed source is a notice, not
    evidence that a result is out of date; a changed file the code reads is that evidence."""
    (site,) = _code_site
    edition = site / CODE_PACKAGE / "edition.txt"
    text = "edited\n" if edited else "original\n"
    if not edition.exists() or edition.read_text() != text:
        edition.write_text(text)


@contextmanager
def code_edition(*, edited: bool) -> Iterator[None]:
    """The project's code as ``edited`` says for a block, then as it was."""
    (site,) = _code_site
    before = (site / CODE_PACKAGE / "edition.txt").read_text() == "edited\n"
    write_code(edited=edited)
    try:
        yield
    finally:
        write_code(edited=before)


STEPS = ("train", "train_b", "train_c", "conditions", "best", "resp", "analyze", "synthesize", "synth_eval", "synth_read")


def journey_definition(*, kept: bool) -> dict:
    """The chain of the owner's test bank: two Trains and a third, two updates long, that starts from the first's
    checkpoint; an Evaluate of the first Train and one row of the second over a mass axis that keeps only the target
    unless ``kept``; an Analyze swept over that Evaluate's subjects; an Analyze that reads it, with a figure, one on the
    trial clock, and a Report of the first. Beside it, an Evaluate of the second Train's run with the lowest loss; a
    Synthesize whose Evaluate keeps nothing unless ``kept``, and an Analyze that reads that Evaluate."""
    definition = two_model_definition(MASSES)
    documents, steps = definition["documents"], definition["steps"]
    del steps["conditions_b"]
    for train in ("train", "train_b"):
        steps[train]["base"]["inline"]["training_config"]["n_batches"] = 1
    steps["train_c"] = {
        "label": "Continued", "kind": "train", "base": {"step": "train"},
        "deltas": [{"layer_id": "continued", "patches": [
            {"path": "checkpoint_initialization", "value": "initialize_from", "op": "add"},
            {"path": "training_config.n_batches", "value": 2},
        ]}],
        "inputs": {"checkpoint": {"step": "train", "checkpoint": "last"}},
    }
    steps["best"] = {
        "label": "Best", "kind": "evaluate", "base": {"inline": deepcopy(steps["conditions"]["base"]["inline"])},
        "inputs": {"subject": {"step": "train_b", "checkpoint": "last", "where": {"rule": "lowest 1 train_loss"}}},
    }
    analysis = documents["velocity-analysis"]["payload"]
    align = analysis["operations"].pop("align")
    documents["resp-analysis"] = {"label": "Resp", "schema": documents["velocity-analysis"]["schema"], "payload": {
        "inputs": {"states": {"kind": "dataset"}},
        "operations": {"align": align | {"inputs": {"states": {"input": "states"}}}},
    }}
    steps["resp"] = {
        "label": "Resp", "kind": "analyze", "base": {"document": "resp-analysis"},
        "inputs": {"states": {"step": "conditions"}},
        "sweep": {"axes": {"network": {"label": "Network", "input": "states"}}},
    }
    analysis["operations"]["summarize"]["inputs"]["dataset"] = {"input": "states"}
    analysis["operations"]["probe"] = {
        "label": "Probe", "operation": f"{CODE_PACKAGE}.probe", "params": {"variable": "parallel_velocity", "over": ["trial"], "ddof": 1},
        "inputs": {"dataset": {"input": "states"}},
    }
    analysis["views"][CLOCK_VIEW] = {"label": "Trials", "inputs": {"states": {"input": "states"}}, "figure": {
        "data": ["states"], "layout": {"trials": {"row": 1, "col": 1}},
        "layers": {"trials": {
            "role": "states", "panel": "trials", "mark": "line", "group": ["member", "condition", "trial"],
            "encode": {"x": "state_time", "y": "parallel_velocity"},
        }},
    }}
    steps["analyze"]["inputs"]["states"] = {"step": "resp", "element": "align", "product": "velocity"}
    shipped = load_shipped_projects()["point-mass-reaching"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    task = shipped["documents"]["simple-reaches-task"]
    authored = task["payload"]["validation_trials"]
    task["payload"]["validation_trials"] = {"left": authored["trial-1"], "right": authored["trial-2"]}
    task["payload"]["fixed_steps"] = 8
    task["payload"]["epochs"]["move"]["end"]["length"] = "8 st"
    documents |= {
        "point-mass": shipped["documents"]["point-mass"], "synth-task": task,
        "synth-objective": shipped["documents"]["simple-reaches-objective"],
    }
    steps["synthesize"] = {"label": "Synthesize", "kind": "synthesize", "base": {"inline": {
        "model": {"document": "point-mass"}, "task": {"document": "synth-task"},
        "objective": {"document": "synth-objective"}, "method": "feedbax.constant_parameters",
    }}}
    steps["synth_eval"] = {
        "label": "Synthesized", "kind": "evaluate",
        "base": {"inline": {"evaluation_type": "feedbax.rollout", "params": {
            "seed": 17, "trial_policy": "paired", "variation": [], "trial_set": {"kind": "every_condition"},
        }, "trial_documents": {"task": {"document": "synth-task"}}}},
        "inputs": {"subject": {"step": "synthesize"}},
    }
    steps["synth_read"] = {
        "label": "Synthesized response", "kind": "analyze", "base": {"document": "resp-analysis"},
        "inputs": {"states": {"step": "synth_eval"}},
    }
    if not kept:
        steps["conditions"] |= {"keep": False, "keep_outputs": {TARGET: True}}
        steps["synth_eval"]["keep"] = False
    return definition


type OutputKey = tuple[str, str, str]
"""A request, an output's role and its item's name."""


@dataclass(frozen=True)
class Made:
    """One output as a receipt in ``store`` records it."""

    store: ImmutableArtifactBlobProvider
    product: ReceiptProduct
    attempt: str

    @property
    def ref(self) -> ContentObjectRef:
        return ContentObjectRef((self.product.recorded.sha256, self.product.recorded.size))

    @property
    def kept(self) -> bool:
        return not isinstance(self.product, NotKeptProduct)

    def opens(self) -> bool:
        """Whether the Store holds the output's bytes and they read whole."""
        if not self.store.holds(self.ref):
            return False
        if dataset_media(self):
            with open_stored_dataset(self.store, dataset_member(self.product), verify=True) as data:
                for name in (*data.descriptor.variables, *data.descriptor.coords):
                    data.data(name)
        else:
            self.store.verify_object(self.ref)
        return True


def made(store: ImmutableArtifactBlobProvider) -> dict[OutputKey, list[Made]]:
    """Every output each receipt in ``store`` records, kept or not."""
    view = SuccessView(store)
    found: dict[OutputKey, list[Made]] = {}
    for attempt, ref in view.attempt_refs().items():
        receipt = view.read_receipt(ref)
        for role, items in receipt.products.items():
            for item in items:
                found.setdefault((receipt.request.id, role, item.name), []).append(Made(store, item, attempt))
    return found


def same_values(output: Made, reference: Made) -> bool:
    """Whether ``output`` holds what ``reference`` holds: the same bytes. A Train's metrics are compared by each
    variable and each coordinate its variables use, whatever segments a resume left them in. An Evaluate's
    ``summary`` written before it held the trial clock, and each epoch boundary that run kept as an output of its own,
    hold the reference ``summary``'s values without the clock, and the clock's."""
    if output.product.recorded.sha256 == reference.product.recorded.sha256:
        return True
    if not (output.kept and reference.store.holds(reference.ref)):
        return False
    if output.product.recorded.media_type == reference.product.recorded.media_type == TRAIN_METRIC_HISTORY_MEDIA_TYPE:
        return _same_datasets(output, reference, lambda made: open_metric_dataset(made.store, made.product.recorded))
    if reference.product.name == SUMMARY and dataset_media(output) and dataset_media(reference):
        return _same_datasets(output, reference, _opened_dataset, clock=True)
    return False


def reference_key(key: OutputKey) -> OutputKey:
    """The output of the reference that holds ``key``'s values: an epoch boundary an old ``summary``'s run kept as an
    output of its own is in the reference's ``summary``."""
    request, role, name = key
    return (request, role, SUMMARY) if name in EPOCH_FIELDS else key


def _opened_dataset(made: Made) -> ContextManager[Dataset]:
    return open_stored_dataset(made.store, dataset_member(made.product))


def _same_datasets(
    output: Made, reference: Made, open_dataset: Callable[[Made], ContextManager[Dataset]], *, clock: bool = False,
) -> bool:
    """With ``clock``, ``output`` holds the reference's variables without the epoch boundaries, or one of them."""
    with open_dataset(output) as mine, open_dataset(reference) as theirs:
        ours, expected = mine.descriptor, theirs.descriptor
        used = {dim for name in ours.variables for dim in ours.variables[name].dims}
        coords = [name for name, field in ours.coords.items() if set(field.dims) <= used]
        wanted = expected.variables.keys()
        if clock:
            boundaries = set(EPOCH_FIELDS)
            wanted = ours.variables.keys() & wanted if ours.variables.keys() <= boundaries else wanted - boundaries
        if ours.variables.keys() != wanted or not set(coords) <= expected.coords.keys():
            return False
        return all(
            _equal(np.asarray(mine.data(name)), np.asarray(theirs.data(name)))
            for name in (*ours.variables, *coords)
        )


def _equal(left: np.ndarray, right: np.ndarray) -> bool:
    return np.array_equal(left, right, equal_nan=left.dtype.kind in "fc")


def dataset_media(output: Made) -> bool:
    return output.product.recorded.media_type == DATASET_MEDIA_TYPE


type Edit = Callable[[dict], None]


def copy_folder(source: Path, target: Path) -> None:
    """Copy ``source`` to ``target`` as new files, leaving out sockets, which a Host makes anew. A copied file takes the
    time it is written: one that kept its original's time could reuse a removed file's inode and look unchanged to a
    reader that remembers what it read at the same path."""

    def sockets(directory: str, names: list[str]) -> list[str]:
        return [name for name in names if stat.S_ISSOCK(os.lstat(os.path.join(directory, name)).st_mode)]

    shutil.copytree(source, target, symlinks=True, ignore=sockets, copy_function=shutil.copy)


def project_id(folder: Path) -> str:
    from feedbax.project_location import ProjectFolderLocation

    return ProjectFolderLocation.selected(folder).project_id


def relocate(source: Path, target: Path, project: str) -> None:
    """Copy the journey ``source``, whose project's id is ``project``, to ``target``, as the same project on the same
    Host: the Host's records name the project by its folder's id, its Store by its path and its key, and the place the
    record was made, all of which a copy changes with its path and inode. This stands for the owner's own home, made
    once and reused for speed; an owner's copy of a home keeps the old place and is another Host's history
    (`test_a_copy_of_the_home_runs_nothing`)."""
    copy_folder(source, target)
    moved = project_id(target / "projects" / "journey")
    results = Path("projects", "journey", "results")
    stored = ImmutableArtifactBlobProvider(target / results).read_stored_id()
    assert stored is not None
    renames = (
        (str(source.resolve()), str(target.resolve())), (project, moved),
        (store_key(stored, source / results), store_key(stored, target / results)),
    )
    for host in sorted(target.glob("host*/host.sqlite")):
        _rename(host, renames)


def _rename(host: Path, renames: Sequence[tuple[str, str]]) -> None:
    with closing(sqlite3.connect(host)) as database, database:
        for (table,) in database.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall():
            for column in database.execute(f"PRAGMA table_info('{table}')").fetchall():
                if column[2].upper() != "TEXT":
                    continue
                for old, new in renames:
                    database.execute(
                        f'UPDATE "{table}" SET "{column[1]}" = replace("{column[1]}", ?, ?) '
                        f'WHERE instr("{column[1]}", ?) > 0', (old, new, old),
                    )


@dataclass
class Journey:
    """A saved project under ``root`` and the Host its commands reach now, at a root under ``root`` too."""

    root: Path
    kept: bool
    stack: ExitStack
    name: str = "journey"
    edits: list[Edit] = field(default_factory=list)
    served: HostClient | None = None
    """The Host the commands reach now, if one is served."""
    host_scope: ExitStack | None = None
    homes: int = 0
    timings: dict[str, float] = field(default_factory=dict)
    failed: set[str] = field(default_factory=set)
    """The jobs the journey made fail on purpose, which `settle` does not require to succeed."""
    waiting: tuple[ExitStack, str] | None = None
    """The held deliveries and the project of a submission whose jobs wait to start (`submit_waiting`)."""
    edited_code: bool = False
    """Whether the project's own code is the edited one (`write_code`), which a Host it serves runs."""

    @property
    def projects(self) -> Path:
        return self.root / "projects"

    @property
    def folder(self) -> Path:
        return self.projects / self.name

    def copy(self, name: str) -> "Journey":
        """A copy of the project folder, with its Store, as the owner copies it beside the original: another project,
        with the same edits, reaching the same Host."""
        copy_folder(self.folder, self.projects / name)
        return Journey(
            self.root, kept=self.kept, stack=self.stack, name=name, edits=list(self.edits), served=self.served,
            edited_code=self.edited_code,
        )

    @property
    def host(self) -> HostClient:
        """The Host the commands reach now."""
        if self.served is None:
            raise AssertionError("No Host is served")
        return self.served

    def jobs(self, project: str | None = None) -> list[dict[str, Any]]:
        """The Host's job rows, of ``project`` when one is named."""
        return job_rows(self.host, project)

    def settled(self, project: str) -> list[dict[str, Any]]:
        """Wait for every job of ``project`` to end; its jobs."""
        settled = wait_until(lambda: self._settled(project))
        assert settled is not None
        return settled[0]

    @property
    def store(self) -> ImmutableArtifactBlobProvider:
        return ImmutableArtifactBlobProvider(self.folder / "results")

    def timed(self, name: str, started: float) -> None:
        self.timings[name] = self.timings.get(name, 0.0) + time.perf_counter() - started

    def save(self) -> None:
        """Write the project with every edit made so far, as the owner's editor leaves it."""
        definition = journey_definition(kept=self.kept)
        for edit in self.edits:
            edit(definition)
        for directory in ("steps", "documents"):
            shutil.rmtree(self.folder / directory, ignore_errors=True)
        save_project(self.folder, Project.model_validate(definition))

    def edit(self, edit: Edit) -> None:
        self.edits.append(edit)
        self.save()

    def command(self, *argv: str) -> tuple[int, str, str]:
        """The exit code, standard output and standard error of ``feedbax <argv>`` run on the project. A command that
        raises fails the test with the exception's text and without its frames, which hold the readers it opened."""
        started = time.perf_counter()
        raised = None
        try:
            return command_on(self.host, self.projects, *argv, cwd=self.folder)
        except Exception as error:
            raised = "".join(traceback.format_exception_only(error)).strip()
        finally:
            self.timed(" ".join(argv[:2]) if argv[0] in ("store", "result") else argv[0], started)
        raise AssertionError(f"feedbax {' '.join(argv)} raised {raised}")

    def json(self, *argv: str) -> tuple[int, dict, str]:
        """``command`` with ``--json``: its exit code, its output read as JSON, and its standard error."""
        code, out, err = self.command(*argv, "--json")
        return code, json.loads(out) if out.strip() else {}, err

    def succeeds(self, *argv: str) -> dict:
        code, out, err = self.json(*argv)
        assert code == 0, (argv, code, err, out)
        return out

    def run(self, *selectors: str, again: bool = False, until: int | None = None) -> dict:
        """Run ``selectors`` (every row when none), wait for every job of the project to end and require each to
        succeed; the submission."""
        options = [*(["--again"] if again else []), *(["--until", str(until)] if until else [])]
        submission = self.succeeds("run", ".", *selectors, "--start-long", *options)
        assert not [item for item in submission["items"] if item["disposition"] == "rejected"], submission["items"]
        self.settle(submission["project_id"])
        return submission

    def submit_waiting(self, *selectors: str, again: bool = False) -> None:
        """Submit ``selectors`` as `run` does, with every delivery held, so that the admitted jobs wait to start until
        `deliver`."""
        assert self.waiting is None
        held = ExitStack()
        held.enter_context(deliveries_held())
        self.stack.callback(held.close)
        submission = self.succeeds("run", ".", *selectors, "--start-long", *(["--again"] if again else []))
        assert "admitted" in {item["disposition"] for item in submission["items"]}, submission["items"]
        self.waiting = held, submission["project_id"]

    def deliver(self) -> None:
        """Let the jobs `submit_waiting` held start, and settle them."""
        if self.waiting is not None:
            held, project = self.waiting
            self.waiting = None
            held.close()
            self.settle(project)

    def settle(self, project: str) -> list[dict]:
        """Wait for every job of ``project`` to end and require each to have succeeded or stopped with a checkpoint."""
        started = time.perf_counter()
        jobs = self.settled(project)
        self.timed("jobs", started)
        failed = {
            job["request"]: job["outcome"] for job in jobs
            if job["state"] not in ("succeeded", "reused", "not_chosen") and not (job["state"] == "stopped" and job["checkpoint"])
            and job["id"] not in self.failed
        }
        assert not failed, failed
        return jobs

    def _settled(self, project: str) -> tuple[list[dict]] | None:
        jobs = self.jobs(project)
        return (jobs,) if all(job["outcome"] for job in jobs) else None

    def serve(self, name: str) -> None:
        """Serve the Host root ``name``, ending the Host served before."""
        started = time.perf_counter()
        if self.host_scope is not None:
            self.host_scope.close()
        self.host_scope = self.stack.enter_context(ExitStack())
        write_code(edited=self.edited_code)
        self.served = self.host_scope.enter_context(inline_host_at((self.root / name).resolve()))
        self.timed("host", started)

    def new_home(self) -> None:
        self.homes += 1
        self.serve(f"host-{self.homes}")

    def restart(self) -> None:
        self.serve(self.host.root.relative_to(self.root.resolve()).as_posix())

    @contextmanager
    def api(self) -> Iterator[TestClient]:
        """A client of a backend of the project's folder on its own client of the Host, as a Studio window reaches it."""
        from feedbax.web.app import create_app

        app = create_app(projects_dir=self.projects, automatic_run="off", host=HostClient(self.host.root, interpreter=None))
        with TestClient(app) as client:
            yield client

    def stop(self) -> None:
        if self.host_scope is not None:
            self.host_scope.close()
        self.host_scope = self.served = None

    def saved(self) -> Saved:
        """Stop the Host and keep the journey as it stands at ``root``, for `Saved.begin` to copy."""
        assert self.served is not None
        host = self.served.root.relative_to(self.root.resolve()).as_posix()
        self.stop()
        return Saved(
            self.root, project_id(self.folder), host, list(self.edits), self.homes, set(self.failed), self.edited_code,
        )


@dataclass(frozen=True)
class Saved:
    """A journey kept as it stood after some operations, with its Host stopped: each row that starts there begins on
    a copy."""

    root: Path
    project: str
    host: str
    edits: list[Edit]
    homes: int
    failed: set[str]
    edited_code: bool = False

    def begin(self, root: Path, stack: ExitStack) -> Journey:
        """A copy at ``root``, served by the copy of the Host that served the original."""
        relocate(self.root, root, self.project)
        journey = Journey(
            root, kept=False, stack=stack, edits=list(self.edits), homes=self.homes, failed=set(self.failed),
            edited_code=self.edited_code,
        )
        journey.serve(self.host)
        assert self.host != "host" or journey.jobs(project_id(journey.folder)), "the Host knows the copy's jobs"
        return journey


class Reference:
    """What one run of the project with everything kept, on one Host, records of each output: the project as each
    sequence of edits leaves it, each request run once in one Store."""

    def __init__(self, root: Path, stack: ExitStack):
        """The reference whose first run is already at ``root``; `run_reference` makes one."""
        self.journey = Journey(root, kept=True, stack=stack)
        self.journey.serve("host")
        self.outputs: dict[OutputKey, Made] = {}
        self.seen: set[tuple[Edit, ...]] = set()
        self._read()

    def _read(self) -> None:
        for key, outputs in made(self.journey.store).items():
            assert len(outputs) == 1 and outputs[0].kept, (key, outputs)
            self.outputs[key] = outputs[0]

    def cover(self, edits: Sequence[Edit]) -> None:
        """Add what the project records as each of ``edits`` in turn leaves it."""
        with code_edition(edited=self.journey.edited_code):
            for count in range(1, len(edits) + 1):
                if (done := tuple(edits[:count])) in self.seen:
                    continue
                self.seen.add(done)
                self.journey.edits = list(done)
                self.journey.save()
                self.journey.run()
                self._read()


def job_rows(host: HostClient, project: str | None = None) -> list[dict[str, Any]]:
    """``host``'s job rows, of ``project`` when one is named, as the JSON objects they are."""
    return cast(list[dict[str, Any]], host.jobs(project=project))


def authored(view: SuccessView, request: str) -> ContentObjectRef:
    """The receipt of ``request``'s authored result, which it must have."""
    ref = view.authored_ref(request)
    if ref is None:
        raise AssertionError(f"{request} has no result")
    return ref


def run_reference(root: Path) -> None:
    """Run the project with everything kept once on its own Host at ``root``, and stop the Host."""
    with ExitStack() as stack:
        journey = Journey(root, kept=True, stack=stack)
        journey.save()
        journey.serve("host")
        journey.run()


def check(journey: Journey, reference: Reference) -> None:
    """The five checks, after an operation that damaged nothing.

    1. A Run of everything admits or reuses each row and every job it starts succeeds; a second Run reuses everything.
    2. Every output listed kept opens; every one listed not kept is so recorded.
    3. Nothing listed kept is held only by past results that a collection keeping none would remove.
    4. Check reports nothing.
    5. Every stored value equals the reference's, but a result a conversion of the Store left under its old request
       id, which is no request of the project.
    6. No output made again differs from what the result it superseded recorded.
    """
    started = time.perf_counter()
    reference.cover(journey.edits)
    submission = journey.run()
    if any(item["disposition"] != "reused" for item in submission["items"]):
        submission = journey.run()
        admitted = [item["run_key"] for item in submission["items"] if item["disposition"] != "reused"]
        assert not admitted, ("1: a second Run reuses everything", admitted)
    left = read_conversion(journey.store).left
    stored = {key: outputs for key, outputs in made(journey.store).items() if key[0] not in left}
    differ = {
        key: [(output.attempt, output.kept, output.product.recorded.sha256[:12]) for output in outputs]
        for key, outputs in stored.items()
        if reference_key(key) not in reference.outputs
        or not all(same_values(output, reference.outputs[reference_key(key)]) for output in outputs)
    }
    assert not differ, ("5: stored values differ from the reference's", {
        key: (made, reference.outputs[ref].product.recorded.sha256[:12] if (ref := reference_key(key)) in reference.outputs
              else None)
        for key, made in differ.items()
    })
    listed = journey.succeeds("result", "outputs", *STEPS)
    kept: dict[OutputKey, list[Made]] = {}
    for result in listed["results"]:
        for output in result["outputs"]:
            key = (result["request_id"], output["role"], output["name"])
            if output["custody"] == "kept":
                kept[key] = [each for each in stored.get(key, ()) if each.kept and each.opens()]
                assert kept[key], ("2: listed kept and opens from no receipt", result["address"], output["name"])
            else:
                assert any(not each.kept for each in stored.get(key, ())), (
                    "2: listed not kept and recorded kept", result["address"], output["name"],
                )
    plan = journey.succeeds("store", "gc", ".", "--keep", "none")
    due = {item["attempt"] for item in plan["due"]}
    lost = [key for key, outputs in kept.items() if {each.attempt for each in outputs} <= due]
    assert not lost, ("3: listed kept and held only by results due", lost)
    code, out, err = local_command("check", journey.folder, "--json")
    report = json.loads(out)
    assert code == 0 and not report["findings"], ("4: check reports nothing", code, report, err)
    remade = {job["request"]: job["outcome"]["differs"] for job in journey.jobs() if "differs" in (job["outcome"] or {})}
    assert not remade, ("6: an output made again differs", remade)
    journey.timed("checks", started)
