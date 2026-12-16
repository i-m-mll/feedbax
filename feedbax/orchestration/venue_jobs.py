"""Bind saved Jobs on the venue that will execute them."""

from __future__ import annotations

import argparse
from base64 import b64decode
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import os
from pathlib import Path, PurePosixPath
import sys
from tempfile import TemporaryDirectory

from pydantic import TypeAdapter, ValidationError

from feedbax.contracts.refusal import Refused, SessionRefused
from feedbax.project_files import ProjectFiles
from feedbax._atomic import sync_parent_directories, write_bytes_atomic
from feedbax._secure_fs import directory_open_flags, rename_no_replace
from feedbax.contracts.execution_target import SessionTarget
from feedbax.contracts.jobs import StudioJobSubmission
from feedbax.contracts.project_inputs import ProjectName
from feedbax.contracts.project_io import (
    PROJECT_DECLARATION_SUFFIX,
    PROJECT_FILE_FAMILIES,
    TextProjectExternalInputs,
    parse_text_project_files,
    project_semantic_root,
    read_text_project_snapshot,
)
from feedbax.contracts.project_resolution import BaseReaders
from feedbax.contracts.strict_json import strict_json_loads, strict_model_validate_json
from feedbax.contracts.worker_environment import FORWARDED_KEYS
from feedbax.host.client import HostClient
from feedbax.host.io import private_directory
from feedbax.host.errors import defect_reply, failure, refused_reply
from feedbax.host.protocol import SessionAccess
from feedbax.jobs import JobService
from feedbax.planner.compile_session import StepAt
from feedbax.project_environment import WorkerRuntime
from feedbax.orchestration.session import Nonempty, SessionError, SessionModel
from feedbax.orchestration.delegation import Delegation
from feedbax.orchestration.session_jobs import admit_saved_delegation
from feedbax.orchestration.venue_admissions import Unanswered, admissions, answer, call_path
from feedbax.persistence.ssh_store import RemoteStore, SSHStoreConnection
from feedbax.application.bundle import ApplicationRegistryBundle
from feedbax.application.composition import load_application
from feedbax.project_folder import SavedPlanMemo, SettledProjectPlan, _folder_lock, compile_saved_project
from feedbax.project_location import ProjectFolderLocation


_PROJECT_NAME = TypeAdapter(ProjectName)


class _Admission(SessionModel):
    delegation: Delegation
    token: Nonempty
    access: SessionAccess
    placement: SessionTarget


@dataclass(frozen=True)
class VenueJobs:
    """Deliver the reviewed snapshot to a venue using its actual interpreter and Store."""

    connection: SSHStoreConnection
    python: str | PurePosixPath = field(kw_only=True)
    cwd: str | PurePosixPath = field(kw_only=True)
    host_root: str | PurePosixPath = field(kw_only=True)
    projects_root: str | PurePosixPath = field(kw_only=True)
    stores_root: str | PurePosixPath = field(kw_only=True)
    worker_environment: dict[str, str] | None = None

    def __post_init__(self) -> None:
        for value in (self.python, self.cwd, self.host_root, self.projects_root, self.stores_root):
            path = PurePosixPath(value)
            if not path.is_absolute() or ".." in path.parts or "\0" in str(path):
                raise ValueError("Venue admission requires absolute POSIX paths.")
        if self.worker_environment is not None and any(
            key not in FORWARDED_KEYS or not isinstance(value, str) or "\0" in value
            for key, value in self.worker_environment.items()
        ):
            raise ValueError("Invalid venue worker environment.")

    def store(self, project_id: str) -> RemoteStore:
        root = PurePosixPath(self.stores_root) / _PROJECT_NAME.validate_python(project_id)
        return RemoteStore(root, self.connection, python=str(self.python))

    def start(self, request: Delegation, *, token: str, access: SessionAccess, placement: SessionTarget) -> None:
        """Start the admission of ``request`` as ``token`` on the venue, unless one is running; `reply` reads it."""
        environment = ["env", *(f"{key}={value}" for key, value in (self.worker_environment or {}).items())]
        serve = [
            str(self.python), "-B", "-m", "feedbax.orchestration.venue_jobs", str(self.cwd),
            str(self.host_root), str(self.projects_root), str(self.stores_root), token,
        ]
        call = _Admission(delegation=request, token=token, access=access, placement=placement)
        self.connection.run(
            [*environment, *self._admissions(token), "--", *serve], call.model_dump_json().encode(),
        )

    def reply(self, token: str) -> StudioJobSubmission | Unanswered:
        """The submission the admission of ``token`` recorded; or whether it is running, or ended without a reply."""
        reply = strict_json_loads(self.connection.run(self._admissions(token), b""))
        if "error" in reply:
            raise failure(reply["error"])
        if "value" in reply:
            return StudioJobSubmission.model_validate(reply["value"])
        return reply["state"]

    def _admissions(self, token: str) -> list[str]:
        return [str(self.python), "-B", "-m", "feedbax.orchestration.venue_admissions", str(self.projects_root), token]


def _stage_snapshot(root: Path, request: Delegation) -> ProjectFolderLocation:
    if request.files is None or request.request_ids is None:
        raise SessionError("Venue admission requires an authored snapshot and selected request IDs.")
    files = {}
    for relative, data in request.files.items():
        path = PurePosixPath(relative)
        declaration = len(path.parts) == 1 and path.suffix == PROJECT_DECLARATION_SUFFIX
        member = len(path.parts) == 2 and path.parts[0] in PROJECT_FILE_FAMILIES and path.suffix == ".json"
        if path.as_posix() != relative or not (declaration or member):
            raise SessionError("Invalid authored venue path.")
        if member:
            _PROJECT_NAME.validate_python(path.stem)
        files[relative] = b64decode(data, validate=True)

    destination_parent = private_directory(private_directory(root) / request.revision)
    destination = destination_parent / request.project
    text = parse_text_project_files(destination, files)
    if text.revision != request.revision or project_semantic_root(text.project) != request.semantic_root:
        raise SessionError("Authored snapshot differs from the saved delegation.")
    with TemporaryDirectory(prefix=".stage-", dir=destination_parent) as staged:
        stage = Path(staged)
        for relative, data in files.items():
            write_bytes_atomic(stage / relative, data, replace=False)
        parent = os.open(destination_parent, directory_open_flags(error_factory=OSError))
        try:
            try:
                rename_no_replace(
                    stage.name, destination.name, source_dir_fd=parent, destination_dir_fd=parent,
                    error_factory=OSError, context="venue project snapshot",
                )
            except FileExistsError:
                pass
        finally:
            os.close(parent)
    location = ProjectFolderLocation.selected(destination)
    if read_text_project_snapshot(destination).files != files:
        raise SessionError("The venue already has different bytes for this snapshot.")
    sync_parent_directories(destination)
    return location


@dataclass(frozen=True)
class _DelegatedProjectPlans:
    request: Delegation
    location: ProjectFolderLocation
    store: Path
    bundle: ApplicationRegistryBundle
    memo: SavedPlanMemo = field(default_factory=SavedPlanMemo, repr=False, compare=False)

    def _review(self, project_id: str, *, steps: Collection[StepAt] | None = None) -> SettledProjectPlan:
        if project_id != self.request.project:
            raise SessionError("The venue project differs from the authenticated delegation.")
        with _folder_lock(self.location, write=False) as folder:
            text = read_text_project_snapshot(folder.path)
        if text.revision != self.request.revision or project_semantic_root(text.project) != self.request.semantic_root:
            raise SessionError("Authored snapshot differs from the saved delegation.")
        authority = self.location.path.parent
        read_pin = TextProjectExternalInputs(text, authority=authority).read
        files = ProjectFiles(text.root, text.store_path, authority=authority)
        return compile_saved_project(
            text, self.bundle, project_id=self.request.project, store=self.store,
            readers=BaseReaders(figure_external=read_pin, files=files), memo=self.memo, steps=steps,
        )

    def read_plan(
        self, project_id: str, *, revision: str | None, steps: Collection[StepAt] | None = None,
    ) -> SettledProjectPlan:
        if revision != self.request.revision:
            raise SessionError("The requested revision differs from the authenticated delegation.")
        return self._review(project_id, steps=steps)

    def admission_plan(self, project_id: str, *, steps: Collection[StepAt] | None = None) -> SettledProjectPlan:
        return self._review(project_id, steps=steps)

    @contextmanager
    def holding_revision(self, project_id: str, revision: str) -> Iterator[bool]:
        with _folder_lock(self.location, write=False) as folder:
            yield read_text_project_snapshot(folder.path).revision == revision


def _serve(args: argparse.Namespace, call: _Admission) -> StudioJobSubmission:
    if str(call.placement.session_id) != call.access.session_id or call.placement.realization is None:
        raise SessionError("Venue admission requires a realized target matching the controller fence.")
    os.chdir(args.cwd)
    host = HostClient(args.host_root, interpreter=None, session=call.access)
    state = host.session_status()
    if state["expired"] or state["closing"]:
        raise SessionError("The venue session cannot accept a saved delegation.")
    bundle = load_application().bundle
    location = _stage_snapshot(args.projects_root, call.delegation)
    folders = _DelegatedProjectPlans(
        call.delegation, location, private_directory(args.stores_root) / call.delegation.project, bundle,
    )
    return admit_saved_delegation(
        JobService(host, bundle, runtime=WorkerRuntime(Path(sys.executable), args.cwd)), folders, call.delegation, token=call.token,
        placement=call.placement,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cwd", "host_root", "projects_root", "stores_root"):
        parser.add_argument(name, type=Path)
    parser.add_argument("token")
    args = parser.parse_args()
    directory = admissions(args.projects_root)
    try:
        call = strict_model_validate_json(_Admission, call_path(directory, args.token).read_bytes())
        if call.token != args.token:
            raise SessionError("The admission differs from its token.")
        result = _serve(args, call)
        reply = {"value": result.model_dump(mode="json")}
    except Refused as refused:
        reply = refused_reply(refused)
    except ValidationError:
        reply = refused_reply(Refused(SessionRefused(detail="Invalid venue admission request.")))
    except (SessionError, OSError, ValueError) as error:
        reply = refused_reply(Refused(SessionRefused(detail=str(error))))
    except Exception as error:
        reply = defect_reply(error, "a venue admission")
    answer(directory, args.token, json.dumps(reply).encode())


if __name__ == "__main__":
    main()
