"""The RunPod machines a user added, kept in Studio's settings, each a GPU type and an hourly ceiling on the release's
pinned platform."""

from __future__ import annotations

import re
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

from pydantic import Field, model_validator

from feedbax._private_json import read_private_json, write_private_json
from feedbax.contracts.base import StrictModel
from feedbax.contracts.execution_target import KeepOpen, SessionTargetProfile
from feedbax.contracts.jobs import RunPodMachine
from feedbax.orchestration.runpod_session_provider import RunPodPlatform, RunPodResources
from feedbax.web.services.runpod_connection import RUNPOD_TARGET

MACHINES_SCHEMA = "feedbax.desktop.machines.v1"
MACHINES_FILENAME = "machines.json"
_MAX_BYTES = 64 * 1024

type MachineId = Annotated[str, Field(pattern=r"^runpod-[a-z0-9][a-z0-9-]{0,63}$")]


def machine_profile(machine_id: str, machine: RunPodMachine, platform: RunPodPlatform) -> SessionTargetProfile:
    """The session target ``machine`` is on ``platform``, with its full RunPod resources."""
    resources = RunPodResources(
        **dict(platform), gpu_id=machine.gpu, hourly_microusd=machine.hourly_microusd,
        compute_slots=machine.compute_slots,
    )
    return SessionTargetProfile(
        kind="session", id=machine_id, label=machine.label, driver=RUNPOD_TARGET,
        resources=resources.model_dump(mode="json"), lifecycle=KeepOpen(kind="keep-open"),
        maximum_microusd=machine.session_maximum_microusd,
    )


class Machines(StrictModel):
    schema_id: Literal["feedbax.desktop.machines.v1"]
    machines: dict[MachineId, RunPodMachine] = Field(default_factory=dict, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def _default_maximums(self) -> Machines:
        """A maximum of one hour at the hourly ceiling is the default, and is not stored."""
        self.machines = {
            key: machine.model_copy(update={"maximum_microusd": None})
            if machine.maximum_microusd == machine.hourly_microusd else machine
            for key, machine in self.machines.items()
        }
        return self

    def profiles(self, platform: RunPodPlatform) -> tuple[SessionTargetProfile, ...]:
        return tuple(machine_profile(key, machine, platform) for key, machine in self.machines.items())

    def added(self, machine: RunPodMachine) -> tuple[str, Machines]:
        """A new id for ``machine`` and the document with it added."""
        stem = "runpod-" + (re.sub(r"[^a-z0-9]+", "-", machine.label.lower()).strip("-")[:48] or "machine")
        machine_id = next(
            candidate for index in range(len(self.machines) + 1)
            if (candidate := stem if index == 0 else f"{stem}-{index + 1}") not in self.machines
        )
        return machine_id, Machines.model_validate(
            {"schema_id": self.schema_id, "machines": self.machines | {machine_id: machine}},
        )

    def stored(self) -> dict[str, object]:
        return self.model_dump(mode="json", exclude_defaults=True)


def read_machines(settings: Path) -> Machines:
    try:
        return Machines.model_validate(read_private_json(settings / MACHINES_FILENAME, max_bytes=_MAX_BYTES))
    except FileNotFoundError:
        return Machines(schema_id=MACHINES_SCHEMA)


class SettingsMachines:
    """The machines in ``settings``, as profiles on ``platform``; the owner of remote runs adds to them."""

    def __init__(self, settings: Path, platform: RunPodPlatform) -> None:
        self._settings = settings
        self._platform = platform
        self._lock = Lock()

    def profiles(self) -> tuple[SessionTargetProfile, ...]:
        return read_machines(self._settings).profiles(self._platform)

    def add(self, machine: RunPodMachine) -> str:
        with self._lock:
            machine_id, document = read_machines(self._settings).added(machine)
            write_private_json(self._settings / MACHINES_FILENAME, document.stored())
        return machine_id
