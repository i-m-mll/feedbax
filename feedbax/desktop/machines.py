"""The RunPod machines a user added: a GPU type and an hourly ceiling each, on the platform the release pins."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from feedbax._private_json import read_private_json, write_private_json
from feedbax.contracts.base import StrictModel
from feedbax.contracts.execution_target import KeepOpen, SessionTargetProfile
from feedbax.orchestration.runpod_session import RunPodSessionProvider
from feedbax.orchestration.runpod_session_provider import RunPodPlatform, RunPodResources

MACHINES_SCHEMA = "feedbax.desktop.machines.v1"
MACHINES_FILENAME = "machines.json"
_MAX_BYTES = 64 * 1024

type MachineId = Annotated[str, Field(pattern=r"^runpod-[a-z0-9][a-z0-9-]{0,63}$")]
type Microusd = Annotated[int, Field(gt=0, strict=True)]


class Machine(StrictModel):
    """A RunPod GPU type, the most an hour of it may cost, and the most one approved session may spend.

    ``maximum_microusd`` defaults to one hour at the hourly ceiling and is written only when it differs.
    """

    label: Annotated[str, Field(min_length=1)]
    gpu: Annotated[str, Field(min_length=1)]
    hourly_microusd: Microusd
    maximum_microusd: Microusd | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _default_maximum(self) -> Machine:
        if self.maximum_microusd == self.hourly_microusd:
            self.maximum_microusd = None
        return self

    @property
    def session_maximum_microusd(self) -> int:
        return self.hourly_microusd if self.maximum_microusd is None else self.maximum_microusd

    def profile(self, machine_id: str, platform: RunPodPlatform) -> SessionTargetProfile:
        """The session target this machine is on ``platform``, with its full RunPod resources."""
        resources = RunPodResources(**dict(platform), gpu_id=self.gpu, hourly_microusd=self.hourly_microusd)
        return SessionTargetProfile(
            kind="session", id=machine_id, label=self.label, driver=RunPodSessionProvider.target,
            resources=resources.model_dump(mode="json"), lifecycle=KeepOpen(),
            maximum_microusd=self.session_maximum_microusd,
        )


class Machines(StrictModel):
    schema_id: Literal["feedbax.desktop.machines.v1"]
    machines: dict[MachineId, Machine] = Field(default_factory=dict, exclude_if=lambda value: not value)

    def profiles(self, platform: RunPodPlatform) -> tuple[SessionTargetProfile, ...]:
        return tuple(machine.profile(machine_id, platform) for machine_id, machine in self.machines.items())

    def added(self, machine: Machine) -> tuple[str, Machines]:
        """A new id for ``machine`` and the document with it added."""
        stem = "runpod-" + (re.sub(r"[^a-z0-9]+", "-", machine.label.lower()).strip("-")[:48] or "machine")
        machine_id = next(
            candidate for index in range(len(self.machines) + 1)
            if (candidate := stem if index == 0 else f"{stem}-{index + 1}") not in self.machines
        )
        return machine_id, self.model_copy(update={"machines": self.machines | {machine_id: machine}})

    def stored(self) -> dict[str, object]:
        return self.model_dump(mode="json", exclude_defaults=True)


def read_machines(settings: Path) -> Machines:
    try:
        return Machines.model_validate(read_private_json(settings / MACHINES_FILENAME, max_bytes=_MAX_BYTES))
    except FileNotFoundError:
        return Machines(schema_id=MACHINES_SCHEMA)


def write_machines(settings: Path, machines: Machines) -> None:
    write_private_json(settings / MACHINES_FILENAME, machines.stored())
