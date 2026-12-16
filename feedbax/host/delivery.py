"""The delivery a Host gave the job that is running.

A job reads its delivery with `current_delivery()`. A process that runs one delivery at a time holds it in its
environment (`Delivery.environment`), which is all a job given only an argv receives. A thread given a delivery
holds it in its context (`delivering`), so deliveries run in threads of one process do not see each other's.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import json
import os
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Pinned:
    """A file the Host wrote for the delivery, with the digest it had when the Host assigned the job."""

    path: Path
    sha256: str


@dataclass(frozen=True, slots=True)
class Delivery:
    job_id: str
    input: Path
    event_log: Path
    stop_file: Path
    scratch: Path
    """The job's own files, deleted when it is terminal; its temporary directory (`TMPDIR`)."""
    log: Path
    """The delivery's log, to which descriptors 1 and 2 append."""
    frame: Path
    """Where a Train writes its latest frame, replacing the one before."""
    bound_inputs: Pinned | None = None
    """The job's inputs as the Host bound them (`feedbax.contracts.job_inputs.delivery`)."""
    live_evaluate: Pinned | None = None
    held: Path | None = None
    """The Host's held outputs, which a light job reads where its input is not kept."""
    requests: dict[str, dict[str, str]] = field(default_factory=dict, hash=False)
    """The requests the job answers, each with its `custody` (`feedbax.contracts.jobs.Custody`) and the `attempt` its
    receipt names; its result states an outcome for each (`feedbax.host.publication.result`)."""
    attempt: dict = field(default_factory=dict, hash=False)
    """What the job's receipt states of the attempt beyond its inputs: its `target` and the `predecessor` it
    supersedes, as the job's data names them."""

    @property
    def target(self):
        from feedbax.contracts.execution_target import attempt_target

        return attempt_target(self.attempt.get("target"))

    @property
    def predecessor(self):
        from feedbax.contracts.effective_success import attempt_predecessor

        return attempt_predecessor(self.attempt)

    @classmethod
    def of(cls, message: dict) -> "Delivery":
        """The delivery of a Host's message to its worker."""
        paths = message["paths"]

        def pinned(name: str) -> Pinned | None:
            return Pinned(Path(paths[name]), message[f"{name}_sha256"]) if name in paths else None

        return cls(
            job_id=message["job_id"], input=Path(paths["input"]), event_log=Path(paths["event_log"]),
            stop_file=Path(paths["stop_file"]), scratch=Path(paths["scratch"]), log=Path(paths["log"]),
            frame=Path(paths["frame"]), bound_inputs=pinned("bound_inputs"),
            live_evaluate=pinned("live_evaluate"), held=Path(paths["held"]) if "held" in paths else None,
            requests=message["requests"], attempt=message.get("attempt") or {},
        )

    @classmethod
    def from_environment(cls) -> "Delivery":
        environ = os.environ

        def pinned(name: str) -> Pinned | None:
            path = environ.get(f"FEEDBAX_HOST_{name}")
            return None if path is None else Pinned(Path(path), environ[f"FEEDBAX_HOST_{name}_SHA256"])

        return cls(
            job_id=environ["FEEDBAX_HOST_JOB_ID"], input=Path(environ["FEEDBAX_HOST_INPUT"]),
            event_log=Path(environ["FEEDBAX_HOST_EVENT_LOG"]), stop_file=Path(environ["FEEDBAX_HOST_STOP_FILE"]),
            scratch=Path(environ["FEEDBAX_HOST_SCRATCH"]), log=Path(environ["FEEDBAX_HOST_LOG"]),
            frame=Path(environ["FEEDBAX_HOST_FRAME"]),
            bound_inputs=pinned("BOUND_INPUTS"),
            live_evaluate=pinned("LIVE_EVALUATE"),
            held=Path(environ["FEEDBAX_HOST_HELD"]) if "FEEDBAX_HOST_HELD" in environ else None,
            requests=json.loads(environ["FEEDBAX_HOST_REQUESTS"]),
            attempt=json.loads(environ.get("FEEDBAX_HOST_ATTEMPT", "{}")),
        )

    def environment(self) -> dict[str, str]:
        environment = {
            "FEEDBAX_HOST_JOB_ID": self.job_id,
            "FEEDBAX_HOST_INPUT": str(self.input),
            "FEEDBAX_HOST_EVENT_LOG": str(self.event_log),
            "FEEDBAX_HOST_STOP_FILE": str(self.stop_file),
            "FEEDBAX_HOST_SCRATCH": str(self.scratch),
            "TMPDIR": str(self.scratch),
            "FEEDBAX_HOST_LOG": str(self.log),
            "FEEDBAX_HOST_FRAME": str(self.frame),
            "FEEDBAX_HOST_REQUESTS": json.dumps(self.requests),
        }
        if self.held is not None:
            environment["FEEDBAX_HOST_HELD"] = str(self.held)
        if self.attempt:
            environment["FEEDBAX_HOST_ATTEMPT"] = json.dumps(self.attempt)
        for name, pinned in (("BOUND_INPUTS", self.bound_inputs), ("LIVE_EVALUATE", self.live_evaluate)):
            if pinned is not None:
                environment[f"FEEDBAX_HOST_{name}"] = str(pinned.path)
                environment[f"FEEDBAX_HOST_{name}_SHA256"] = pinned.sha256
        return environment


_current: ContextVar[Delivery] = ContextVar("feedbax_host_delivery")


def current_delivery() -> Delivery:
    """The delivery of this thread's context, or else of this process's environment."""
    try:
        return _current.get()
    except LookupError:
        return Delivery.from_environment()


@contextmanager
def delivering(delivery: Delivery) -> Iterator[Delivery]:
    token = _current.set(delivery)
    try:
        yield delivery
    finally:
        _current.reset(token)
