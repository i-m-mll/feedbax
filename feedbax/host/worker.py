"""Detached worker that accepts each delivery before touching its payload."""

import ctypes
import fcntl
import importlib
import json
import os
import resource
import shutil
import socket
import sys
import tempfile
import threading
import time
import traceback
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Protocol

from .delivery import Delivery
from .io import EVIDENCE_FILE, GPU_PLATFORMS, JAX_CACHE_ENV, TOKEN_ENV, append, encode, read_worker_result, receive, write_json
from .jax_cache import install_when_imported
from .protocol import MANAGED_ENTRYPOINTS, MAX_RPC_BYTES, TRAINING_ENTRYPOINT
from .source_roster import SourceRoster

MAX_DELIVERIES = 50
MAX_RESIDENT_BYTES = 2 * 2**30


def _sources() -> dict[Path, tuple[int, int]]:
    """Capture loaded source, including the plugins composed during prewarm."""
    snapshots = {}
    for module in list(sys.modules.values()):
        if source := getattr(module, "__file__", None):
            path = Path(source)
            if path in snapshots:
                continue
            try:
                info = path.stat()
            except FileNotFoundError:
                continue
            snapshots[path] = (info.st_mtime_ns, info.st_size)
    return snapshots


def _sources_changed(snapshots: dict[Path, tuple[int, int]]) -> bool:
    for path, original in snapshots.items():
        try:
            info = path.stat()
        except FileNotFoundError:
            return True
        if (info.st_mtime_ns, info.st_size) != original:
            return True
    return False


def raise_open_file_limit() -> None:
    """Raise this process's soft limit on open files to the most it may hold.

    A delivery holds each input it reads open until it returns, so an Analyze over a few hundred datasets holds
    hundreds of descriptors. launchd starts the Service with a soft limit of 256, and every process under it inherits
    that unless it raises its own. On macOS the most is the lesser of the hard limit and `kern.maxfilesperproc`.
    """
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    ceiling = hard
    if sys.platform == "darwin":
        value, size = ctypes.c_int(), ctypes.c_size_t(ctypes.sizeof(ctypes.c_int))
        if ctypes.CDLL(None, use_errno=True).sysctlbyname(
            b"kern.maxfilesperproc", ctypes.byref(value), ctypes.byref(size), None, ctypes.c_size_t(0),
        ):
            raise OSError(ctypes.get_errno(), "Could not read kern.maxfilesperproc")
        ceiling = min(hard, value.value)
    if soft < ceiling:
        resource.setrlimit(resource.RLIMIT_NOFILE, (ceiling, hard))


def main(control_fd: str, report_fd: str, profile_path: str) -> int:
    raise_open_file_limit()
    profile = json.loads(Path(profile_path).read_text())
    control = socket.socket(fileno=int(control_fd))
    site = Process(int(report_fd))
    if cache := os.environ.get(JAX_CACHE_ENV):
        install_when_imported(Path(cache))
    gpu_training = profile["warm_entrypoint"] == TRAINING_ENTRYPOINT and os.environ.get("JAX_PLATFORMS") == GPU_PLATFORMS
    device_lock = Path(profile_path).parent.parent / "device.lock" if gpu_training else None
    if profile["warm_entrypoint"] in MANAGED_ENTRYPOINTS:
        boot_ns = time.time_ns()
        with SourceRoster(3, "Feedbax executed source") as entered:
            entered.enable()
            from feedbax.validity.recording import WorkerRecorder

            recorder = WorkerRecorder(entered, boot_ns=boot_ns)
            with recorder.monitor():
                return serve(profile, control, site, recorder, device_lock=device_lock)
    return serve(profile, control, site, None, device_lock=device_lock)


def initialize_device(lock: Path) -> None:
    """Initialize this process's GPU while no other worker of the Host initializes its own.

    JAX processes that initialize one GPU together race in cuDNN handle setup, and all but one fail.
    """
    import jax

    with lock.open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        jax.jit(lambda x: x * x + 1)(2).block_until_ready()


class Site(Protocol):
    """What runs a worker's deliveries, and what a delivery may do to it.

    `serve` holds `exclusive()` from taking a delivery until reporting its status, and while importing.
    """

    @property
    def token(self) -> str:
        """The token the Host gave the worker, which its acceptance of each delivery carries."""
        ...

    def exclusive(self) -> AbstractContextManager[object]: ...

    def accepted(self, log: Path, *, final: bool) -> None:
        """The delivery logging to `log` has been taken; `final` when the worker serves no other."""

    def enter(self, delivery: Delivery, startup_log: Path) -> None:
        """Give the process to the delivery, which reads it with `current_delivery`."""

    def leave(self) -> None:
        """Take the process back from a delivery that returned."""

    def finished(self, log: Path, status: int) -> None: ...

    def retirement(self, threads: set[threading.Thread], served: int) -> str | None:
        """Why the worker must not take another delivery, if it must not."""


class Process:
    """A worker process of its own: each delivery has the environment the worker had when it was ready for its
    first, with its own added, and its own stdio.

    Its launcher, the process-group leader, reads `report` and records each delivery's terminal event.
    """

    def __init__(self, report: int):
        self.report = report
        self.environment: dict[str, str] | None = None
        self.streams = (os.dup(1), os.dup(2))

    @property
    def token(self) -> str:
        return os.environ[TOKEN_ENV]

    def exclusive(self) -> AbstractContextManager[object]:
        return nullcontext()

    def accepted(self, log: Path, *, final: bool) -> None:
        os.write(self.report, encode({"event_log": str(log)}))
        if final:
            os.close(self.report)

    def enter(self, delivery: Delivery, startup_log: Path) -> None:
        sys.stdout.flush()
        sys.stderr.flush()
        with startup_log.open("rb") as source, delivery.log.open("ab", buffering=0) as log:
            shutil.copyfileobj(source, log)
            for fd in (1, 2):
                os.dup2(log.fileno(), fd)
        if self.environment is None:
            self.environment = dict(os.environ)
        os.environ.clear()
        os.environ.update(self.environment)
        os.environ.update(delivery.environment())
        tempfile.tempdir = str(delivery.scratch)

    def leave(self) -> None:
        sys.stdout.flush()
        sys.stderr.flush()
        for fd, saved in zip((1, 2), self.streams):
            os.dup2(saved, fd)

    def finished(self, log: Path, status: int) -> None:
        os.write(self.report, encode({"status": status}))

    def retirement(self, threads: set[threading.Thread], served: int) -> str | None:
        if set(threading.enumerate()) != threads:
            return "the delivery changed the live Python threads"
        # Imported after a delivery: the bootstrap imports the worker without the project's environment.
        from .memory import resident_bytes

        # By what the delivery left resident, not its peak: the peak was claimed through memory admission.
        held = resident_bytes()
        if held > MAX_RESIDENT_BYTES:
            return f"it holds {held / 2**20:.0f} MiB after its delivery, more than {MAX_RESIDENT_BYTES / 2**20:.0f} MiB"
        if served >= MAX_DELIVERIES:
            return f"it has served {served} deliveries"
        return None


def serve(profile: dict, control: socket.socket, site: Site, recorder, *, device_lock: Path | None = None) -> int:
    """Serve the Host's deliveries on `control` until it closes, the worker's source changes, or it retires.

    With `device_lock`, the worker initializes its GPU under that lock before it imports anything else.
    """
    entrypoint, import_error = None, None
    with site.exclusive():
        try:
            if device_lock is not None:
                initialize_device(device_lock)
            for module in profile["preload"]:
                importlib.import_module(module)
            if ref := profile["warm_entrypoint"]:
                module_name, function = ref.split(":", 1)
                entrypoint = getattr(importlib.import_module(module_name), function)
        except Exception as error:  # noqa: BLE001 -- foreign executor boundary
            import_error = (error, traceback.format_exc())
        snapshots = _sources() if recorder is None else None
        if recorder is not None:
            recorder.observe_new_sources()
    # A job with only an argv replaces this process image, so only a warm worker serves again.
    reusable = bool(profile["warm_entrypoint"])
    served, held = 0, None
    with control:
        while True:
            if recorder is not None:
                held = recorder.held_project
            try:
                control.sendall(encode({"kind": "ready", "served": served, "project": held and str(held)}))
                message = receive(control, MAX_RPC_BYTES)
            except (OSError, EOFError):
                return 0
            with site.exclusive():
                if (recorder.changed() if recorder is not None else _sources_changed(snapshots)):
                    return 0
                source_error = None
                if recorder is not None:
                    try:
                        if (project := message.get("project_root")) is not None:
                            environment = message["environment_root"]
                            recorder.bind_project(
                                Path(project), environment_root=Path(environment) if environment else None,
                            )
                        recorder.start_delivery()
                    except (OSError, ValueError) as error:
                        source_error = error
                if not reusable:
                    control.close()
                threads = set(threading.enumerate())
                delivery = Delivery.of(message)
                status = _execute(
                    message, delivery, site, entrypoint, import_error, reusable=reusable, recorder=recorder,
                    source_error=source_error,
                )
                if not reusable:
                    return status
                served += 1
                # Failed deliveries can load code without publishing a snapshot.
                source_changed = recorder is not None and recorder.observe_new_sources()
                site.leave()
                site.finished(delivery.event_log, status)
                if import_error is not None or source_changed:
                    return status
                if snapshots is not None:
                    loaded = {path: info for path, info in _sources().items() if path not in snapshots}
                    snapshots |= loaded
                    if held is None and (project := message.get("project_root")) is not None:
                        root = Path(project).resolve()
                        if any(path.resolve().is_relative_to(root) for path in loaded):
                            held = root
                if reason := site.retirement(threads, served):
                    print(f"Worker retired after delivery {served}: {reason}.", file=sys.stderr, flush=True)
                    return status


def _execute(
    message: dict, delivery: Delivery, site: Site, entrypoint, import_error, *, reusable: bool, recorder, source_error,
) -> int:
    log = delivery.event_log
    site.accepted(log, final=not reusable)
    if not write_json(log, {"kind": "accepted", "data": {"token": site.token}}, exclusive=True):
        return 0
    site.enter(delivery, Path(message["startup_log"]))
    try:
        expires_at = message.get("expires_at")
        if expires_at is not None and time.time() >= expires_at:
            append(
                log,
                "result",
                {
                    "outcome": "failed",
                    "error": {
                        "code": "session_expired",
                        "message": "The venue session expired before the worker could start.",
                    },
                },
                sync=True,
            )
            return 1
        if import_error is not None:
            error, detail = import_error
            print(detail, file=sys.stderr)
            append(
                log,
                "result",
                {
                    "outcome": "failed",
                    "error": {
                        "code": "worker_import_failed",
                        "message": str(error),
                    },
                },
                sync=True,
            )
            return 1
        if source_error is not None:
            raise source_error
        argv = message["argv"]
        if entrypoint is None:
            os.execvpe(argv[0], argv, os.environ)
        if recorder is None or message.get("project_root") is None:
            return int(entrypoint(argv[1:]) or 0)
        return _record_execution(message, recorder, log, entrypoint, argv[1:])
    except Exception as error:  # noqa: BLE001 -- foreign executor boundary
        traceback.print_exc()
        append(
            log,
            "result",
            {
                "outcome": "failed",
                "error": {
                    "code": "worker_exception",
                    "message": str(error),
                },
            },
            sync=True,
        )
        return 1


def _record_execution(message, recorder, log: Path, entrypoint, argv) -> int:
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.validity.environment import EnvironmentMismatch
    from feedbax.persistence.evidence import release_staged, stage_evidence

    root = Path(message["store_root"])
    try:
        with recorder.delivery(message["job_id"], root, log.parent):
            status = int(entrypoint(argv) or 0)
            if status == 0 and (read_worker_result(log) or {}).get("outcome") == "succeeded":
                store = ImmutableArtifactBlobProvider(root)
                ref = stage_evidence(store, lambda: recorder.snapshot(store))
                try:
                    write_json(log.with_name(EVIDENCE_FILE), ref.model_dump(mode="json"))
                except OSError:
                    release_staged(store, message["job_id"])
                    raise
            return status
    except EnvironmentMismatch as error:
        append(
            log, "result", {"outcome": "failed", "error": {"code": "environment_lock_mismatch", "message": str(error)}},
            sync=True,
        )
        return 1
