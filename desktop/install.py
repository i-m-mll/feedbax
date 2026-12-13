"""Install or recover a verified whole Studio release on macOS."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import select
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from seal import (
    APP_NAME, BACKGROUND_APP, COMPONENTS, FIXTURE_PREFIX, LAUNCHER, SEAL_GUARD, STAGED_BUNDLE, allow_owner_write,
    background_identifier, MANIFEST, clone, command, installation_path, json_bytes, verify,
)

JOURNAL_SCHEMA = "feedbax.desktop.install.v1"
STAGE_PREFIX = ".feedbax-replace-"
LSREGISTER = (
    "/System/Library/Frameworks/CoreServices.framework/Frameworks/"
    "LaunchServices.framework/Support/lsregister"
)

# Guards against a hang, each well beyond the worst time observed; none is an estimate.
STAGE_GUARD = 2.0 * SEAL_GUARD
"""Cloning a staged release beside the destination and verifying the clone: one whole-bundle `codesign --verify`,
guarded by `SEAL_GUARD`, and the inventory hash, which reads the bundle once more."""
START_GUARD = 300.0
"""A registered service becoming ready and starting its home backend, which the launcher asks for once so that a
release that cannot serve a window fails here; a freshly unpacked release's first start measured 41 s."""
HOST_EXIT_GUARD = 120.0
"""A retiring release's Host process exiting after its service reported ready_to_stop."""
COMMAND_GUARD = 60.0
"""A command that waits on nothing of ours: a launcher query, registration, lsregister, ps."""
HEALTH_LIMIT = START_GUARD + COMMAND_GUARD
"""`service health --wait START_GUARD`."""

# A stop is not guarded: it waits on the Service's and the Host's state, and each process in it bounds only the
# silence of the one it waits on. `service stop` and this installer say they are alive every `REPEAT` seconds with a
# `{"seconds": n}` line, and a reader of either gives it up after `SILENCE` seconds without a line.
REPEAT = 15.0
"""`feedbax.desktop.control.STREAM_REPEAT_SECONDS`."""
SILENCE = 60.0
"""`feedbax.desktop.control.STREAM_SILENCE_SECONDS`."""

STOP_WAIT = 600.0
"""The deadline that a launcher of the deadline generation requires with `service stop --wait`: transition code,
deleted with `DEADLINE_LAUNCHER_UNKNOWN`."""

SECONDS: dict[str, float] = {}
"""The seconds of each stage of this process's `install`, reported with its outcome."""


@contextmanager
def _timed(stage: str) -> Iterator[None]:
    start = time.monotonic()
    try:
        yield
    finally:
        SECONDS[stage] = round(SECONDS.get(stage, 0.0) + time.monotonic() - start, 2)


def _launch_services(app: Path, *, register: bool) -> None:
    if register:
        subprocess.run([LSREGISTER, "-f", str(app)], check=True, timeout=COMMAND_GUARD)
        return

    helper = app / "Contents" / BACKGROUND_APP
    for path in ((helper, app) if helper.is_dir() else (app,)):
        result = subprocess.run(
            [LSREGISTER, "-u", str(path)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=COMMAND_GUARD,
        )
        # A staged or moved bundle may have no entry for this exact path.
        absent = f"failed to scan {path}: -10814" in result.stdout.splitlines()
        if not (result.returncode == 1 and absent):
            result.check_returncode()


class ServiceFailed(RuntimeError):
    """A launcher service command failed; the message carries what it wrote to stderr."""


class Silent(RuntimeError):
    """A process that says it is alive printed nothing for `SILENCE` seconds, and was ended."""


def follow(arguments: list, *, pass_fds: tuple[int, ...] = (), cwd: Path | None = None, env: dict | None = None) -> dict:
    """Run a process that prints `{"seconds": n}` lines while it works and its result last, and return the result.

    However long it works, it is given up, killed and refused as `Silent` only when it prints nothing for `SILENCE`
    seconds. A failed process raises `subprocess.CalledProcessError` with what it wrote to stderr.
    """
    process = subprocess.Popen(
        arguments, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, pass_fds=pass_fds, cwd=cwd, env=env,
    )
    errors: list[str] = []
    reader = threading.Thread(target=lambda: errors.append(process.stderr.read()), daemon=True)
    reader.start()
    result = None
    with process:
        while True:
            ready, _, _ = select.select([process.stdout], [], [], SILENCE)
            if not ready:
                process.kill()
                raise Silent(f"`{' '.join(map(str, arguments))}` said nothing for {SILENCE:g} s")
            line = process.stdout.readline()
            if not line:
                break
            # A result may carry its own `seconds`, the installer's stage timings; only a count of seconds says alive.
            if not isinstance((value := json.loads(line)).get("seconds"), int):
                result = value
        process.wait()
        reader.join()
    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, arguments, stderr="".join(errors))
    if result is None:
        raise RuntimeError(f"`{' '.join(map(str, arguments))}` printed no result")
    return result


def _service(app: Path, *args: str, lock: int | None = None, limit: float | None = COMMAND_GUARD) -> dict:
    """The launcher's answer to `service args`, within `limit` seconds, or with `limit=None` for as long as it says it
    is alive."""
    arguments = [str(app / "Contents" / LAUNCHER), "service", *args]
    if lock is not None:
        arguments.extend(("--installation-fd", str(lock)))
    command = " ".join(("service", *args))
    pass_fds = (lock,) if lock is not None else ()
    if limit is None:
        try:
            return follow(arguments, pass_fds=pass_fds)
        except subprocess.CalledProcessError as error:
            raise ServiceFailed(f"`{command}` exited with {error.returncode}: {error.stderr.strip()}") from None
    try:
        result = subprocess.run(arguments, capture_output=True, text=True, timeout=limit, pass_fds=pass_fds)
    except subprocess.TimeoutExpired as expired:
        stderr = expired.stderr.decode(errors="replace") if isinstance(expired.stderr, bytes) else expired.stderr
        raise ServiceFailed(f"`{command}` did not finish within {limit:g} s: {(stderr or '').strip()}") from None
    if result.returncode != 0:
        raise ServiceFailed(f"`{command}` exited with {result.returncode}: {result.stderr.strip()}")
    return json.loads(result.stdout)


def _sync(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _record(path: Path, document: dict) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".installation-")
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as output:
            output.write(json_bytes(document))
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(path)
        _sync(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def _installation(control: Path):
    """Hold `install.lock`, which a second installer fails on, then `installing.lock`, which a client refused by a
    stopping or absent Service waits on (`feedbax/desktop/service.py` `await_install`)."""
    lock = os.open(control / "install.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        installing = os.open(control / "installing.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(installing, fcntl.LOCK_EX)
            yield lock
        finally:
            os.close(installing)
    finally:
        os.close(lock)


def _requirement(app: Path) -> str:
    """The designated requirement of a signed bundle, which the Keychain's access list for the app is bound to."""
    found = re.search(r"^designated => (.+)$", command("codesign", "--display", "-r-", app, timeout=COMMAND_GUARD), re.M)
    if found is None:
        raise ValueError(f"{app} has no designated requirement")
    return found[1]


def _identity(release: dict) -> dict:
    """What identifies a release across receipt schemas: its identifier, its commit and its manifest."""
    return {name: release[name] for name in ("bundle_id", "source_commit", "manifest_sha256")}


def _installed(app: Path) -> dict | None:
    """Identify the release at `app` by its manifest; it was verified when it was installed."""
    return _identity(_installed_release(app)) if app.exists() else None


def _live_sessions(app: Path, disposition: str) -> dict | None:
    """The outcome that defers an install or uninstall while the controller of the home of the release at ``app``
    records a remote session that is not closed, whatever ``disposition`` says: it is about this Mac's jobs, and a
    release that replaces the one a machine runs may not read or collect what that machine makes. A release older
    than the records refuses: it cannot read them. A release made before that refusal prints only its sessions."""
    live = _service(app, "live-sessions")
    if live.get("status") == "records_newer":
        return {"status": "refused", "code": "records_newer", "records": live["records"], "release": live["release"]}
    sessions = live["sessions"]
    return {"status": "deferred", "disposition": disposition, "jobs": {"remote": sessions}} if sessions else None


def _stop(app: Path, disposition: str, lock: int) -> dict | None:
    """Stop and unregister a release's service; the outcome if its jobs defer the stop."""
    try:
        outcome = _service(app, "stop", disposition, lock=lock, limit=None)
    except ServiceFailed as error:
        if DEADLINE_LAUNCHER_UNKNOWN in str(error):
            outcome = _service(
                app, "stop", disposition, "--wait", f"{STOP_WAIT:g}", lock=lock, limit=STOP_WAIT + COMMAND_GUARD,
            )
        elif OLD_LAUNCHER_OWNER_HELD in str(error):
            if _service(app, "health", "--wait", f"{START_GUARD:g}", limit=HEALTH_LIMIT)["status"] != "ready":
                raise
            outcome = _service(app, "stop", disposition, lock=lock, limit=None)
        else:
            raise
    if outcome["status"] == "deferred":
        return outcome
    if outcome["status"] != "ready_to_stop":
        raise RuntimeError(f"the Studio service did not stop: {outcome}")
    _await_bundle_hosts(app)
    _service(app, "unregister", lock=lock)
    return None


# Two earlier launchers stop otherwise, and their texts cannot change; each path goes once no installed release
# predates the launcher that replaced it (issue 2c51d33).
DEADLINE_LAUNCHER_UNKNOWN = "Unknown Studio service operation"
"""`service.rs` `cli` from 9c7229e81d until E4d: its answer to `stop <disposition>`, which it accepted only with
`--wait <seconds>`, a deadline on the whole stop."""
OLD_LAUNCHER_OWNER_HELD = "another Studio service owns this instance"
"""`feedbax/desktop/__main__.py` `_service_lock`, via `retire-host`, under the launcher released before service states
(develop at aab74387): its stop met a service still starting."""


def _bundle_hosts(app: Path) -> dict[int, str]:
    """Return the root of each Host process running on this release's interpreter, by pid."""
    manifest = json.loads((app / "Contents" / "Resources" / "release.json").read_bytes())
    python = (app / "Contents" / manifest["resources"]["python"]).resolve(strict=True)
    rows = subprocess.check_output(
        ["/bin/ps", "-axww", "-o", "pid=,command="], text=True, timeout=COMMAND_GUARD,
    )
    hosts = {}
    for row in rows.splitlines():
        pid, _, command = row.strip().partition(" ")
        interpreter, separator, root = command.strip().partition(" -m feedbax.host --root ")
        interpreter = interpreter.removesuffix(" -I").removesuffix(" -B")
        if separator and Path(interpreter).resolve() == python:
            hosts[int(pid)] = root
    return hosts


def _await_exit(pids: set[int], seconds: float) -> set[int]:
    """Return the processes among `pids` that are still running after `seconds`."""
    queue = select.kqueue()
    try:
        running = set()
        for pid in pids:
            try:
                queue.control([select.kevent(
                    pid, select.KQ_FILTER_PROC, select.KQ_EV_ADD | select.KQ_EV_ONESHOT, select.KQ_NOTE_EXIT,
                )], 0, 0)
            except ProcessLookupError:
                continue
            running.add(pid)
        deadline = time.monotonic() + seconds
        while running and (remaining := deadline - time.monotonic()) > 0:
            for event in queue.control(None, len(running), remaining):
                running.discard(event.ident)
        return running
    finally:
        queue.close()


def _await_bundle_hosts(app: Path) -> None:
    """Wait for the retiring release's Hosts to exit; its own acknowledgement may precede their exit."""
    hosts = _bundle_hosts(app)
    if not hosts or not _await_exit(set(hosts), HOST_EXIT_GUARD):
        return
    remaining = _bundle_hosts(app)
    if remaining:
        listed = ", ".join(f"pid {pid} at {root}" for pid, root in sorted(remaining.items()))
        raise RuntimeError(
            f"The retiring Studio release still owns a Host ({listed}). Stop that Host before continuing.",
        )


def _stderr_since(log: Path, mark: int) -> str:
    """Return what the service wrote to `log` after it was `mark` bytes long."""
    size = log.stat().st_size if log.exists() else 0
    chunks = []
    rotated = log.with_name(log.name + ".1")
    if size < mark and rotated.exists():
        with rotated.open("rb") as previous:
            previous.seek(mark)
            chunks.append(previous.read())
    if log.exists():
        with log.open("rb") as current:
            current.seek(mark if size >= mark else 0)
            chunks.append(current.read())
    return b"".join(chunks).decode(errors="replace").strip()[-8000:]


def _activate(app: Path, receipt: dict, control: Path, lock: int) -> dict:
    _launch_services(app, register=True)
    with _timed("installed_paths"):
        paths = _service(app, "paths")
    if paths["control"] != str(control):
        raise ValueError("the release keeps its state somewhere other than the installed release")
    log = Path(paths["logs"]) / "studio.stderr.log"
    mark = log.stat().st_size if log.exists() else 0
    with _timed("start"):
        registration = _service(app, "register", lock=lock)["status"]
        if registration != "enabled":
            raise RuntimeError(f"Studio background service activation returned {registration}")
        health = _service(app, "health", "--wait", f"{START_GUARD:g}", limit=HEALTH_LIMIT)
    if health["status"] != "ready":
        stderr = _stderr_since(log, mark)
        backend = Path(health["log"]) if health.get("log") else None
        raise RuntimeError(
            f"the selected Studio release did not start ({health['status']})"
            + (f"; its service wrote:\n{stderr}" if stderr else "; its service wrote nothing to stderr")
            + (f"; its home backend wrote to {backend}:\n{_stderr_since(backend, 0)}" if backend is not None else ""),
        )
    if (
        health["release"] != receipt["manifest_sha256"]
        or health["installed_path"] != str(app / "Contents")
        or health["runtime"]["source_commit"] != receipt["source_commit"]
    ):
        raise RuntimeError(f"the selected Studio release is not the one installed: {health}")
    return health


def gui_processes(app: Path) -> list[int]:
    """Return the process IDs of the Studio windows running from this app."""
    executable = str(app / "Contents" / LAUNCHER)
    rows = subprocess.check_output(
        ["/bin/ps", "-axww", "-o", "pid=,command="], text=True, timeout=COMMAND_GUARD,
    )
    gui_commands = {executable, f"{executable} --activity"}
    return [
        int(pid) for pid, _, command in (row.strip().partition(" ") for row in rows.splitlines())
        if command.strip() in gui_commands
    ]


def _require_closed_gui(app: Path) -> None:
    if gui_processes(app):
        raise RuntimeError("Quit the installed Studio GUI before replacing or removing it")


def _transaction_paths(document: dict, destination: Path) -> tuple[Path, Path, Path]:
    stage = Path(document["stage"])
    if (
        document.get("schema") != JOURNAL_SCHEMA
        or document["destination"] != str(destination)
        or stage.parent != destination.parent
        or not stage.name.startswith(STAGE_PREFIX)
        or stage.is_symlink()
    ):
        raise ValueError("installation journal does not belong to the requested destination")
    return stage, stage / APP_NAME, stage / "previous.app"


def _discard_stage(stage: Path) -> None:
    # A bundled venue snapshot is read-only. Unlinking its files requires write
    # permission on their parent directories, including during recovery.
    for directory, _, _ in os.walk(stage, followlinks=False):
        allow_owner_write(Path(directory))
    shutil.rmtree(stage)


def _finish(journal: Path, document: dict, destination: Path) -> None:
    stage, candidate, previous = _transaction_paths(document, destination)
    if stage.exists():
        for bundle in (candidate, previous):
            if bundle.exists():
                _launch_services(bundle, register=False)
    _record(journal, document | {"phase": "complete"})
    if stage.exists():
        _discard_stage(stage)
        _sync(stage.parent)
    journal.unlink()
    _sync(journal.parent)


def _replace(journal: Path, document: dict, destination: Path, lock: int, *, staged: Path | None = None) -> dict:
    """Put the journal's new release in place and start it.

    With `staged`, the installed release has already been stopped and the candidate is cloned from `staged` and
    verified here; without it, the run continues an interrupted one whose candidate is already beside the destination.
    """
    _, candidate, previous = _transaction_paths(document, destination)
    old, new = _key(document["old"]), _key(document["new"])
    installed = _installed(destination)
    if installed != new:
        if installed not in (old, None):
            raise RuntimeError("the destination contains an unexpected release")
        built = document.get("built", COMPONENTS)
        if staged is not None:
            with _timed("stage"):
                clone(staged, candidate)
                if verify(candidate, built) != document["new"]:
                    raise ValueError("the staged release does not match its receipt")
        elif not candidate.exists() or verify(candidate, built) != document["new"]:
            raise RuntimeError("the interrupted installation has no verified staged release; recover it with --rollback")
        if installed is not None:
            if staged is None:
                _require_closed_gui(destination)
                blocked = _stop(destination, document["disposition"], lock)
                if blocked is not None:
                    return blocked
            with _timed("swap"):
                _launch_services(destination, register=False)
                destination.rename(previous)
                _sync(destination.parent)
                _sync(previous.parent)
        with _timed("swap"):
            _launch_services(candidate, register=False)
            candidate.rename(destination)
            _sync(candidate.parent)
            _sync(destination.parent)
    health = _activate(destination, document["new"], journal.parent, lock)
    _finish(journal, document, destination)
    return {"status": "installed", "release": document["new"], "service": health}


def _key(release: dict | None) -> dict | None:
    return None if release is None else _identity(release)


def install(release: Path, disposition: str) -> dict:
    """Install a staged release, or leave the installation as it was and raise; the outcome carries `SECONDS`.

    The installed release is stopped first, so an install deferred by live work stages nothing. A release that does not
    become ready is rolled back, restoring the previous one. A journal left by an interrupted run is resolved first: an
    install of this release that already put it in place is completed, any other install rolled back, an uninstall
    completed. The clone of the release is verified as its build verified it: the components it built in full, the
    others by their records.
    """
    SECONDS.clear()
    with _timed("installer"):
        outcome = _install(release, disposition)
    return outcome | {"seconds": dict(SECONDS)}


def _install(release: Path, disposition: str) -> dict:
    staged = release / STAGED_BUNDLE
    new = json.loads((release / "receipt.json").read_bytes())
    built = json.loads((release / "build.json").read_bytes())["built"]
    destination = installation_path(new["bundle_id"])
    # The installed launcher has run before; the staged one's first run would wait for macOS to scan it.
    with _timed("paths"):
        control = Path(_service(destination if _installed(destination) else staged, "paths")["control"])
    journal = control / "installation.json"
    with _installation(control) as lock:
        if journal.exists():
            interrupted = json.loads(journal.read_bytes())
            _transaction_paths(interrupted, destination)
            if (
                interrupted["phase"] == "prepared" and _key(interrupted["new"]) == _identity(new)
                and _installed(destination) == _identity(new)
            ):
                return _advance(journal, interrupted, destination, lock)
            blocked = _resolve_interrupted(journal, destination, lock)
            if blocked is not None:
                return blocked
        old = _installed(destination)
        if (live := _live_sessions(staged, disposition)) is not None:
            return live
        if old is not None:
            if _requirement(destination) != _requirement(staged):
                raise ValueError("the release's designated requirement differs from the installed release's")
            _require_closed_gui(destination)
            with _timed("stop"):
                blocked = _stop(destination, disposition, lock)
            if blocked is not None:
                return blocked
        destination.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=STAGE_PREFIX, dir=destination.parent))
        document = {
            "schema": JOURNAL_SCHEMA, "phase": "prepared", "destination": str(destination),
            "stage": str(stage), "old": old, "new": new, "disposition": disposition, "built": built,
        }
        try:
            _record(journal, document)
        except BaseException:
            stage.rmdir()
            if old is not None:
                _activate(destination, old, control, lock)
            raise
        return _advance(journal, document, destination, lock, staged=staged)


def _advance(journal: Path, document: dict, destination: Path, lock: int, *, staged: Path | None = None) -> dict:
    """Carry a recorded install forward; roll it back if it fails, which restarts a stopped previous release."""
    try:
        return _replace(journal, document, destination, lock, staged=staged)
    except Exception as failure:
        raise _roll_back_failed_install(journal, document, destination, lock, failure) from failure


class InstallationFailed(RuntimeError):
    """A release did not install; the message says what is installed now."""


def _release_name(release: dict | None) -> str:
    return "no release" if release is None else f"build {release['source_commit'][:8]}"


def _roll_back_failed_install(
    journal: Path, document: dict, destination: Path, lock: int, failure: Exception,
) -> InstallationFailed:
    new, old = _release_name(document["new"]), _release_name(document["old"])
    try:
        outcome = _roll_back(journal, document, destination, lock)
    except Exception as error:
        return InstallationFailed(
            f"Studio {new} failed to install ({failure}), and restoring {old} failed ({error}). "
            f"The next install rolls back first, or run: recover {destination} --control {journal.parent} --rollback",
        )
    if outcome["status"] != "rolled_back":
        return InstallationFailed(
            f"Studio {new} failed to install ({failure}); restoring {old} waits on {outcome}. "
            "The next install rolls back first.",
        )
    return InstallationFailed(f"Studio {new} failed to install ({failure}); restored {old}.")


def _resolve_interrupted(journal: Path, destination: Path, lock: int) -> dict | None:
    """Return the installation to a settled state; a blocking stop outcome if it cannot yet."""
    document = json.loads(journal.read_bytes())
    _transaction_paths(document, destination)
    if document["phase"] == "complete":
        _finish(journal, document, destination)
        return None
    if document["phase"] == "uninstall":
        outcome = _remove_installation(journal, document, destination)
    else:
        outcome = _roll_back(journal, document, destination, lock)
    return None if outcome["status"] in ("uninstalled", "rolled_back") else outcome


def recover(control: Path, destination: Path, rollback: bool) -> dict:
    journal = control / "installation.json"
    with _installation(control) as lock:
        document = json.loads(journal.read_bytes())
        _transaction_paths(document, destination)
        if document["phase"] == "complete":
            _finish(journal, document, destination)
            return {"status": "cleanup_complete"}
        if document["phase"] == "uninstall":
            if rollback:
                raise ValueError("Recover the interrupted uninstall without --rollback.")
            return _remove_installation(journal, document, destination)
        if not rollback:
            return _replace(journal, document, destination, lock)
        return _roll_back(journal, document, destination, lock)


def _roll_back(journal: Path, document: dict, destination: Path, lock: int) -> dict:
    stage, candidate, previous = _transaction_paths(document, destination)
    old, new = _key(document["old"]), _key(document["new"])
    installed = _installed(destination)
    if installed not in (old, new, None):
        raise RuntimeError("cannot roll back an unexpected installed release")
    if installed == new:
        _require_closed_gui(destination)
        blocked = _stop(destination, document["disposition"], lock)
        if blocked is not None:
            return blocked
        _launch_services(destination, register=False)
        destination.rename(candidate)
        _sync(destination.parent)
        _sync(stage)
    if old is not None and installed != old:
        if _installed(previous) != old:
            raise RuntimeError("rollback release does not match the journal")
        _launch_services(previous, register=False)
        previous.rename(destination)
        _sync(destination.parent)
        _sync(stage)
    health = _activate(destination, document["old"], journal.parent, lock) if old is not None else None
    _finish(journal, document, destination)
    return {"status": "rolled_back", "service": health}


def _installed_release(app: Path) -> dict:
    """Identify an installed release by its manifest; removal must not depend on an intact seal."""
    data = (app / "Contents" / MANIFEST).read_bytes()
    manifest = json.loads(data)
    return {
        "bundle_id": manifest["bundle_id"], "source_commit": manifest["source_commit"],
        "manifest_sha256": hashlib.sha256(data).hexdigest(),
    }


def uninstall(destination: Path, disposition: str) -> dict:
    """Remove an installed release; a fixture also loses its state, which nothing reuses."""
    release = _installed_release(destination)
    control = Path(_service(destination, "paths")["control"])
    outcome = _uninstall(destination, release, control, disposition)
    if (
        outcome["status"] == "uninstalled" and release["bundle_id"].startswith(FIXTURE_PREFIX)
        and destination == installation_path(release["bundle_id"])
    ):
        _forget_fixture(destination.parent, release["bundle_id"])
        outcome["data"] = "removed"
    return outcome


def _forget_fixture(root: Path, bundle_id: str) -> None:
    library = Path.home() / "Library"
    for identifier in (bundle_id, background_identifier(bundle_id)):
        _forget_preferences(identifier)
        (library / "Preferences" / f"{identifier}.plist").unlink(missing_ok=True)
        for owned in (
            library / "WebKit" / identifier, library / "Caches" / identifier,
            library / "HTTPStorages" / identifier, library / "Saved Application State" / f"{identifier}.savedState",
        ):
            if owned.exists():
                shutil.rmtree(owned)
    _discard_stage(root)


def _forget_preferences(identifier: str) -> None:
    # cfprefsd caches a domain and would rewrite a plist deleted behind its back.
    subprocess.run(
        ["/usr/bin/defaults", "delete", identifier], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        timeout=COMMAND_GUARD,
    )


def _uninstall(destination: Path, release: dict, control: Path, disposition: str) -> dict:
    with _installation(control) as lock:
        if (control / "installation.json").exists():
            raise RuntimeError("recover the interrupted installation before uninstalling")
        if (live := _live_sessions(destination, disposition)) is not None:
            return live
        _require_closed_gui(destination)
        blocked = _stop(destination, disposition, lock)
        if blocked is not None:
            return blocked
        stage = Path(tempfile.mkdtemp(prefix=STAGE_PREFIX, dir=destination.parent))
        document = {
            "schema": JOURNAL_SCHEMA, "phase": "uninstall", "destination": str(destination),
            "stage": str(stage), "old": release, "new": None, "disposition": disposition,
        }
        try:
            _record(control / "installation.json", document)
        except OSError:
            if not (control / "installation.json").exists():
                stage.rmdir()
            raise
        return _remove_installation(control / "installation.json", document, destination)


def _remove_installation(journal: Path, document: dict, destination: Path) -> dict:
    stage, candidate, _ = _transaction_paths(document, destination)
    if destination.exists():
        if candidate.exists() or _installed_release(destination) != document["old"]:
            raise RuntimeError("uninstall journal does not match the installed release")
        _launch_services(destination, register=False)
        destination.rename(candidate)
        _sync(destination.parent)
        _sync(stage)
    elif candidate.exists() and _installed_release(candidate) != document["old"]:
        raise RuntimeError("staged uninstall bytes changed")
    _finish(journal, document, destination)
    return {"status": "uninstalled", "data": "preserved"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("install", "recover", "uninstall"):
        command = sub.add_parser(action)
        if action != "install":
            command.add_argument("destination", type=Path)
        if action == "recover":
            command.add_argument("--control", type=Path, required=True)
            command.add_argument("--rollback", action="store_true")
        else:
            command.add_argument("--jobs", choices=("defer", "checkpoint", "force"), default="defer")
        if action == "install":
            command.add_argument("--release", type=Path, required=True)
    args = parser.parse_args()
    if args.action != "install" and (args.destination.is_symlink() or args.destination.suffix != ".app"):
        parser.error("destination must be a real .app bundle path")
    with _saying_alive() as say:
        if args.action == "install":
            result = install(args.release.resolve(strict=True), args.jobs)
        elif args.action == "recover":
            result = recover(args.control.resolve(strict=True), args.destination.resolve(), args.rollback)
        else:
            result = uninstall(args.destination.resolve(), args.jobs)
        say(result)


@contextmanager
def _saying_alive() -> Iterator[Callable[[dict], None]]:
    """Print `{"seconds": n}` every `REPEAT` seconds for the block, which `follow` reads as this process being alive;
    the block prints its result, the last line, with the function it is given. Every wait in the installer ends, by a
    guard or by the silence of what it waits on, so the lines stop when this process stops."""
    said, ended = threading.Lock(), threading.Event()
    began = time.monotonic()

    def say(line: dict) -> None:
        with said:
            print(json.dumps(line), flush=True)

    def repeat() -> None:
        while not ended.wait(REPEAT):
            say({"seconds": round(time.monotonic() - began)})

    repeating = threading.Thread(target=repeat, daemon=True)
    repeating.start()
    try:
        yield say
    finally:
        ended.set()
        repeating.join()


if __name__ == "__main__":
    main()
