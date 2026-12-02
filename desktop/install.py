"""Install or recover a verified whole Studio release on macOS."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import stat
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from seal import (
    APP_NAME, BACKGROUND_APP, FIXTURE_PREFIX, LAUNCHER, allow_owner_write, background_identifier,
    MANIFEST, installation_path, json_bytes, sha256, verify,
)

JOURNAL_SCHEMA = "feedbax.desktop.install.v1"
STAGE_PREFIX = ".feedbax-replace-"
LSREGISTER = (
    "/System/Library/Frameworks/CoreServices.framework/Frameworks/"
    "LaunchServices.framework/Support/lsregister"
)


def _launch_services(app: Path, *, register: bool) -> None:
    if register:
        subprocess.run([LSREGISTER, "-f", str(app)], check=True, timeout=10)
        return

    helper = app / "Contents" / BACKGROUND_APP
    for path in ((helper, app) if helper.is_dir() else (app,)):
        result = subprocess.run(
            [LSREGISTER, "-u", str(path)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=10,
        )
        # A staged or moved bundle may have no entry for this exact path.
        absent = f"failed to scan {path}: -10814" in result.stdout.splitlines()
        if not (result.returncode == 1 and absent):
            result.check_returncode()


def _service(app: Path, *args: str, lock: int | None = None) -> dict:
    arguments = [str(app / "Contents" / LAUNCHER), "service", *args]
    if lock is not None:
        arguments.extend(("--installation-fd", str(lock)))
    output = subprocess.run(
        arguments, check=True, capture_output=True, text=True, timeout=55,
        pass_fds=(lock,) if lock is not None else (),
    )
    return json.loads(output.stdout)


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
    lock = os.open(control / "install.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield lock
    finally:
        os.close(lock)


def _stage_archive(archive: Path, expected: dict, directory: Path) -> Path:
    if archive.stat().st_size != expected["archive"]["bytes"] or sha256(archive) != expected["archive"]["sha256"]:
        raise ValueError("distribution archive does not match its receipt")
    with ZipFile(archive) as container:
        for item in container.infolist():
            path = PurePosixPath(item.filename)
            if path.is_absolute() or ".." in path.parts or path.parts[0] not in (APP_NAME, "__MACOSX"):
                raise ValueError(f"unexpected distribution archive member {item.filename!r}")
            if stat.S_ISLNK(item.external_attr >> 16):
                link = PurePosixPath(os.fsdecode(container.read(item)))
                if link.is_absolute():
                    raise ValueError(f"absolute link in distribution archive: {item.filename}")
                depth = len(path.parts) - 1
                for part in link.parts:
                    depth += -1 if part == ".." else 1
                    if depth < 1:
                        raise ValueError(f"escaping link in distribution archive: {item.filename}")
    subprocess.run(["/usr/bin/ditto", "-x", "-k", archive, directory], check=True, timeout=120)
    app = directory / APP_NAME
    if verify(app) != {name: value for name, value in expected.items() if name != "archive"}:
        raise ValueError("unpacked app does not match its sealed receipt")
    return app


def _stop(app: Path, disposition: str, lock: int) -> dict | None:
    status = _service(app, "health")["status"]
    if status not in ("ready", "unavailable"):
        raise RuntimeError(f"cannot establish safe Studio stop: {status}")
    outcome = _service(app, "stop", disposition, lock=lock)
    if outcome["status"] == "ready_to_stop":
        _require_no_bundle_host(app)
        _service(app, "unregister", lock=lock)
        return None
    return outcome


def _require_no_bundle_host(app: Path) -> None:
    manifest = json.loads((app / "Contents" / "Resources" / "release.json").read_bytes())
    python = (app / "Contents" / manifest["resources"]["python"]).resolve(strict=True)
    rows = subprocess.check_output(
        ["/bin/ps", "-axww", "-o", "command="], text=True, timeout=5,
    )
    for command in rows.splitlines():
        interpreter, separator, _ = command.partition(" -m feedbax.host --root ")
        interpreter = interpreter.removesuffix(" -I").removesuffix(" -B")
        if separator and Path(interpreter).resolve() == python:
            raise RuntimeError("The retiring Studio release still owns a Host. Stop that Host before continuing.")


def _activate(app: Path, receipt: dict, lock: int) -> dict:
    _launch_services(app, register=True)
    registration = _service(app, "register", lock=lock)["status"]
    if registration != "enabled":
        raise RuntimeError(f"Studio background service activation returned {registration}")
    health = _service(app, "health", "--wait", "20")
    if (
        health["status"] != "ready"
        or health["release"] != receipt["manifest_sha256"]
        or health["installed_path"] != str(app / "Contents")
        or health["runtime"]["source_commit"] != receipt["source_commit"]
    ):
        raise RuntimeError(f"the selected Studio release is not ready: {health}")
    return health


def gui_processes(app: Path) -> list[int]:
    """Return the process IDs of the Studio windows running from this app."""
    executable = str(app / "Contents" / LAUNCHER)
    rows = subprocess.check_output(
        ["/bin/ps", "-axww", "-o", "pid=,command="], text=True, timeout=5,
    )
    gui_commands = {executable, f"{executable} --activity"}
    return [
        int(pid) for pid, _, command in (row.strip().partition(" ") for row in rows.splitlines())
        if command.strip() in gui_commands
    ]


def _require_closed_gui(app: Path) -> None:
    if gui_processes(app):
        raise RuntimeError("Quit the installed Studio GUI before replacing or removing it")


def _same_line(old: dict, new: dict) -> bool:
    return old["bundle_id"] == new["bundle_id"] and old["signing"]["team"] == new["signing"]["team"]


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


def _replace(journal: Path, document: dict, destination: Path, lock: int, *, prepared: bool = False) -> dict:
    _, candidate, previous = _transaction_paths(document, destination)
    old, new = document["old"], document["new"]
    installed = old
    if not prepared:
        installed = verify(destination) if destination.exists() else None
    if installed != new:
        if installed != old and installed is not None:
            raise RuntimeError("the destination contains an unexpected signed release")
        if old is not None and installed == old:
            _require_closed_gui(destination)
            blocked = _stop(destination, document["disposition"], lock)
            if blocked is not None:
                return blocked
            _launch_services(destination, register=False)
            destination.rename(previous)
            _sync(destination.parent)
            _sync(previous.parent)
        if not prepared and (verify(candidate) != new or (old is not None and verify(previous) != old)):
            raise RuntimeError("staged or rollback bytes changed during installation")
        _launch_services(candidate, register=False)
        candidate.rename(destination)
        _sync(candidate.parent)
        _sync(destination.parent)
    health = _activate(destination, new, lock)
    _finish(journal, document, destination)
    return {"status": "installed", "release": new, "service": health}


def install(archive: Path, receipt_path: Path, disposition: str) -> dict:
    """Install a release, or leave the installation as it was and raise.

    A release that does not become ready is rolled back, restoring the previous one. A journal
    left by an interrupted run is resolved first: an install is rolled back, an uninstall completed.
    """
    expected = json.loads(receipt_path.read_bytes())
    destination = installation_path(expected["bundle_id"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=STAGE_PREFIX, dir=destination.parent))
    recorded = False
    try:
        candidate = _stage_archive(archive, expected, stage)
        new = {name: value for name, value in expected.items() if name != "archive"}
        control = Path(_service(candidate, "paths")["control"])
        journal = control / "installation.json"
        with _installation(control) as lock:
            if journal.exists():
                blocked = _resolve_interrupted(journal, destination, lock)
                if blocked is not None:
                    return blocked
            old = verify(destination) if destination.exists() else None
            if old is not None and (
                not _same_line(old, new) or _service(destination, "paths")["control"] != str(control)
            ):
                raise ValueError("replacement belongs to a different signing or installation identity")
            document = {
                "schema": JOURNAL_SCHEMA, "phase": "prepared", "destination": str(destination),
                "stage": str(stage), "old": old, "new": new, "disposition": disposition,
            }
            _record(journal, document)
            recorded = True
            try:
                outcome = _replace(journal, document, destination, lock, prepared=True)
            except BaseException as failure:
                if candidate.exists() and not (stage / "previous.app").exists():
                    _finish(journal, document, destination)
                    raise
                if not isinstance(failure, Exception):
                    raise
                raise _roll_back_failed_install(journal, document, destination, lock, failure) from failure
            if outcome["status"] == "deferred":
                _finish(journal, document, destination)
            return outcome
    finally:
        if not recorded and stage.exists():
            if (candidate := stage / APP_NAME).exists():
                _launch_services(candidate, register=False)
            _discard_stage(stage)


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
    old, new = document["old"], document["new"]
    installed = verify(destination) if destination.exists() else None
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
        if verify(previous) != old:
            raise RuntimeError("rollback release does not match the journal")
        _launch_services(previous, register=False)
        previous.rename(destination)
        _sync(destination.parent)
        _sync(stage)
    health = _activate(destination, old, lock) if old is not None else None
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
        timeout=10,
    )


def _uninstall(destination: Path, release: dict, control: Path, disposition: str) -> dict:
    with _installation(control) as lock:
        if (control / "installation.json").exists():
            raise RuntimeError("recover the interrupted installation before uninstalling")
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
            command.add_argument("--archive", type=Path, required=True)
            command.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "install":
        print(json.dumps(install(args.archive, args.receipt, args.jobs)))
        return
    if args.destination.is_symlink() or args.destination.suffix != ".app":
        parser.error("destination must be a real .app bundle path")
    destination = args.destination.resolve()
    if args.action == "recover":
        result = recover(args.control.resolve(strict=True), destination, args.rollback)
    else:
        result = uninstall(destination, args.jobs)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
