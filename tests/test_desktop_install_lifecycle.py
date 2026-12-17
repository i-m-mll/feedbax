"""Exercise installation recovery with exact paths and an isolated registration ledger."""

import fcntl
import importlib.util
from pathlib import Path
import json
import subprocess
import sys

import pytest
from tests.support.hang import HANG_SECONDS


PRODUCTION = "org.feedbax.studio"


class Service:
    """A fake launchd service of the installed release, judged as the launcher judges it.

    A release starts after `start_seconds[commit]` (0 by default), or never if it is in `crashing`, in
    which case each start writes to the service's stderr log and launchd relaunches it. A release's
    launcher is the current one, whose `stop` takes no deadline, unless its manifest states the deadline
    generation's service protocol: its `stop` then requires a `--wait` deadline.
    """

    def __init__(self, installer, destination, control, logs):
        self.installer, self.destination, self.control, self.logs = installer, destination, control, logs
        self.verified: list[tuple[str, ...]] = []
        self.state, self.registered = "unavailable", False
        self.start_seconds, self.crashing = {}, set()
        self.homeless: set[str] = set()
        """Releases whose Service starts and whose home backend cannot: their wait reports `backend_failed`."""
        self.starts = []
        self.live_work = False
        self.controls: dict[str, Path] = {}
        """A control directory other than the installation's that a release's launcher reports, by commit."""
        self.runpod = control.parent / "runpod-controller"
        """The home's RunPod controller, whose recorded sessions the release reads with no backend running."""

    def __call__(self, app, action, *args, lock=None, limit=None):
        if action == "paths":
            control = self.controls.get(_manifest(self.installer, app)["source_commit"], self.control)
            return {"control": str(control), "logs": str(self.logs)}
        if action == "live-sessions":
            from feedbax.orchestration.session import now_ms
            from feedbax.orchestration.venue_history import staged_answer

            return staged_answer(self.runpod, now_ms())
        assert app == self.destination
        assert self._installing(), f"`service {action}` ran while no installer held installing.lock"
        manifest = _manifest(self.installer, app)
        commit = manifest["source_commit"]
        if action == "register":
            assert lock is not None
            self.registered, self.state = True, "starting"
            self.starts.append(commit)
            return {"status": "enabled"}
        if action == "health":
            if self.state == "starting" and args[:1] == ("--wait",):
                assert limit > float(args[1])
                if commit in self.crashing:
                    with (self.logs / "studio.stderr.log").open("a") as log:
                        log.write(f"ImportError: {commit} cannot start\n")
                    return {"status": "unavailable"}
                if self.start_seconds.get(commit, 0) <= float(args[1]):
                    self.state = "ready"
                if self.state == "ready" and commit in self.homeless:
                    backend = self.logs / "home.log"
                    backend.write_text(f"RuntimeError: {commit} cannot import its runtime\n")
                    return {"status": "backend_failed", "log": str(backend)}
            if self.state == "ready":
                return {
                    "status": "ready", "release": importlib.import_module("seal").sha256(app / "Contents" / self.installer.MANIFEST),
                    "installed_path": str(self.destination / "Contents"),
                    "runtime": {"source_commit": commit},
                }
            return {"status": self.state}
        if action == "stop":
            waits = args[1:] != ()
            assert lock is not None and (limit is None) != waits, "only a deadline launcher's stop is limited"
            if waits != (manifest["service_protocol"] == self.installer.DEADLINE_PROTOCOL):
                raise self.installer.ServiceFailed(
                    f"`service stop {' '.join(args)}` exited with 1: Unknown Studio service operation",
                )
            if waits:
                assert args[1] == "--wait" and limit > float(args[2])
            if self.live_work and args[0] == "defer":
                return {"status": "deferred", "jobs": 1}
            self.state = "unavailable"
            return {"status": "ready_to_stop"}
        if action == "unregister":
            assert lock is not None and self.state != "ready"
            self.registered, self.state = False, "unavailable"
            return {"status": "not_registered"}
        pytest.fail(f"unexpected service action {action}")

    def _installing(self) -> bool:
        """Whether an installer holds `installing.lock`, which a client refused by a stopping Service waits on."""
        with open(self.control / "installing.lock", "rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            return False

    @property
    def summary(self):
        return {"state": self.state, "registered": self.registered}


READY = {"state": "ready", "registered": True}
CURRENT_PROTOCOL = json.loads((Path(__file__).resolve().parents[1] / "desktop" / "service_protocol.json").read_text())["service_protocol"]
PROTOCOLS = {"current": None, "deadline": 1}
"""The service protocol each launcher generation's release states; `None` is this build's."""
BUILT = ["feedbax", "venue", "release"]
ABSENT = {"state": "unavailable", "registered": False}


def _manifest(installer, app):
    return installer.json.loads((app / "Contents" / installer.MANIFEST).read_bytes())


def _bundle(installer, app, revision, bundle=PRODUCTION, schema=None, requirement="same", protocol=None):
    """Write a release whose manifest carries what the fake seal and signature report."""
    (app / "Contents" / "Resources").mkdir(parents=True)
    (app / "Contents" / installer.MANIFEST).write_bytes(installer.json_bytes({
        "schema": schema or importlib.import_module("seal").RELEASE_SCHEMA, "bundle_id": bundle, "source_commit": revision,
        "service_protocol": protocol or CURRENT_PROTOCOL, "requirement": requirement,
    }))
    source = app / "Contents" / "Resources" / "feedbax-project"
    source.mkdir(parents=True)
    source_file = source / "pyproject.toml"
    source_file.write_text("[project]\nname = 'fixture'\n")
    source_file.chmod(0o444)
    source.chmod(0o555)


@pytest.fixture
def installation(tmp_path, monkeypatch, request):
    desktop = Path(__file__).resolve().parents[1] / "desktop"
    monkeypatch.syspath_prepend(str(desktop))
    spec = importlib.util.spec_from_file_location("studio_install", desktop / "install.py")
    installer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(installer)
    monkeypatch.setenv("HOME", str(tmp_path))
    destination = installer.installation_path(getattr(request, "param", PRODUCTION))
    control = destination.parent / "state" if destination.parent.name != "Applications" else tmp_path / "control"
    control.mkdir(parents=True)
    logs = control.parent / "logs"
    logs.mkdir()
    unrelated = tmp_path / "Other.app"
    registrations = {unrelated}
    service = Service(installer, destination, control, logs)

    def launch_services(app, *, register):
        assert app.is_dir()
        if register:
            assert app == destination
            registrations.add(app)
        else:
            registrations.discard(app)

    def verify(app, built=installer.COMPONENTS):
        service.verified.append(tuple(built))
        manifest = _manifest(installer, app)
        if manifest["schema"] != importlib.import_module("seal").RELEASE_SCHEMA:
            raise ValueError("unsupported desktop release manifest")
        return {
            "bundle_id": manifest["bundle_id"], "source_commit": manifest["source_commit"],
            "manifest_sha256": importlib.import_module("seal").sha256(app / "Contents" / installer.MANIFEST),
        }

    bundle_hosts = installer._bundle_hosts
    monkeypatch.setattr(installer, "_launch_services", launch_services)
    monkeypatch.setattr(installer, "_service", service)
    monkeypatch.setattr(installer, "_requirement", lambda app: _manifest(installer, app)["requirement"])
    monkeypatch.setattr(installer, "_require_closed_gui", lambda app: None)
    monkeypatch.setattr(installer, "_bundle_hosts", lambda app: {})
    monkeypatch.setattr(installer, "verify", verify)
    monkeypatch.setattr(installer, "_forget_preferences", lambda identifier: None)
    return installer, destination, control, unrelated, registrations, service, bundle_hosts


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("status", [-10814, -54])
def test_cleanup_accepts_only_an_absent_exact_registration(tmp_path, monkeypatch, nested, status):
    desktop = Path(__file__).resolve().parents[1] / "desktop"
    monkeypatch.syspath_prepend(str(desktop))
    spec = importlib.util.spec_from_file_location("studio_registration_cleanup", desktop / "install.py")
    installer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(installer)
    app = tmp_path / installer.APP_NAME
    helper = app / "Contents" / installer.BACKGROUND_APP
    helper.mkdir(parents=True)
    missing = helper if nested else app
    calls = []

    def unregister(command, **kwargs):
        calls.append(command[-1])
        if command[-1] == str(missing):
            return subprocess.CompletedProcess(
                command, 1, stdout=f"failed to scan {missing}: {status}\n from spotlight",
            )
        return subprocess.CompletedProcess(command, 0, stdout="")

    monkeypatch.setattr(installer.subprocess, "run", unregister)
    if status == -10814:
        installer._launch_services(app, register=False)
    else:
        with pytest.raises(subprocess.CalledProcessError):
            installer._launch_services(app, register=False)
    expected = [str(helper)] if nested and status != -10814 else [str(helper), str(app)]
    assert calls == expected


def _release(installer, releases, revision, bundle=PRODUCTION, requirement="same", protocol=None):
    """A staged release: its bundle under a name Launch Services ignores, and the receipt its build verified."""
    release = releases / revision
    staged = release / installer.STAGED_BUNDLE
    _bundle(installer, staged, revision, bundle, requirement=requirement, protocol=protocol)
    (release / "receipt.json").write_bytes(installer.json_bytes(installer.verify(staged)))
    (release / "build.json").write_bytes(installer.json_bytes({"built": BUILT}))
    return release


def _settled(installer, app, control):
    return not (control / "installation.json").exists() and not list(app.parent.glob(installer.STAGE_PREFIX + "*"))


def test_install_replacement_and_uninstall_only_touch_owned_registrations(installation, tmp_path, monkeypatch):
    installer, app, control, unrelated, registrations, service, _ = installation
    releases = tmp_path / "releases"
    for revision in ("first", "second"):
        release = _release(installer, releases, revision)
        service.verified.clear()
        assert installer.install(release, "checkpoint")["status"] == "installed"
        assert service.verified == [tuple(BUILT)], "the clone is verified as its build was"
        assert registrations == {app, unrelated}
        assert service.summary == READY
        assert not (control / "installation.json").exists()

    def broken_seal(_app):
        raise ValueError("sealed payload does not match the release inventory")

    monkeypatch.setattr(installer, "verify", broken_seal)
    assert installer.uninstall(app, "checkpoint") == {"status": "uninstalled", "data": "preserved"}
    assert service.summary == ABSENT
    assert registrations == {unrelated}
    assert not app.exists() and control.is_dir()


def test_replacement_refused_by_an_open_studio_can_be_retried(installation, tmp_path, monkeypatch):
    installer, app, control, unrelated, registrations, service, _ = installation
    releases = tmp_path / "releases"
    installer.install(_release(installer, releases, "first"), "defer")
    second = _release(installer, releases, "second")

    def open_studio(_app):
        raise RuntimeError("Quit the installed Studio GUI before replacing or removing it")

    with monkeypatch.context() as injected:
        injected.setattr(installer, "_require_closed_gui", open_studio)
        with pytest.raises(RuntimeError, match="Quit the installed Studio"):
            installer.install(second, "defer")
    assert installer.verify(app)["source_commit"] == "first"
    assert installer.install(second, "defer")["status"] == "installed"
    assert installer.verify(app)["source_commit"] == "second"
    assert registrations == {app, unrelated}
    assert _settled(installer, app, control)


@pytest.mark.parametrize("retiring", ["ready", "starting"])
@pytest.mark.parametrize("launcher", ["current", "deadline"])
def test_a_release_that_becomes_ready_late_installs(installation, tmp_path, launcher, retiring):
    """The new release starts after 41 s, as a freshly unpacked one did; the retiring one may itself be starting."""
    installer, app, control, unrelated, registrations, service, _ = installation
    releases = tmp_path / "releases"
    installer.install(_release(installer, releases, "first", protocol=PROTOCOLS[launcher]), "defer")
    service.state = retiring
    service.start_seconds["second"] = 41
    assert installer.install(_release(installer, releases, "second"), "defer")["status"] == "installed"
    assert installer.verify(app)["source_commit"] == "second"
    assert service.summary == READY
    assert registrations == {app, unrelated}
    assert _settled(installer, app, control)


@pytest.mark.parametrize("launcher", ["current", "deadline"])
@pytest.mark.parametrize("previous", [True, False])
def test_a_release_that_fails_to_start_leaves_the_previous_installation(installation, tmp_path, previous, launcher):
    """The failed release is still being relaunched when it is rolled back."""
    installer, app, control, unrelated, registrations, service, _ = installation
    releases = tmp_path / "releases"
    if previous:
        service.start_seconds["first"] = 41
        installer.install(_release(installer, releases, "first", protocol=PROTOCOLS[launcher]), "defer")
    service.crashing.add("broken")
    with pytest.raises(installer.InstallationFailed, match="ImportError: broken cannot start"):
        installer.install(_release(installer, releases, "broken"), "defer")
    if previous:
        assert installer.verify(app)["source_commit"] == "first"
        assert service.summary == READY
        assert registrations == {app, unrelated}
    else:
        assert not app.exists() and service.summary == ABSENT
        assert registrations == {unrelated}
    assert _settled(installer, app, control)
    assert installer.install(_release(installer, releases, "fixed"), "defer")["status"] == "installed"
    assert installer.verify(app)["source_commit"] == "fixed"


def test_a_release_whose_home_backend_fails_is_rolled_back_with_the_backends_log(installation, tmp_path):
    installer, app, control, unrelated, registrations, service, _ = installation
    releases = tmp_path / "releases"
    installer.install(_release(installer, releases, "first"), "defer")
    service.homeless.add("broken")
    with pytest.raises(installer.InstallationFailed, match="RuntimeError: broken cannot import its runtime"):
        installer.install(_release(installer, releases, "broken"), "defer")
    assert installer.verify(app)["source_commit"] == "first"
    assert service.summary == READY
    assert _settled(installer, app, control)


def test_an_interrupted_install_does_not_block_the_next(installation, tmp_path, monkeypatch):
    installer, app, control, unrelated, registrations, service, _ = installation
    releases = tmp_path / "releases"
    installer.install(_release(installer, releases, "first"), "defer")

    def interrupted(*_args):
        raise KeyboardInterrupt

    with monkeypatch.context() as injected:
        injected.setattr(installer, "_activate", interrupted)
        with pytest.raises(KeyboardInterrupt):
            installer.install(_release(installer, releases, "second"), "defer")
    assert (control / "installation.json").exists()
    assert installer.install(_release(installer, releases, "third"), "defer")["status"] == "installed"
    assert installer.verify(app)["source_commit"] == "third"
    assert service.summary == READY
    assert registrations == {app, unrelated}
    assert _settled(installer, app, control)


def test_an_interrupted_install_of_the_same_release_is_completed(installation, tmp_path, monkeypatch):
    installer, app, control, unrelated, registrations, service, _ = installation
    releases = tmp_path / "releases"
    installer.install(_release(installer, releases, "first"), "defer")

    def interrupted(*_args):
        raise KeyboardInterrupt

    with monkeypatch.context() as injected:
        injected.setattr(installer, "_activate", interrupted)
        with pytest.raises(KeyboardInterrupt):
            installer.install(_release(installer, releases, "second"), "defer")
    assert installer.install(releases / "second", "defer")["status"] == "installed"
    assert service.starts == ["first", "second"]
    assert installer.verify(app)["source_commit"] == "second"
    assert service.summary == READY
    assert registrations == {app, unrelated}
    assert _settled(installer, app, control)


def test_failed_uninstall_registration_is_recoverable(installation, tmp_path, monkeypatch):
    installer, app, control, unrelated, registrations, service, _ = installation
    releases = tmp_path / "releases"
    installer.install(_release(installer, releases, "first"), "defer")
    update = installer._launch_services

    def fail_after_move(path, *, register):
        if path.parent.name.startswith(installer.STAGE_PREFIX):
            registrations.add(path)
            raise OSError("transient LaunchServices failure")
        update(path, register=register)

    with monkeypatch.context() as injected:
        injected.setattr(installer, "_launch_services", fail_after_move)
        with pytest.raises(OSError, match="transient LaunchServices failure"):
            installer.uninstall(app, "checkpoint")
    assert registrations - {unrelated}
    assert not app.exists() and (control / "installation.json").exists()
    assert installer.recover(control, app, rollback=False)["status"] == "uninstalled"
    assert registrations == {unrelated}
    assert service.summary == ABSENT
    assert not (control / "installation.json").exists()


@pytest.mark.real_process("A real Python process stands for the retiring Host, which must exit once its release acknowledges the stop.")
@pytest.mark.skipif(sys.platform != "darwin", reason="kqueue process events")
@pytest.mark.parametrize("exits", [True, False])
@pytest.mark.parametrize("python_flags", ["", " -B", " -B -I"])
def test_a_retiring_host_must_exit_after_its_release_acknowledges_the_stop(
    installation, tmp_path, monkeypatch, python_flags, exits,
):
    installer, app, control, unrelated, registrations, service, bundle_hosts = installation
    releases = tmp_path / "releases"
    installer.install(_release(installer, releases, "first"), "defer")

    python = app / "Contents" / "Resources" / "Python Runtime" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.touch()
    (app / "Contents" / installer.MANIFEST).write_bytes(installer.json_bytes(
        _manifest(installer, app) | {"resources": {"python": "Resources/Python Runtime/bin/python"}},
    ))
    host = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
    other = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)

    def listing(*_args, **_kwargs):
        if exits:
            host.stdin.close()
        return (
            f"{other.pid} /other/python -m feedbax.host --root /other/host\n"
            f"{host.pid} {python}{python_flags} -m feedbax.host --root /old/host root\n"
        )

    monkeypatch.setattr(installer, "_bundle_hosts", bundle_hosts)
    monkeypatch.setattr(installer.subprocess, "check_output", listing)
    if not exits:
        monkeypatch.setattr(installer, "HOST_EXIT_GUARD", 0.05)
    try:
        if exits:
            assert installer.uninstall(app, "force")["status"] == "uninstalled"
            assert registrations == {unrelated}
        else:
            with pytest.raises(RuntimeError, match=f"pid {host.pid} at /old/host root"):
                installer.uninstall(app, "force")
            assert app.exists() and registrations == {app, unrelated}
        assert not (control / "installation.json").exists()
    finally:
        for process in (host, other):
            process.kill()
            process.wait(HANG_SECONDS)


def test_a_failing_service_command_reports_its_stderr(tmp_path, monkeypatch):
    desktop = Path(__file__).resolve().parents[1] / "desktop"
    monkeypatch.syspath_prepend(str(desktop))
    spec = importlib.util.spec_from_file_location("studio_service_failure", desktop / "install.py")
    installer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(installer)
    app = tmp_path / installer.APP_NAME
    launcher = app / "Contents" / installer.LAUNCHER
    launcher.parent.mkdir(parents=True)
    launcher.write_text("#!/bin/sh\necho 'Studio retire-host failed: the Host refused' >&2\nexit 1\n")
    launcher.chmod(0o755)
    with pytest.raises(installer.ServiceFailed, match="the Host refused"):
        installer._service(app, "stop", "defer")


@pytest.mark.parametrize("installation", [PRODUCTION + ".fixture.qa-one"], indirect=True)
def test_fixture_lives_and_ends_in_its_own_folder(installation, tmp_path):
    installer, app, control, unrelated, registrations, service, _ = installation
    bundle = PRODUCTION + ".fixture.qa-one"
    assert app == tmp_path / ".feedbax-fixtures" / "qa-one" / installer.APP_NAME
    release = _release(installer, tmp_path / "releases", "first", bundle)
    assert installer.install(release, "defer")["status"] == "installed"
    assert registrations == {app, unrelated} and not (tmp_path / "Applications").exists()
    library = tmp_path / "Library"
    owned = [
        library / "WebKit" / bundle, library / "Saved Application State" / f"{bundle}.savedState",
        library / "Caches" / f"{bundle}.background-activity",
    ]
    for path in owned:
        path.mkdir(parents=True)
    other = library / "WebKit" / PRODUCTION
    other.mkdir()
    assert installer.uninstall(app, "force") == {"status": "uninstalled", "data": "removed"}
    assert registrations == {unrelated}
    assert not app.parent.exists() and not any(path.exists() for path in owned) and other.is_dir()


def test_an_install_deferred_by_live_work_stages_nothing(installation, tmp_path):
    installer, app, control, unrelated, registrations, service, _ = installation
    releases = tmp_path / "releases"
    installer.install(_release(installer, releases, "first"), "defer")
    service.live_work = True
    assert installer.install(_release(installer, releases, "second"), "defer")["status"] == "deferred"
    assert sorted(path.name for path in app.parent.iterdir()) == [installer.APP_NAME]
    assert installer.verify(app)["source_commit"] == "first"
    assert service.summary == READY and registrations == {app, unrelated}
    assert _settled(installer, app, control)
    service.live_work = False
    assert installer.install(releases / "second", "defer")["status"] == "installed"
    assert installer.verify(app)["source_commit"] == "second"


@pytest.mark.parametrize("jobs", ["defer", "checkpoint", "force"])
def test_an_install_or_uninstall_waits_for_a_recorded_remote_session_whatever_its_jobs_say(installation, tmp_path, jobs):
    """Caught: a release replaced, or removed, under a remote session the home records, because the stop was asked to
    checkpoint or force this Mac's jobs or no home backend was running to answer for the session."""
    from tests.support.desktop_idle_remote import Controller

    installer, app, control, unrelated, registrations, service, _ = installation
    releases = tmp_path / "releases"
    installer.install(_release(installer, releases, "first"), "defer")
    session = Controller(service.runpod).record("open")
    refused = {"status": "deferred", "disposition": jobs, "jobs": {"remote": [str(session)]}}
    assert installer.install(_release(installer, releases, "second"), jobs).items() >= refused.items()
    assert installer.uninstall(app, jobs) == refused
    assert installer.verify(app)["source_commit"] == "first" and service.summary == READY
    assert sorted(path.name for path in app.parent.iterdir()) == [installer.APP_NAME]


def test_an_install_goes_on_past_a_recorded_session_whose_authorized_end_has_passed(installation, tmp_path):
    """Caught: a keep-open session whose machine its venue removed at its end stayed `open` in the records, so no
    release could be installed, though the owner ran no remote session; and a session before its end stopped
    deferring the install."""
    from tests.support.desktop_idle_remote import Controller

    installer, app, control, unrelated, registrations, service, _ = installation
    releases = tmp_path / "releases"
    installer.install(_release(installer, releases, "first"), "defer")
    controller = Controller(service.runpod)
    running = controller.record("open", ends_in_ms=3_600_000)
    controller.record("open", ends_in_ms=-1)
    refused = {"status": "deferred", "jobs": {"remote": [str(running)]}}
    second = _release(installer, releases, "second")
    assert installer.install(second, "defer").items() >= refused.items()
    controller.close(running)
    installer.install(second, "defer")
    assert installer.verify(app)["source_commit"] == "second"


@pytest.mark.parametrize("version", [1, 2])
def test_an_install_over_records_of_an_earlier_release_is_deferred_by_their_live_session_and_writes_nothing(
    installation, tmp_path, version,
):
    """Caught: the staged release could not read the machine records the installed one wrote, so an install went on
    under a live remote session, or it upgraded them in place beside the running Service."""
    from tests.support.desktop_idle_remote import Controller
    from tests.support.held import as_release

    installer, app, control, unrelated, registrations, service, _ = installation
    releases = tmp_path / "releases"
    installer.install(_release(installer, releases, "first"), "defer")
    session = Controller(service.runpod).record("open")
    database = service.runpod / "sessions.sqlite3"
    as_release(database, version)
    recorded = database.read_bytes()
    assert installer.install(_release(installer, releases, "second"), "defer")["jobs"] == {"remote": [str(session)]}
    assert database.read_bytes() == recorded
    assert installer.verify(app)["source_commit"] == "first" and service.summary == READY


def test_an_install_over_records_of_a_later_release_is_refused(installation, tmp_path):
    """Caught: a release older than the machine records guessed at them and went on with the install."""
    import sqlite3

    from feedbax.orchestration.session import RECORDS_VERSION
    from tests.support.desktop_idle_remote import Controller

    installer, app, control, unrelated, registrations, service, _ = installation
    releases = tmp_path / "releases"
    installer.install(_release(installer, releases, "first"), "defer")
    Controller(service.runpod)
    with sqlite3.connect(service.runpod / "sessions.sqlite3") as db:
        db.execute(f"PRAGMA user_version={RECORDS_VERSION + 1}")
    assert installer.install(_release(installer, releases, "second"), "defer").items() >= {
        "status": "refused", "code": "records_newer", "records": RECORDS_VERSION + 1, "release": RECORDS_VERSION,
    }.items()
    assert installer.verify(app)["source_commit"] == "first" and service.summary == READY


def test_a_release_with_another_designated_requirement_is_refused_before_the_stop(installation, tmp_path):
    installer, app, control, unrelated, registrations, service, _ = installation
    releases = tmp_path / "releases"
    installer.install(_release(installer, releases, "first"), "defer")
    with pytest.raises(ValueError, match="designated requirement"):
        installer.install(_release(installer, releases, "second", requirement="other"), "defer")
    assert installer.verify(app)["source_commit"] == "first"
    assert service.summary == READY and service.starts == ["first"]
    assert _settled(installer, app, control)


def test_a_staged_release_that_fails_verification_restarts_the_stopped_release(installation, tmp_path):
    installer, app, control, unrelated, registrations, service, _ = installation
    releases = tmp_path / "releases"
    installer.install(_release(installer, releases, "first"), "defer")
    second = _release(installer, releases, "second")
    altered = installer.json.loads((second / "receipt.json").read_bytes()) | {"manifest_sha256": "0" * 64}
    (second / "receipt.json").write_bytes(installer.json_bytes(altered))
    with pytest.raises(installer.InstallationFailed, match="does not match its receipt"):
        installer.install(second, "defer")
    assert installer.verify(app)["source_commit"] == "first"
    assert service.summary == READY and registrations == {app, unrelated}
    assert _settled(installer, app, control)


def test_a_release_that_keeps_its_state_elsewhere_is_rolled_back_before_it_registers(installation, tmp_path):
    installer, app, control, unrelated, registrations, service, _ = installation
    releases = tmp_path / "releases"
    installer.install(_release(installer, releases, "first"), "defer")
    service.controls["second"] = tmp_path / "elsewhere"
    with pytest.raises(installer.InstallationFailed, match="restored build first"):
        installer.install(_release(installer, releases, "second"), "defer")
    assert "second" not in service.starts
    assert installer.verify(app)["source_commit"] == "first"
    assert service.summary == READY and registrations == {app, unrelated}
    assert _settled(installer, app, control)


def test_a_release_installs_over_one_of_the_earlier_schema(installation, tmp_path):
    """The installed release is identified by its manifest, never by verifying it with this release's verifier."""
    installer, app, control, unrelated, registrations, service, _ = installation
    releases = tmp_path / "releases"
    _bundle(installer, app, "earlier", schema="feedbax.desktop.release.v1")
    registrations.add(app)
    service.registered, service.state = True, "ready"
    service.crashing.add("broken")
    with pytest.raises(installer.InstallationFailed, match="restored build earlier"):
        installer.install(_release(installer, releases, "broken"), "defer")
    assert _manifest(installer, app)["source_commit"] == "earlier" and service.summary == READY
    assert installer.install(_release(installer, releases, "second"), "defer")["status"] == "installed"
    assert installer.verify(app)["source_commit"] == "second"
    assert service.summary == READY and registrations == {app, unrelated}
    assert _settled(installer, app, control)


@pytest.mark.real_process(
    "A real process prints a line of life every 0.1 s for four times the silence bound before its result, and another"
    " prints nothing: the reader must really wait on the pipe."
)
def test_a_process_followed_by_its_lines_is_given_up_only_when_it_is_silent(installation, monkeypatch):
    """Mistake: a stop or an install that works longer than a limit is cut off though it says it is alive; or one
    that has stopped saying anything is waited on for ever."""
    installer = installation[0]
    monkeypatch.setattr(installer, "SILENCE", 0.5)
    alive = (
        "import json, time\n"
        "for n in range(20):\n"
        "    print(json.dumps({'seconds': n}), flush=True); time.sleep(0.1)\n"  # real clock: alive, past the bound
        "print(json.dumps({'status': 'ready_to_stop'}))\n"
    )
    assert installer.follow([sys.executable, "-c", alive]) == {"status": "ready_to_stop"}
    with pytest.raises(installer.Silent):
        installer.follow([sys.executable, "-c", "import time; time.sleep(30)"])  # real clock: silent past the bound
