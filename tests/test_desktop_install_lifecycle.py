"""Exercise installation recovery with exact paths and an isolated registration ledger."""

import importlib.util
from pathlib import Path
import subprocess

import pytest


PRODUCTION = "org.feedbax.studio"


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
    unrelated = tmp_path / "Other.app"
    registrations = {unrelated}
    service = {"running": False, "registered": False}
    crashing = set()

    def launch_services(app, *, register):
        assert app.is_dir()
        if register:
            assert app == destination
            registrations.add(app)
        else:
            registrations.discard(app)

    def command(app, action, *_args, lock=None):
        if action == "paths":
            return {"control": str(control)}
        assert app == destination
        if action == "register":
            service.update(running=verify(app)["source_commit"] not in crashing, registered=True)
            return {"status": "enabled"}
        if action == "stop":
            assert lock is not None
            service["running"] = False
            return {"status": "ready_to_stop"}
        if action == "unregister":
            assert not service["running"]
            service["registered"] = False
            return {"status": "not_registered"}
        if action == "health":
            current = verify(app)
            return {
                "status": "ready" if service["running"] else "unavailable",
                "release": current["manifest_sha256"],
                "installed_path": str(destination / "Contents"),
                "runtime": {"source_commit": current["source_commit"]},
            }
        pytest.fail(f"unexpected service action {action}")

    def stage(_archive, expected, directory):
        app = directory / installer.APP_NAME
        app.mkdir()
        (app / "verify.json").write_bytes(installer.json_bytes({
            key: value for key, value in expected.items() if key != "archive"
        }))
        source = app / "Contents" / "Resources" / "runpod" / "source"
        source.mkdir(parents=True)
        source_file = source / "pyproject.toml"
        source_file.write_text("[project]\nname = 'fixture'\n")
        source_file.chmod(0o444)
        source.chmod(0o555)
        registrations.add(app)
        return app

    def verify(app):
        return installer.json.loads((app / "verify.json").read_bytes())

    process_guard = installer._require_no_bundle_host
    monkeypatch.setattr(installer, "_launch_services", launch_services)
    monkeypatch.setattr(installer, "_service", command)
    monkeypatch.setattr(installer, "_stage_archive", stage)
    monkeypatch.setattr(installer, "_require_closed_gui", lambda app: None)
    monkeypatch.setattr(installer, "_require_no_bundle_host", lambda app: None)
    monkeypatch.setattr(installer, "verify", verify)
    monkeypatch.setattr(installer, "_installed_release", verify)
    monkeypatch.setattr(installer, "_forget_preferences", lambda identifier: None)
    installer.crashing = crashing
    return installer, destination, control, unrelated, registrations, service, process_guard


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


def test_install_replacement_and_uninstall_only_touch_owned_registrations(installation, tmp_path, monkeypatch):
    installer, app, control, unrelated, registrations, service, _ = installation
    receipt = tmp_path / "receipt.json"
    for revision in ("first", "second"):
        receipt.write_bytes(installer.json_bytes({
            "bundle_id": PRODUCTION, "signing": {"team": "same"}, "archive": {},
            "manifest_sha256": revision, "source_commit": revision,
        }))
        assert installer.install(receipt, receipt, "checkpoint")["status"] == "installed"
        assert registrations == {app, unrelated}
        assert service == {"running": True, "registered": True}
        assert not (control / "installation.json").exists()
    service["running"] = False

    def broken_seal(_app):
        raise ValueError("sealed payload does not match the release inventory")

    monkeypatch.setattr(installer, "verify", broken_seal)
    assert installer.uninstall(app, "checkpoint") == {"status": "uninstalled", "data": "preserved"}
    assert service == {"running": False, "registered": False}
    assert registrations == {unrelated}
    assert not app.exists() and control.is_dir()


def test_replacement_refused_by_an_open_studio_can_be_retried(installation, tmp_path, monkeypatch):
    installer, app, control, unrelated, registrations, service, _ = installation
    receipt = tmp_path / "receipt.json"

    def release(revision):
        receipt.write_bytes(installer.json_bytes({
            "bundle_id": PRODUCTION, "signing": {"team": "same"}, "archive": {},
            "manifest_sha256": revision, "source_commit": revision,
        }))

    release("first")
    installer.install(receipt, receipt, "defer")
    release("second")

    def open_studio(_app):
        raise RuntimeError("Quit the installed Studio GUI before replacing or removing it")

    with monkeypatch.context() as injected:
        injected.setattr(installer, "_require_closed_gui", open_studio)
        with pytest.raises(RuntimeError, match="Quit the installed Studio"):
            installer.install(receipt, receipt, "defer")
    assert installer.verify(app)["source_commit"] == "first"
    assert installer.install(receipt, receipt, "defer")["status"] == "installed"
    assert installer.verify(app)["source_commit"] == "second"
    assert registrations == {app, unrelated}
    assert not list(app.parent.glob(installer.STAGE_PREFIX + "*"))


def _release(installer, receipt, revision):
    receipt.write_bytes(installer.json_bytes({
        "bundle_id": PRODUCTION, "signing": {"team": "same"}, "archive": {},
        "manifest_sha256": revision, "source_commit": revision,
    }))
    return receipt


@pytest.mark.parametrize("previous", [True, False])
def test_a_release_that_does_not_start_leaves_the_previous_installation(installation, tmp_path, previous):
    installer, app, control, unrelated, registrations, service, _ = installation
    receipt = tmp_path / "receipt.json"
    if previous:
        installer.install(_release(installer, receipt, "first"), receipt, "defer")
    installer.crashing.add("broken")
    with pytest.raises(installer.InstallationFailed, match="broken"):
        installer.install(_release(installer, receipt, "broken"), receipt, "defer")
    if previous:
        assert installer.verify(app)["source_commit"] == "first"
        assert service == {"running": True, "registered": True}
        assert registrations == {app, unrelated}
    else:
        assert not app.exists() and service == {"running": False, "registered": False}
        assert registrations == {unrelated}
    assert not (control / "installation.json").exists()
    assert not list(app.parent.glob(installer.STAGE_PREFIX + "*"))
    assert installer.install(_release(installer, receipt, "fixed"), receipt, "defer")["status"] == "installed"
    assert installer.verify(app)["source_commit"] == "fixed"


def test_an_interrupted_install_does_not_block_the_next(installation, tmp_path, monkeypatch):
    installer, app, control, unrelated, registrations, service, _ = installation
    receipt = tmp_path / "receipt.json"
    installer.install(_release(installer, receipt, "first"), receipt, "defer")

    def interrupted(*_args):
        raise KeyboardInterrupt

    with monkeypatch.context() as injected:
        injected.setattr(installer, "_activate", interrupted)
        with pytest.raises(KeyboardInterrupt):
            installer.install(_release(installer, receipt, "second"), receipt, "defer")
    assert (control / "installation.json").exists()
    assert installer.install(_release(installer, receipt, "third"), receipt, "defer")["status"] == "installed"
    assert installer.verify(app)["source_commit"] == "third"
    assert service == {"running": True, "registered": True}
    assert registrations == {app, unrelated}
    assert not (control / "installation.json").exists()
    assert not list(app.parent.glob(installer.STAGE_PREFIX + "*"))


def test_failed_uninstall_registration_is_recoverable(installation, tmp_path, monkeypatch):
    installer, app, control, unrelated, registrations, service, _ = installation
    receipt = tmp_path / "receipt.json"
    receipt.write_bytes(installer.json_bytes({
        "bundle_id": PRODUCTION, "signing": {"team": "same"}, "archive": {},
        "manifest_sha256": "first", "source_commit": "first",
    }))
    installer.install(receipt, receipt, "defer")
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
    assert service == {"running": False, "registered": False}
    assert not (control / "installation.json").exists()


@pytest.mark.parametrize("python_flags", ["", " -B", " -B -I"])
def test_old_launcher_acknowledgement_cannot_hide_a_live_bundle_host(
    installation, tmp_path, monkeypatch, python_flags,
):
    installer, app, control, unrelated, registrations, _, process_guard = installation
    receipt = tmp_path / "receipt.json"
    receipt.write_bytes(installer.json_bytes({
        "bundle_id": PRODUCTION, "signing": {"team": "same"}, "archive": {},
        "manifest_sha256": "first", "source_commit": "first",
    }))
    installer.install(receipt, receipt, "defer")

    python = app / "Contents" / "Resources" / "Python Runtime" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.touch()
    (app / "Contents" / "Resources" / "release.json").write_bytes(installer.json_bytes({
        "resources": {"python": "Resources/Python Runtime/bin/python"},
    }))
    monkeypatch.setattr(installer, "_require_no_bundle_host", process_guard)
    monkeypatch.setattr(installer.subprocess, "check_output", lambda *_args, **_kwargs: (
        f"/other/python -m feedbax.host --root /other/host\n"
        f"{python}{python_flags} -m feedbax.host --root /old/host\n"
    ))
    with pytest.raises(RuntimeError, match="still owns a Host"):
        installer.uninstall(app, "force")
    assert app.exists() and registrations == {app, unrelated}
    assert not (control / "installation.json").exists()


@pytest.mark.parametrize("installation", [PRODUCTION + ".fixture.qa-one"], indirect=True)
def test_fixture_lives_and_ends_in_its_own_folder(installation, tmp_path):
    installer, app, control, unrelated, registrations, service, _ = installation
    bundle = PRODUCTION + ".fixture.qa-one"
    assert app == tmp_path / ".feedbax-fixtures" / "qa-one" / installer.APP_NAME
    receipt = tmp_path / "receipt.json"
    receipt.write_bytes(installer.json_bytes({
        "bundle_id": bundle, "signing": {"team": "same"}, "archive": {},
        "manifest_sha256": "first", "source_commit": "first",
    }))
    assert installer.install(receipt, receipt, "defer")["status"] == "installed"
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
    service["running"] = False
    assert installer.uninstall(app, "force") == {"status": "uninstalled", "data": "removed"}
    assert registrations == {unrelated}
    assert not app.parent.exists() and not any(path.exists() for path in owned) and other.is_dir()
