"""Feedbax's help catalogue against the declarations it describes."""

from feedbax.application.composition import load_application
from feedbax.help import catalogue_status


def test_every_feedbax_help_entry_names_a_loaded_declaration_port_or_parameter():
    _, stale = catalogue_status(load_application().bundle)["feedbax"]
    assert stale == []


def _checkout(root):
    import json

    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "__init__.py").write_text("")
    (root / "pkg" / "help.json").write_text(json.dumps({"pkg.Gain": {"help": "Old.", "params": {"k": "Gain."}}}))
    vocabulary = root / "web/src/components/activity/vocabulary.json"
    vocabulary.parent.mkdir(parents=True)
    vocabulary.write_text(json.dumps({"name": {"run": "Run", "stop": "Stop"}, "help": {}, "unit": {"second": "s"}}))
    return vocabulary


def test_applied_edits_reach_each_catalogue_and_leave_nothing_pending(tmp_path):
    import json

    import pytest

    from feedbax.help import HelpApplyError, apply_pending_help, save_pending_help

    checkout = tmp_path / "checkout"
    vocabulary = _checkout(checkout)
    pending = tmp_path / "home" / "help-pending.json"
    pending.parent.mkdir()
    save_pending_help(pending, "pkg.Gain/inputs/x", "  The  signal. ")
    save_pending_help(pending, "pkg.Gain/params/k", "")
    save_pending_help(pending, "stop", "Ends the run.")

    written = apply_pending_help(pending, [checkout])

    assert sorted(written) == sorted([checkout / "pkg" / "help.json", vocabulary])
    assert json.loads((checkout / "pkg" / "help.json").read_text()) == {
        "pkg.Gain": {"help": "Old.", "inputs": {"x": "The signal."}},
    }
    assert json.loads(vocabulary.read_text()) == {
        "name": {"run": "Run", "stop": "Stop"}, "help": {"stop": "Ends the run."}, "unit": {"second": "s"},
    }
    assert not pending.exists()

    save_pending_help(pending, "other.Gain", "Elsewhere.")
    before = (checkout / "pkg" / "help.json").read_text()
    with pytest.raises(HelpApplyError):
        apply_pending_help(pending, [checkout])
    assert pending.exists() and (checkout / "pkg" / "help.json").read_text() == before


def test_the_help_command_reads_the_backends_catalogue_and_applies_the_backends_pending_edits(
    tmp_path, backend_at, monkeypatch,
):
    """Caught: `stale` that exits 0 with stale entries, an unknown package taken for none, `apply` that writes where
    the backend runs instead of the client's checkout or applies edits of a Studio not started for editing help."""
    import json

    from feedbax.help import PENDING_VARIABLE, save_pending_help
    from tests.support.commands import command

    state = backend_at(tmp_path / "projects")
    assert command(state, "help", "stale", "--package", "feedbax")[0] == 0
    code, out, _ = command(state, "help", "missing", "--package", "feedbax", "--json")
    assert code == 0 and json.loads(out) == sorted(json.loads(out))
    code, _, err = command(state, "help", "stale", "--package", "absent")
    assert code == 2 and "absent" in err

    checkout = tmp_path / "client" / "checkout"
    vocabulary = _checkout(checkout)
    monkeypatch.delenv(PENDING_VARIABLE, raising=False)
    code, _, err = command(state, "help", "apply", "checkout", cwd=checkout.parent)
    assert code == 2 and "not started for editing help" in err

    pending = tmp_path / "home" / "help-pending.json"
    pending.parent.mkdir()
    monkeypatch.setenv(PENDING_VARIABLE, str(pending))
    save_pending_help(pending, "stop", "Ends the run.")
    code, out, _ = command(state, "help", "apply", "checkout", cwd=checkout.parent)
    assert code == 0 and out.split() == [str(vocabulary)]
    assert json.loads(vocabulary.read_text())["help"] == {"stop": "Ends the run."}
