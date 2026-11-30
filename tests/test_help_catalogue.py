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
