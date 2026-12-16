"""The service keeps the RunPod key only through the launcher's `service credential` subcommands."""

from __future__ import annotations

import sys

import pytest

from feedbax.desktop.credentials import LauncherCredentials
from feedbax.web.services.runpod_connection import CredentialRefused

# The launcher's `service credential <operation> <account>` as `credential.rs` answers it, over a file.
_FAKE_LAUNCHER = """\
import json, pathlib, sys
store = pathlib.Path(__file__).with_name("keychain.json")
assert sys.argv[1:3] == ["service", "credential"] and sys.argv[4] == "runpod", sys.argv
operation = sys.argv[3]
items = json.loads(store.read_text()) if store.exists() else {}
if operation == "read":
    print(json.dumps({"secret": items.get("runpod")}))
elif operation == "write":
    items["runpod"] = json.load(sys.stdin)["secret"]
    store.write_text(json.dumps(items))
    print(json.dumps({"status": "stored"}))
elif operation == "delete":
    items.pop("runpod", None)
    store.write_text(json.dumps(items))
    print(json.dumps({"status": "deleted"}))
else:
    print("The Keychain refused", file=sys.stderr)
    sys.exit(1)
"""


@pytest.mark.real_process("The key must round-trip through a launcher run as a real Python process.")
def test_the_key_round_trips_through_the_launcher_and_a_refusal_is_reported(tmp_path):
    launcher = tmp_path / "feedbax-studio"
    launcher.write_text(f"#!{sys.executable}\n{_FAKE_LAUNCHER}")
    launcher.chmod(0o700)
    credentials = LauncherCredentials(launcher, "runpod")
    assert credentials.read() is None
    credentials.write("rpa_fixture")
    assert credentials.read() == "rpa_fixture"
    credentials.delete()
    assert credentials.read() is None
    with pytest.raises(CredentialRefused, match="The Keychain refused"):
        LauncherCredentials(launcher, "runpod")._run("lock")
