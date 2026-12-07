"""The installed launcher's Keychain custody of an account secret, as the service reaches it."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

from feedbax.web.services.runpod_connection import CredentialRefused


class LauncherCredentials:
    """One account's secret in the login Keychain item the signed launcher keeps under the app's identifier."""

    def __init__(self, launcher: Path, account: str) -> None:
        self._launcher = launcher
        self._account = account

    def _run(self, operation: str, payload: dict[str, str] | None = None) -> dict:
        try:
            result = subprocess.run(
                [self._launcher, "service", "credential", operation, self._account],
                input=json.dumps(payload) if payload is not None else "",
                text=True, capture_output=True, check=True, timeout=50,
                env={"PATH": "/usr/bin:/bin:/usr/sbin:/sbin"},
            )
            reply = json.loads(result.stdout)
        except subprocess.CalledProcessError as error:
            raise CredentialRefused(error.stderr.strip() or f"exit {error.returncode}") from None
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            raise CredentialRefused(type(error).__name__) from None
        if not isinstance(reply, dict):
            raise CredentialRefused("The launcher answered in an unknown form.")
        return reply

    def read(self) -> str | None:
        secret = self._run("read").get("secret")
        if secret is not None and not isinstance(secret, str):
            raise CredentialRefused("The launcher answered in an unknown form.")
        return secret

    def write(self, secret: str) -> None:
        self._run("write", {"secret": secret})

    def delete(self) -> None:
        self._run("delete")
