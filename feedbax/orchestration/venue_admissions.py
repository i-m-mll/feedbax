"""A venue admission by its token: started by one call, and its reply read by others until it is written.

An admission may take longer than any single call's limit, so the call that sends it only starts it. The admission
holds a lock on its token while it runs and writes its reply when it ends; a read finds the reply, the admission still
running, or neither: the admission ended without one. An admission that ended without a reply is started again once;
when the second also ends without one it has failed, and its log is kept. The read that returns a reply removes the
token's files: a reply lost on its way reads as an admission to start again, which returns the same answer by its
token. This module imports only the standard library, so a read costs one interpreter start.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Literal

from feedbax._atomic import write_bytes_atomic


_TOKEN = re.compile(r"[A-Za-z0-9_-]{1,128}")

Unanswered = Literal["running", "lost", "failed"]

_STARTS = 2
"""How many times an admission is started before one more that ends without a reply means it has failed."""

_FILES = ("call", "lock", "log", "starts", "reply")


def admissions(projects_root: Path) -> Path:
    """Where a venue keeps its admissions, beside the project snapshots they admit."""
    projects_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory = projects_root / ".admissions"
    directory.mkdir(mode=0o700, exist_ok=True)
    return directory


def _path(directory: Path, token: str, suffix: str) -> Path:
    if not _TOKEN.fullmatch(token):
        raise ValueError("Invalid admission token.")
    return directory / f"{token}.{suffix}"


def call_path(directory: Path, token: str) -> Path:
    return _path(directory, token, "call")


def start(directory: Path, token: str, payload: bytes, serve: list[str]) -> None:
    """Start ``serve`` on ``payload`` as the admission of ``token``, unless one is running; a reply of an earlier
    admission of ``token`` is removed. ``serve`` runs apart from this call and holds the token's lock until it ends."""
    lock = os.open(_path(directory, token, "lock"), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        _path(directory, token, "reply").unlink(missing_ok=True)
        _path(directory, token, "starts").write_text(str(_started(directory, token) + 1))
        write_bytes_atomic(call_path(directory, token), payload)
        with open(os.open(_path(directory, token, "log"), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600), "ab") as log:
            subprocess.Popen(
                serve, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=log,
                pass_fds=(lock,), start_new_session=True,
            )
    finally:
        os.close(lock)


def answer(directory: Path, token: str, reply: bytes) -> None:
    """Write the reply of the admission of ``token``, before its lock is released."""
    call_path(directory, token).unlink(missing_ok=True)
    write_bytes_atomic(_path(directory, token, "reply"), reply)


def _started(directory: Path, token: str) -> int:
    try:
        return int(_path(directory, token, "starts").read_text())
    except FileNotFoundError:
        return 0


def read(directory: Path, token: str) -> bytes | Unanswered:
    """The reply of the admission of ``token``, whose files it then removes; or whether it is running, ended without a
    reply and is to be started again, or ended without one each time it was started."""
    try:
        lock = os.open(_path(directory, token, "lock"), os.O_RDONLY)
    except FileNotFoundError:
        return "lost"
    try:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return "running"
    finally:
        os.close(lock)
    try:
        reply = _path(directory, token, "reply").read_bytes()
    except FileNotFoundError:
        return "failed" if _started(directory, token) >= _STARTS else "lost"
    for suffix in _FILES:
        _path(directory, token, suffix).unlink(missing_ok=True)
    return reply


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projects_root", type=Path)
    parser.add_argument("token")
    parser.add_argument("serve", nargs="*", help="With these, start the admission on stdin; without, read it.")
    args = parser.parse_args()
    directory = admissions(args.projects_root)
    if args.serve:
        start(directory, args.token, sys.stdin.buffer.read(), args.serve)
        sys.stdout.write(json.dumps({"state": "running"}))
        return
    reply = read(directory, args.token)
    if isinstance(reply, bytes):
        sys.stdout.buffer.write(reply)
    else:
        sys.stdout.write(json.dumps({"state": reply}))


if __name__ == "__main__":
    main()
