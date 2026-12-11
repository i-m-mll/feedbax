"""A job's log: one file per delivery, to which the worker's descriptors 1 and 2 and the Host's lines about the job
append, read by byte offset over the job's deliveries in delivery order."""

from collections.abc import Callable
import os
from pathlib import Path
from typing import TypedDict

DELIVERIES = "deliveries"
"""The folder, beside the Host database, of each job's deliveries."""

FILE = "log"
"""The name of a delivery's log in its directory."""

LIMIT = 65536
"""The most bytes one read returns, unless it asks for fewer."""


class LogPart(TypedDict):
    """Part of a job's log: its `text` and the byte offsets in the log where it starts and ends."""

    text: str
    start: int
    end: int


def append(file: Path, line: str) -> None:
    """Append one of the Host's lines about the job to the log of its delivery."""
    with file.open("ab") as stream:
        stream.write(line.encode() + b"\n")


def _logs(directory: Path) -> list[tuple[Path, int]]:
    """Each delivery's log under a job's `directory` that exists, in delivery order, with its size."""
    try:
        names = os.listdir(directory)
    except FileNotFoundError:
        return []
    logs = []
    for delivery in sorted((int(name) for name in names if name.isdigit())):
        file = directory / str(delivery) / FILE
        try:
            logs.append((file, file.stat().st_size))
        except FileNotFoundError:
            continue
    return logs


def _read(logs: list[tuple[Path, int]], start: int, end: int) -> bytes:
    """The bytes from offset `start` to `end` of the logs taken as one."""
    parts = []
    offset = 0
    for file, size in logs:
        low, high = max(start, offset), min(end, offset + size)
        if low < high:
            descriptor = os.open(file, os.O_RDONLY)
            try:
                parts.append(os.pread(descriptor, high - low, low - offset))
            finally:
                os.close(descriptor)
        offset += size
    return b"".join(parts)


def _continuation(byte: int) -> bool:
    return byte & 0xC0 == 0x80


def read(directory: Path, start: int | None = None, limit: int = LIMIT) -> LogPart:
    """`limit` bytes of the log of the job whose deliveries are under `directory` (`part`'s rule)."""
    logs = _logs(directory)
    return part(lambda low, high: _read(logs, low, high), 0, sum(size for _, size in logs), start, limit)


def kept(text: str, first: int, start: int | None = None, limit: int = LIMIT) -> LogPart:
    """`limit` bytes (`part`'s rule) of a log of which only `text`, from byte `first` to its end, is held."""
    data = text.encode()
    return part(lambda low, high: data[low - first:high - first], first, first + len(data), start, limit)


def part(
    fetch: Callable[[int, int], bytes], first: int, size: int, start: int | None, limit: int,
) -> LogPart:
    """`limit` bytes of a log of `size` bytes whose bytes from `first` on are held, read by `fetch(low, high)`.

    With no `start`, the last `limit` bytes from the first line start among them (or all of them, when no line starts
    there). With `start`, those from `start`: a range that begins before `first` is cut to begin there, and one that
    ends before it is empty, at its end. Offsets fall on character boundaries, so the texts of adjoining reads join
    exactly: a range ends before a character it would split, or after it when the character is all it holds.
    """
    if start is not None and start + limit <= first:
        return {"text": "", "start": start + limit, "end": start + limit}
    low = max(first, size - limit) if start is None else min(max(start, first), size)
    stop = low + limit if start is None else start + limit
    # Three bytes past the range finish a character its end splits.
    data = fetch(low, min(size, stop + 3))
    skip = 0
    if start is None and low > first and (line := data.find(b"\n")) != -1 and line + 1 < len(data):
        skip = line + 1
    while skip < min(len(data), 3) and _continuation(data[skip]):
        skip += 1
    cut = min(len(data), stop - low)
    back = cut
    while back > max(skip, cut - 3) and back < len(data) and _continuation(data[back]):
        back -= 1
    if back > skip and not (back < len(data) and _continuation(data[back])):
        cut = back
    else:
        while cut < len(data) and _continuation(data[cut]):
            cut += 1
    return {"text": data[skip:cut].decode(errors="replace"), "start": low + skip, "end": low + cut}
