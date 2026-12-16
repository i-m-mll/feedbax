"""Plan the conversion of one Store from format 5 to format 6, or make it, on a copy ([issue:db0a6e8]).

    uv run --no-sync python -m scripts.convert_store STORE [--convert] > report.json

STORE is a Store folder, and the only path read or written. Without ``--convert`` nothing is changed: the report states
the requests and datasets the conversion restates, each result it sets aside with its reason, the bytes it writes and
the bytes free. With ``--convert`` the Store is opened as its own project opens it, which converts it.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable
import json
from pathlib import Path
import shutil
import sys
import time

from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider, _read_store_document
from feedbax.persistence.request_restatement import Conversion, Restatement, read_conversion
from feedbax.persistence.step_number_rule import STEP_IDENTITY, StepNumberRule
from feedbax.persistence.store_format import STORE_FORMAT, store_format


def _kinds(requests: Iterable[str]) -> dict[str, int]:
    return dict(sorted(Counter(request.partition(":")[0] for request in requests).items()))


def _set_aside(store: ImmutableArtifactBlobProvider, done: Conversion) -> list[dict[str, object]]:
    """Each result set aside, with why and whether it is its request's current one."""
    return [{
        "request": request, "reason": reason,
        "current": store._ref_path(f"runs/{request.partition(':')[0]}/{request}").exists(),
    } for request, reason in sorted(done.left.items())]


def plan(root: Path) -> dict[str, object]:
    """What the conversion of the Store at ``root`` would do. Nothing is written."""
    store = ImmutableArtifactBlobProvider.unconverted(root)
    restatement = Restatement(store, StepNumberRule())
    done = restatement.plan()
    stating = [
        request for request, digest in restatement.requests.items()
        if digest in restatement.records and STEP_IDENTITY.search(restatement.records[digest].data.decode())
    ]
    return {
        "requests": _kinds([*done.ids, *done.left]),
        "requests_stating_step_labels": _kinds(stating),
        "requests_under_a_new_id": _kinds(old for old, new in done.ids.items() if old != new),
        "requests_set_aside": _kinds(done.left),
        "set_aside": _set_aside(store, done),
        "bytes_free": shutil.disk_usage(root).free,
        **done.tally.report(),
    }


def convert(root: Path) -> dict[str, object]:
    """Convert the Store at ``root`` by opening it."""
    start = time.perf_counter()
    store = ImmutableArtifactBlobProvider(root)
    done = read_conversion(store)
    return {
        "seconds": round(time.perf_counter() - start, 3),
        "requests_set_aside": _kinds(done.left),
        "set_aside": [{"request": request, "reason": reason} for request, reason in sorted(done.left.items())],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("store", type=Path)
    parser.add_argument("--convert", action="store_true", help="Convert the Store.")
    args = parser.parse_args(argv)
    root = args.store.resolve()
    document = _read_store_document(root / "store.json")
    found = None if document is None else store_format(document[1])
    if found != STORE_FORMAT - 1:
        stated = "no Store" if found is None else f"a Store in format {found}"
        print(f"{root} holds {stated}; this converts format {STORE_FORMAT - 1}.", file=sys.stderr)
        return 2
    print(json.dumps((convert if args.convert else plan)(root), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
