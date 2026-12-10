"""Feedbax source files changed after a Store's results were made, as a new install changes them.

The backend's catalog reads the ``feedbax`` scope from a copy of this checkout's package, in which the chosen files
that the results' traces recorded each gain one function; the package that runs is unchanged.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
import shutil

import pytest

import feedbax
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.validity import source
from feedbax.validity.project_admission import receipt_traces


def traced_feedbax_files(store: Path) -> list[str]:
    """The Feedbax source files the traces of ``store``'s results recorded, largest first."""
    view = SuccessView(ImmutableArtifactBlobProvider(store))
    sizes: dict[str, int] = {}
    for ref in view._index.attempts.values():
        receipt = view.read_receipt(ref)
        for trace in receipt_traces(view, receipt):
            for snapshot in trace.sources:
                if snapshot.path.scope == "feedbax":
                    sizes[snapshot.path.path] = snapshot.content.size_bytes
    return sorted(sizes, key=lambda path: (-sizes[path], path))


@contextmanager
def changed_feedbax(folder: Path, files: list[str]) -> Iterator[None]:
    """Read the ``feedbax`` scope from a copy in ``folder`` where each of ``files`` gained a function, while the
    block runs."""
    package = Path(feedbax.__file__).resolve().parent
    copy = folder / "feedbax"
    if not copy.exists():
        shutil.copytree(package, copy, ignore=shutil.ignore_patterns("__pycache__"))
        for index, name in enumerate(files):
            with (copy / name).open("a") as stream:
                stream.write(f"\n\ndef _installed_since_{index}():\n    return {index}\n")
    roots = source.plugin_source_roots
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(source, "plugin_source_roots", lambda owners: roots(owners) | {"feedbax": copy.resolve()})
        yield
