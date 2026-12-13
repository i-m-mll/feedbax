"""Hold or fail a venue's Train workers at chosen checkpoint publications.

A venue runs its own Host, so the gate reaches its workers through the Host's environment: a ``sitecustomize``
on ``PYTHONPATH`` wraps the worker's event writer. After a publication of update ``k`` is written, a worker
waits while ``hold-k`` exists in the gate directory, having written its process id to ``at-k``; it raises if
``fail-k`` exists. A subdirectory of the gate named after one venue's directory, ``<venue>/hold-k``, holds only the
Trains of that venue, and its ``at-k`` is written there.
"""

from pathlib import Path

from tests.support.hang import HANG_SECONDS


def publication_gate(directory: Path) -> dict[str, str]:
    """Write the gate into ``directory`` and return the Host environment that installs it in workers."""
    directory.mkdir()
    (directory / "sitecustomize.py").write_text(
        "import sys\nif 'worker' in sys.orig_argv:\n    import publication_gate_worker  # noqa: F401\n"
    )
    (directory / "publication_gate_worker.py").write_text(f"HANG_SECONDS = {HANG_SECONDS}\n" + """
import os
from pathlib import Path
from time import monotonic, sleep

from feedbax.host.training_worker import _Events

append = _Events.append


def published(self, kind, data, *, sync=False):
    gate = Path(os.environ["PUBLICATION_GATE"])
    if kind == "publication" and (gate / "fail-unpublished").exists():
        raise RuntimeError("The gate failed the Train before it published.")
    append(self, kind, data, sync=sync)
    if kind != "publication":
        return
    update = data["checkpoint_product"]["checkpoint"]["completed_updates"]
    if (gate / f"fail-{update}").exists():
        raise RuntimeError(f"The gate failed the Train after update {update}.")
    holds = [gate, *(gate / part for part in self.path.parts[1:] if (gate / part).is_dir())]
    for gate in holds:
        hold = gate / f"hold-{update}"
        if not hold.exists():
            continue
        (gate / f".at-{update}").write_text(str(os.getpid()))
        (gate / f".at-{update}").rename(gate / f"at-{update}")
        deadline = monotonic() + HANG_SECONDS
        while hold.exists():
            if monotonic() > deadline:
                raise TimeoutError(f"The test did not release update {update}")
            sleep(.005)


_Events.append = published
""")
    return {"PYTHONPATH": str(directory), "PUBLICATION_GATE": str(directory)}
