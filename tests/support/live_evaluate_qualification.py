"""Observe or pause the real managed worker at live Evaluate boundaries."""

import os
from pathlib import Path
from time import monotonic, sleep

from feedbax.host import live_evaluate_worker as live_evaluate
from feedbax.host.training_worker import _Events
from tests.support.hang import HANG_SECONDS


def install():
    mode = os.environ["FEEDBAX_QUALIFICATION_MODE"]
    gate = Path(os.environ["FEEDBAX_QUALIFICATION_GATE"])
    callback = live_evaluate.live_evaluation_callback
    append = _Events.append

    def pause(name):
        reached = gate / f"{name}.reached"
        release = gate / f"{name}.release"
        reached.touch()
        deadline = monotonic() + HANG_SECONDS
        while not release.exists():
            if monotonic() >= deadline:
                raise TimeoutError(f"Test did not release {name} gate.")
            sleep(.005)

    def append_gated(events, kind, data, **kwargs):
        append(events, kind, data, **kwargs)
        if kind == "publication" and data["key"] == "checkpoint:4":
            pause("stop")

    def instrumented(launch, events, **keywords):
        score = callback(launch, events, **keywords)
        if score is None:
            return None
        if mode == "lifecycle":
            def gated(checkpoint, models):
                if launch.resume is not None and checkpoint.completed_updates == 6:
                    pause("cancel")
                score(checkpoint, models)
            return gated
        return score

    if mode == "lifecycle":
        _Events.append = append_gated
    live_evaluate.live_evaluation_callback = instrumented


install()
