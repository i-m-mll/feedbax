"""A warm entrypoint that runs a mapped call admitted by the Host's memory pool.

Each delivery of `launch(control, replicates, trials)` prepares a call whose whole run adds about 4 MiB per element
and whose smallest blocks add a few MiB, writes `<job>.prepared` with what the process holds and the call's need and
least, and waits for `claim(control, job_id)`. It then claims, runs in the blocks its grant allows, writes
`<job>.ran` with the elements per block, and waits for `release(control, job_id)` before it succeeds. A refused
claim fails the job with the memory Problem and runs nothing.
"""

import json
import os
from pathlib import Path
import sys

from tests.support.hang import hold_until

ENTRYPOINT = "tests.support.memory_worker:main"
WIDTH = 512
_REPOSITORY = Path(__file__).resolve().parents[2]


def launch(control: Path, replicates: int, trials: int):
    from feedbax.host import Launch

    return Launch(
        (sys.executable, str(control), str(replicates), str(trials)), cwd=str(_REPOSITORY), warm_entrypoint=ENTRYPOINT,
        env={"JAX_PLATFORMS": "cpu"},
    )


def claim(control: Path, job_id: str) -> None:
    (control / f"{job_id}.claim").touch()


def release(control: Path, job_id: str) -> None:
    (control / f"{job_id}.release").touch()


def _element(inputs):
    import jax.numpy as jnp

    x = jnp.tanh(inputs["weights"] @ inputs["start"])
    return {"y": (jnp.outer(x, x) + inputs["weights"]) @ x}


def main(args):
    import numpy as np

    from feedbax.contracts.jobs import MemoryExceedsBudget
    from feedbax.host import memory
    from feedbax.mapped_call import Along, MappedCall, Ran, prepare

    control, replicates, trials = Path(args[0]), int(args[1]), int(args[2])
    job_id = os.environ["FEEDBAX_HOST_JOB_ID"]
    generator = np.random.default_rng(0)
    prepared = prepare(MappedCall(
        fn=_element, dimensions=("replicates", "trials"), blocking=("trials", "replicates"), inputs={
            "weights": Along(generator.normal(size=(replicates, WIDTH, WIDTH)).astype(np.float32), ("replicates",)),
            "start": Along(generator.normal(size=(trials, WIDTH)).astype(np.float32), ("trials",)),
        },
    ))
    need, least = prepared.need, prepared.least  # Compiled first, so that what the process holds includes them.
    (control / f"{job_id}.prepared").write_text(json.dumps({
        "held": memory.resident_bytes(), "need": need, "least": least,
    }))
    hold_until((control / f"{job_id}.claim").exists, "the claim")
    with Path(os.environ["FEEDBAX_HOST_EVENT_LOG"]).open("a", buffering=1) as events:
        def emit(kind, data):
            print(json.dumps({"kind": kind, "data": data}), file=events)

        result = prepared.run_admitted()
        if isinstance(result, memory.Refused):
            refusal = MemoryExceedsBudget(needed=result.needed, budget=result.budget)
            emit("result", {"outcome": "failed", "error": refusal.model_dump(mode="json")})
            return 1
        assert isinstance(result, Ran)
        (control / f"{job_id}.ran").write_text(json.dumps({"block": dict(result.block)}))
        hold_until((control / f"{job_id}.release").exists, "the release")
        emit("result", {"outcome": "succeeded"})
    return 0
