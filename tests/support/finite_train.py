"""Hold managed update boundaries for checkpoint selection tests."""

from contextlib import contextmanager
from dataclasses import replace
import json
import os
from pathlib import Path
from time import monotonic, sleep

from feedbax.host.delivery import current_delivery

from feedbax.contracts.method_checkpoint import CheckpointLatestPointer
from feedbax.contracts.model_checkpoint import model_replica_array_path
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.method_checkpoint import read_method_checkpoint_manifest
from tests.support.hang import HANG_SECONDS
from tests.support.store_damage import writable_store_object


@contextmanager
def damaged_checkpoint_model(checkpoint):
    root = Path(checkpoint["checkpoint_root"])
    pointer = CheckpointLatestPointer.model_validate(checkpoint["pointer"])
    manifest = read_method_checkpoint_manifest(root, pointer)
    store = ImmutableArtifactBlobProvider(root.parent.parent)
    (arrays,) = (file.object for file in store.get_tree(manifest.model.tree).files if file.relative_path == model_replica_array_path(0))
    path = store.object_path(arrays)
    original = path.read_bytes()
    with writable_store_object(path):
        path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        try:
            yield
        finally:
            path.write_bytes(original)


def _wait(path: Path) -> None:
    deadline = monotonic() + HANG_SECONDS
    while not path.exists():
        if monotonic() > deadline:
            raise TimeoutError(f"Jobs did not release {path.name}")
        sleep(.002)


def _gated(run_block):
    def wrapped(self, state, *, completed, count, limit=None):
        delivery = current_delivery()
        root = Path(os.environ["FINITE_PROOF_ROOT"])
        resumed = json.loads(delivery.input.read_bytes()).get("resume") is not None
        stop_at = int(os.environ["FINITE_STOP_AT"])
        limit = count if limit is None else limit
        if not resumed and completed < stop_at:
            count = min(count, stop_at - completed)
            limit = min(limit, count)
        result = run_block(self, state, completed=completed, count=count, limit=limit)
        factor_file = root / "resume-model-factor"
        if resumed and factor_file.is_file():
            import equinox as eqx
            import jax

            factor = float(factor_file.read_text())
            model = jax.tree.map(
                lambda value: value * factor if eqx.is_inexact_array(value) else value,
                result.state.model,
            )
            result = result._replace(state=result.state._replace(model=model))
        if not resumed and result.completed == stop_at:
            (root / "before-stop").touch()
            _wait(delivery.stop_file)
        return result

    return wrapped


def _published(append):
    def published(self, kind, data, *, sync=False):
        append(self, kind, data, sync=sync)
        source = json.loads(current_delivery().input.read_bytes())
        if (
            kind == "publication" and source.get("resume") is not None
            and data["checkpoint_product"]["checkpoint"]["completed_updates"] == int(os.environ["FINITE_RESUME_AT"])
        ):
            root = Path(os.environ["FINITE_PROOF_ROOT"])
            (root / "resumed-interior").touch()
            _wait(root / "finish-train")

    return published


def install_preloaded() -> None:
    """Gate every Train of this worker process; the preload of `install_finite_gate` calls it."""
    from feedbax.host.training_worker import _Events
    from feedbax.training.method_runtime import TrainingLoop

    TrainingLoop.run_block = _gated(TrainingLoop.run_block)
    _Events.append = _published(_Events.append)


def _gate_environment(tmp_path, *, stop_at, resume_at) -> dict[str, str]:
    return {
        "JAX_PLATFORMS": "cpu",
        "FINITE_PROOF_ROOT": str(tmp_path),
        "FINITE_STOP_AT": str(stop_at),
        "FINITE_RESUME_AT": str(resume_at),
    }


def install_finite_gate(jobs, tmp_path, *, stop_at, resume_at):
    """Gate the Trains of `jobs`' worker processes.

    A Train that has not resumed runs `stop_at` updates, touches `before-stop` under `tmp_path` and waits for its
    stop file; a resumed one touches `resumed-interior` when it publishes update `resume_at` and waits for
    `finish-train`. A `resume-model-factor` file scales a resumed model.
    """
    (tmp_path / "finite_gate.py").write_text(
        "from tests.support.finite_train import install_preloaded\ninstall_preloaded()\n"
    )
    launch = jobs._training_worker
    jobs._training_worker = replace(
        launch,
        env=launch.env
        | _gate_environment(tmp_path, stop_at=stop_at, resume_at=resume_at)
        | {"PYTHONPATH": f"{tmp_path}:{Path.cwd()}"},
        # Preserve the canonical entrypoint authorized to publish typed Train results.
        preload=(*launch.preload, "finite_gate"),
    )


def install_inline_finite_gate(monkeypatch, tmp_path, *, stop_at, resume_at):
    """`install_finite_gate` for the Trains of an `inline_host`, until the test ends."""
    from feedbax.host.training_worker import _Events
    from feedbax.training.method_runtime import TrainingLoop

    for name, value in _gate_environment(tmp_path, stop_at=stop_at, resume_at=resume_at).items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(TrainingLoop, "run_block", _gated(TrainingLoop.run_block))
    monkeypatch.setattr(_Events, "append", _published(_Events.append))
