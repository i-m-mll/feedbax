"""Rank completed Train requests from their exact attested receipt bytes."""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.jobs import JobReceipt
from feedbax.contracts.manifest import TrainingRunManifest, canonical_manifest_path, load_manifest_bytes, training_run_manifest_id
from feedbax.contracts.request_refs import BestRank, RequestId
from feedbax.persistence.completion import CompletionFileError, completion_file
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.train_metrics import finite_final_metric, manifest_metric_history, read_last_train_metrics


class BestMetricUnavailable(ValueError):
    """The selected measure is absent or not a finite number."""


@dataclass(frozen=True)
class RankedTrainMetric:
    value: float
    references: tuple[ContentObjectRef, ...]


def rank_train_metric(
    store: ImmutableArtifactBlobProvider, raw: bytes, receipt: JobReceipt, attempt: str, metric: str,
) -> RankedTrainMetric:
    """Read one finite measure from the exact Train attempt's final segment."""
    identity = training_run_manifest_id(attempt)
    if receipt.manifest_id != identity or sha256(raw).hexdigest() != receipt.manifest_sha256:
        raise CompletionFileError("Train receipt differs from exact completion evidence.")
    try:
        manifest = load_manifest_bytes(raw)
        if (
            not isinstance(manifest, TrainingRunManifest) or manifest.id != identity or manifest.job_id != attempt
            or manifest.status != "completed" or manifest.stopped or manifest.completed_batches is None
        ):
            raise CompletionFileError("Best ranking requires the producer's completed Train receipt.")
        history = manifest_metric_history(manifest)
        if history is None:
            raise ValueError("Train receipt has no final metric history")
        ref, replicas = history
        metrics, refs = read_last_train_metrics(store, ref, completed=manifest.completed_batches)
    except CompletionFileError:
        raise
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise CompletionFileError(f"Cannot measure exact Train receipt: {error}") from error
    try:
        return RankedTrainMetric(finite_final_metric(metrics.get(metric), replicas, metric), refs)
    except ValueError as error:
        raise BestMetricUnavailable(f"Train attempt {attempt}: {error}") from error


def completion_score(completion: dict, metric: str) -> float:
    try:
        root = Path(completion["manifest_root"])
        attempt = completion["producer_job_id"]
        receipt = JobReceipt.model_validate(completion["receipt"])
        path = canonical_manifest_path("TrainingRunManifest", receipt.manifest_id, root=root)
        relative = path.relative_to(root).as_posix()
        if not any(
            file["path"] == relative and file["sha256"] == receipt.manifest_sha256
            for file in completion["files"]
        ):
            raise CompletionFileError("Train receipt is absent from exact completion evidence.")
        with completion_file(root, relative) as (stream, _):
            raw = stream.read()
    except CompletionFileError:
        raise
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise CompletionFileError(f"Cannot measure exact Train receipt: {error}") from error
    ranked = rank_train_metric(ImmutableArtifactBlobProvider(root), raw, receipt, attempt, metric)
    if completion.get("metrics") != ranked.references[0].model_dump(mode="json"):
        raise CompletionFileError("Train metric prefix differs from exact completion evidence.")
    return ranked.value


def ranked_requests(rule: BestRank, scores: Mapping[RequestId, float]) -> tuple[tuple[RequestId, ...], RequestId]:
    ordered = tuple(candidate.reference.request_id for candidate in rule.candidates)
    return ordered, ordered[rule.winner([scores[request] for request in ordered])]
