"""Execute the isolated saved rollout evaluation on the authenticated Train model."""

from __future__ import annotations

from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, replace
from functools import partial
from collections.abc import Callable, Iterator, Mapping, Sequence
from hashlib import sha256
from operator import itemgetter
from typing import TYPE_CHECKING

from feedbax._secure_fs import directory_operation
from feedbax.host.delivery import current_delivery
from feedbax.contracts.artifact_custody import ContentTreeRef
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.code_validity import ComputationUnavailable
from feedbax.contracts.effective_success import (
    HeldTrainSubject, Product, RequestObject, Success, read_effective_request, read_success_request,
    success_content_ref,
)
from feedbax.contracts.jobs import JobReceipt
from feedbax.contracts.live_evaluate import BoundLiveEvaluationPoint, ScoredEvaluationPoint
from feedbax.contracts.manifest import EvaluationRunManifest
from feedbax.contracts.model_checkpoint import SemanticModelEncoding
from feedbax.contracts.loaded_model import ImportedModelSource, decode_imported_model_document
from feedbax.contracts.model_input import CheckpointModelSource, InitialModelSource, SynthesizedModelSource, read_document_input
from feedbax.contracts.model_origin import InitialModelOrigin, LoadedModelOrigin, SynthesizedModelOrigin
from feedbax.contracts.objective_document import ObjectiveDocument
from feedbax.contracts.outputs import Custody, custody, produced
from feedbax.contracts.project_sources import pointer as json_pointer
from feedbax.contracts.request_refs import (
    BestRank, ContentRef, LastMember, ProductRef, UpdateSeriesMember, is_synthesized_model_product,
)
from feedbax.contracts.rollout import (
    STATES_SCHEMA, ResolvedInitialRollout, ResolvedRolloutBinding, ResolvedRolloutMember, ResolvedSynthesizedRollout,
    resolve_trial_ids, rollout_objective_sha256, rollout_semantics,
)
from feedbax.contracts.rollout_dataset import UpdateAxis, rollout_leading, rollout_update_axis
from feedbax.contracts.semantic_values import model_state_address, semantic_key
from feedbax.contracts.strict_json import strict_model_validate_json
from feedbax.contracts.studio_training import PublishedTrainingCheckpoint
from feedbax.persistence.completion import CompletionFileError, read_bound_inputs, refused_error
from feedbax.persistence.store_damage import Unreadable, opening
from feedbax.contracts.refusal import Refused
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import hold_dataset, open_stored_dataset, publish_dataset
from feedbax.persistence.evidence import stage_outputs
from feedbax.persistence.evaluation_subject import read_terminal_train_subject, terminal_train_provenance
from feedbax.application.composition import load_application
from feedbax.host.model_input import ImportedModelWeights, prepare_model_task, reconstruct_model
from feedbax.contracts.job_inputs import Held, Pinned, Synthesized, SynthesizedSubjectBinding, Terminal, subject_binding
from feedbax.persistence.canonical_evaluate import (
    ROLLOUT_JAX_BACKEND,
    ROLLOUT_JAX_ENABLE_X64,
    BoundEvaluationJobInput,
    RolloutParameters,
    best_bound_rank,
    best_rank_metadata,
    decode_evaluation_request,
    decode_rollout_request,
    evaluation_manifest_id,
    held_train_provenance,
    live_points_metadata,
    initial_evaluation_provenance,
    read_evaluation_objective,
    states_artifact,
    verified_imported_subject,
)
from feedbax.contracts.rollout_request import evaluation_checkpoint_coordinates, initial_evaluation_references
from feedbax.persistence.model_input import read_synthesized_model
from feedbax.contracts.rollout import CannotRun
from feedbax.persistence.canonical_train import ResolvedTrainBinding, train_input_driver
from feedbax.contracts.live_evaluate import block_sizes, block_slot
from feedbax.host import progress
from feedbax.host.io import append
from feedbax.host.training_worker import MemoryRefused, _Events, _Result, _error
from feedbax.host.evaluate_computation import EvaluationComputation, RolloutExecutables
from feedbax.validity.recording import numerical_work, record_computation, set_execution_prefix


if TYPE_CHECKING:
    from feedbax.execution.trial_resolution import PreparedTrialExecution
    from feedbax.contracts.graph import GraphSpec
    from feedbax.contracts.receipt_validity import ResultReplay, ValidityCheckEvidence
    from feedbax.contracts.task_document import TaskSource
    from feedbax.contracts.training import DocumentTrainingRequestSpec, TrialDocuments
    from feedbax.contracts.trial_bindings import InputDriver
    from feedbax.dataset import Dataset
    from feedbax.execution.evaluation_fields import EvaluationFields
    from feedbax.runtime.graph import Graph
    from feedbax.runtime.raw_state import RawStateLayout
    from feedbax.execution.trial_execution import TrialEvaluation
    from feedbax.application.bundle import ApplicationRegistryBundle
    from feedbax.training.evaluation_variant import EvaluationVariant
    from feedbax.host.model_checkpoint import SemanticModelSlot
    from feedbax.host.rollout_scoring import RolloutKernel, RolloutScorer
    from feedbax.mapped_call import Admission


@dataclass(frozen=True)
class ResolvedRollout:
    paired: PreparedTrialExecution
    variant: EvaluationVariant
    source_pair: PreparedTrialExecution
    scorer: RolloutScorer
    objective: ObjectiveDocument | None
    kept: Callable[[str], bool]
    """Whether the run records an output, by name."""


@dataclass(frozen=True)
class PreparedRollout:
    paired: PreparedTrialExecution
    variant: EvaluationVariant
    graph: Graph
    layout: RawStateLayout
    scorer: RolloutScorer
    slot: SemanticModelSlot | None
    member: ResolvedRolloutMember | ResolvedInitialRollout | ResolvedSynthesizedRollout
    objective: str | None
    varied: bool
    kept: Callable[[str], bool]
    replicas: tuple[tuple[str, Graph], ...] = ()


def resolve_rollout(
    initial: InitialModelSource, task: TaskSource,
    objective: ObjectiveDocument | None, source_graph: GraphSpec | None, params: RolloutParameters,
    *, kept: Callable[[str], bool], registry: ApplicationRegistryBundle, model_assets: ImmutableArtifactBlobProvider,
    input_bindings: dict[str, str | None],
    objective_override: ObjectiveDocument | None = None,
    source_driver: InputDriver | None = None,
) -> ResolvedRollout:
    import jax

    from feedbax.execution.trial_resolution import resolve_trial_objective
    from feedbax.execution.evaluation_fields import rollout_places
    from feedbax.tasks.document import DocumentTask
    from feedbax.training.evaluation_variant import resolve_evaluation_variant, validate_evaluation_source
    from feedbax.host.rollout_scoring import RolloutScorer

    if jax.default_backend() != ROLLOUT_JAX_BACKEND or jax.config.jax_enable_x64 != ROLLOUT_JAX_ENABLE_X64:
        raise CannotRun("/numerical_settings", "requires CPU execution with JAX x64 disabled")
    varied_bindings = input_bindings | params.input_bindings
    score_after_variation = objective_override is not None and (
        source_driver is not None or bool(params.variation) or varied_bindings != input_bindings
    )
    chosen, objective_use = resolve_trial_objective(objective_override, objective)
    base = prepare_model_task(
        initial, task, objective=None if score_after_variation else chosen, registry=registry, artifacts=model_assets,
        input_bindings=input_bindings, input_driver=source_driver,
    )

    def objective_refusal(problem):
        path = problem.path[1:] if problem.path[:1] == ("objective",) else problem.path
        if objective_override is not None and path[:1] == ("terms",):
            return CannotRun(json_pointer(("inputs", "objective", *path)), problem.reason)
        return None

    if isinstance(base, tuple):
        problem = base[0]
        raise objective_refusal(problem) or CannotRun(json_pointer(("inputs", "subject", *problem.path)), problem.reason)
    source_pair = base.paired
    if source_graph is None:
        source_graph = source_pair.executable.resolved.graph
    validate_evaluation_source(source_graph, registry.components)
    variant = resolve_evaluation_variant(source_graph, task, params.variation, components=registry.components)
    paired = source_pair
    if score_after_variation or source_driver is not None or variant.graph != source_graph or variant.task != task \
            or varied_bindings != input_bindings:
        varied = prepare_model_task(
            initial, variant.task, objective=chosen, objective_use=objective_use,
            input_bindings=varied_bindings, registry=registry, artifacts=model_assets, graph_override=variant.graph,
        )
        if isinstance(varied, tuple):
            raise objective_refusal(varied[0]) or variant.task_refusal(varied[0])
        paired = varied.paired
    try:
        places = rollout_places(
            paired.objective, paired.execution.task, initial.document, registry.components, paired.signal_scope,
        )
        task = paired.execution.task
        cohort = task if isinstance(task, DocumentTask) else paired.task_source
        trials = resolve_trial_ids(params.trial_set, cohort, python_conditions=task.condition_ids)
        assert isinstance(trials, tuple)
        execution = replace(paired.execution, model_outputs=tuple(
            output for output in paired.rollout_outputs if kept(output.key)
        ))
        scorer = RolloutScorer(execution, paired.objective, params.seed, trials, places=places)
    except ValueError as error:
        raise CannotRun("/params/trial_set", str(error)) from error
    return ResolvedRollout(paired, variant, source_pair, scorer, chosen, kept)


def prepare_rollout(
    source: ResolvedTrainBinding, checkpoint: PublishedTrainingCheckpoint, params: RolloutParameters,
    *, kept: Callable[[str], bool], objective_override: ObjectiveDocument | None = None,
) -> PreparedRollout:
    from feedbax.host.method_checkpoint import read_method_checkpoint
    from feedbax.contracts.request_specs import DocumentTrainingRequestSpec

    documents = source.spec.trial_documents
    request = source.canonical_request
    if request is None:
        raise CannotRun("/inputs/subject", "Managed Evaluate needs an authored Train checkpoint.")
    registry = load_application().bundle
    store = ImmutableArtifactBlobProvider(source.manifest_root)
    slot = read_method_checkpoint(
        checkpoint.checkpoint_root, checkpoint.pointer, components=registry.components, model_store=store,
    ).model
    authored = read_success_request(
        RequestObject(id=source.request_id, object=request.request, documents=request.documents), store.get_object,
    ).spec
    if not isinstance(authored, DocumentTrainingRequestSpec) or authored != source.spec:
        raise CannotRun("/inputs/subject", "Managed Evaluate needs an authored Train checkpoint.")
    return _prepare_model_rollout(
        documents, params, slot, checkpoint.completed_updates,
        seed=authored.seed or 0, kept=kept, registry=registry, objective_override=objective_override,
        source_driver=train_input_driver(authored, registry),
    )


def _prepare_model_rollout(
    documents: TrialDocuments, params: RolloutParameters, slot: SemanticModelSlot, coordinate: int,
    *, seed: int, kept: Callable[[str], bool], registry: ApplicationRegistryBundle,
    objective_override: ObjectiveDocument | None = None, source_driver: InputDriver | None = None,
) -> PreparedRollout:
    documents = documents.product_documents()
    initial = InitialModelSource(document=documents.model, seed=seed)
    return _prepare_weighted_rollout(
        initial, documents.task_source, documents.objective, documents.input_bindings,
        params, slot, kept=kept, registry=registry, coordinate=coordinate, objective_override=objective_override,
        source_driver=source_driver,
    )


def _prepare_weighted_rollout(
    initial: InitialModelSource, task_source: TaskSource,
    objective: ObjectiveDocument | None, input_bindings: dict[str, str | None],
    params: RolloutParameters, slot: SemanticModelSlot, *, kept: Callable[[str], bool],
    registry: ApplicationRegistryBundle, coordinate: int | None = None, imported_subject_sha256: str | None = None,
    synthesized_source: SynthesizedModelSource | None = None,
    objective_override: ObjectiveDocument | None = None,
    source_driver: InputDriver | None = None,
) -> PreparedRollout:
    imported = imported_subject_sha256 is not None
    resolved = resolve_rollout(
        initial, task_source, objective, None if imported else slot.graph, params, kept=kept, registry=registry,
        model_assets=slot.provider, input_bindings=input_bindings, objective_override=objective_override,
        source_driver=source_driver,
    )
    paired, variant, source_pair = resolved.paired, resolved.variant, resolved.source_pair
    source_type = ImportedModelWeights if imported else CheckpointModelSource
    source = synthesized_source or source_type(tree=slot.tree, encoding=slot.encoding, initial=initial)
    restored = reconstruct_model(
        source, registry=registry, artifacts=slot.provider, template=source_pair.resolution,
        variant=None if paired is source_pair else paired.resolution, source_overrides=variant.source_overrides,
        slot=slot,
    )
    if isinstance(restored, tuple):
        problem = restored[0]
        subject_path = (
            ("inputs", "subject", "checkpoint") if coordinate is not None else ("inputs", "subject")
        )
        raise CannotRun(json_pointer((*subject_path, *problem.path)), problem.reason)
    model, task = rollout_semantics(
        restored.resolved.graph, restored.resolved.key_schedule, paired.task_source,
        paired.execution.input_bindings, variant.source_overrides,
    )
    replicas = ()
    if len(restored.replica_ids) > 1 or imported_subject_sha256 is not None:
        replicas = tuple(zip(restored.replica_ids, restored.graphs, strict=True))
    if imported_subject_sha256 is not None:
        member = ResolvedInitialRollout(
            initial_model=imported_subject_sha256, model=model, task=task, trials=resolved.scorer.trials,
            replica_ids=restored.replica_ids,
        )
    elif synthesized_source is not None:
        member = ResolvedSynthesizedRollout(
            model_tree=source.tree.descriptor.sha256, model=model, task=task, trials=resolved.scorer.trials,
        )
    else:
        assert coordinate is not None
        member = ResolvedRolloutMember(
            coordinate=coordinate, model_tree=slot.tree.descriptor.sha256, model=model, task=task, trials=resolved.scorer.trials,
            replica_ids=restored.replica_ids if replicas else (),
        )
    return _prepared_rollout(
        resolved, restored.graphs[0], member, params, slot=slot, replicas=replicas,
    )


def _prepare_initial_rollout(
    refs: dict[str, ContentRef], params: RolloutParameters,
    *, kept: Callable[[str], bool], registry: ApplicationRegistryBundle, store: ImmutableArtifactBlobProvider,
) -> PreparedRollout:
    from feedbax.contracts.task_document import PythonTaskSelection, TaskDocument

    source = read_document_input(refs["subject"], store)
    task = read_document_input(refs["task"], store)
    objective = read_document_input(refs["objective"], store) if "objective" in refs else None
    assert isinstance(task, (TaskDocument, PythonTaskSelection))
    assert objective is None or isinstance(objective, ObjectiveDocument)
    if isinstance(source, ImportedModelSource):
        from feedbax.host.model_checkpoint import SemanticModelSlot

        model = decode_imported_model_document(store.get_object(source.model))
        slot = SemanticModelSlot.open_store(store, source.weights, source.encoding, components=registry.components)
        return _prepare_weighted_rollout(
            InitialModelSource(document=model), task, None, params.input_bindings,
            params, slot, kept=kept, registry=registry, imported_subject_sha256=refs["subject"].sha256, objective_override=objective,
        )
    assert isinstance(source, InitialModelSource)
    resolved = resolve_rollout(
        source, task, None, None, params, kept=kept, registry=registry, model_assets=store,
        input_bindings=params.input_bindings, objective_override=objective,
    )
    paired, variant = resolved.paired, resolved.variant
    executable = paired.executable
    model, effective_task = rollout_semantics(
        executable.resolved.graph, executable.resolved.key_schedule, paired.task_source,
        paired.execution.input_bindings, variant.source_overrides,
    )
    member = ResolvedInitialRollout(
        initial_model=refs["subject"].sha256, model=model, task=effective_task, trials=resolved.scorer.trials,
    )
    return _prepared_rollout(resolved, executable.graph, member, params)


def _prepared_rollout(
    resolved: ResolvedRollout, graph: Graph,
    member: ResolvedRolloutMember | ResolvedInitialRollout | ResolvedSynthesizedRollout,
    params: RolloutParameters, *, slot: SemanticModelSlot | None = None,
    replicas: tuple[tuple[str, Graph], ...] = (),
) -> PreparedRollout:
    from feedbax.runtime.raw_state import StateLayoutError, bind_raw_state

    paired, variant = resolved.paired, resolved.variant
    try:
        layout = bind_raw_state(graph, paired.executable.resolved.graph, kept=resolved.kept)
    except StateLayoutError as error:
        raise CannotRun(error.path, str(error)) from error
    return PreparedRollout(
        paired, variant, graph, layout, resolved.scorer, slot, member,
        None if resolved.objective is None else rollout_objective_sha256(resolved.objective),
        paired is not resolved.source_pair, resolved.kept, replicas,
    )


def _prepare_stored_rollout(
    store: ImmutableArtifactBlobProvider, model: Product, spec: DocumentTrainingRequestSpec, params: RolloutParameters,
    coordinate: int, *, kept: Callable[[str], bool], registry: ApplicationRegistryBundle,
    objective_override: ObjectiveDocument | None = None,
) -> PreparedRollout:
    from feedbax.host.model_checkpoint import SemanticModelSlot

    tree = success_content_ref(model.content)
    if not isinstance(tree, ContentTreeRef):
        raise ValueError("Evaluate checkpoint model requires a retained content tree")
    slot = SemanticModelSlot.open_store(
        store, tree, SemanticModelEncoding.model_validate(model.descriptor), components=registry.components,
    )
    return _prepare_model_rollout(
        spec.trial_documents, params, slot, coordinate, seed=spec.seed or 0, kept=kept, registry=registry,
        source_driver=train_input_driver(spec, registry), objective_override=objective_override,
    )


def _prepare_synthesized_rollout(
    store: ImmutableArtifactBlobProvider, source: SynthesizedModelSource, documents: TrialDocuments,
    params: RolloutParameters, *, kept: Callable[[str], bool], registry: ApplicationRegistryBundle,
    objective_override: ObjectiveDocument | None = None,
) -> PreparedRollout:
    from feedbax.host.model_checkpoint import SemanticModelSlot

    documents = documents.product_documents()
    slot = SemanticModelSlot.open_store(store, source.tree, source.encoding, components=registry.components)
    return _prepare_weighted_rollout(
        source.initial, documents.task_source, documents.objective, documents.input_bindings, params, slot,
        kept=kept, registry=registry, synthesized_source=source, objective_override=objective_override,
    )


def rollout_fields(
    prepared: PreparedRollout, params: RolloutParameters, update_axis: UpdateAxis | None,
) -> EvaluationFields:
    """The fields a run of ``prepared`` records."""
    from feedbax.execution.evaluation_fields import declare_evaluation_fields
    from feedbax.contracts.task_document import TaskDocument

    paired, variant = prepared.paired, prepared.variant
    return declare_evaluation_fields(
        paired.execution.task, STATES_SCHEMA, update_axis,
        documented_task=variant.task if isinstance(variant.task, TaskDocument) else None,
        trials=prepared.member.trials, objective=paired.objective,
        places=prepared.scorer.places, scope=paired.signal_scope,
        model_states=tuple(value.field for value in prepared.layout.values), model_outputs=paired.rollout_outputs,
    ).narrowed(prepared.kept)


def rollout_dataset(
    prepared: PreparedRollout, evaluated: TrialEvaluation, params: RolloutParameters,
    *, update_axis: UpdateAxis | None = "checkpoint",
) -> Dataset:
    import jax
    import numpy as np

    from feedbax.contracts.authored_canonical import canonical_sha256
    from feedbax.contracts.rollout_dataset import term_field
    from feedbax.dataset import Dataset, Variable
    from feedbax.persistence.evaluation_trial_records import trial_dataset_fields
    from feedbax.contracts.task_document import TaskDocument

    paired, variant, graph = prepared.paired, prepared.variant, prepared.graph
    effective_graph = paired.executable.resolved.graph
    slot, layout = prepared.slot, prepared.layout
    assert evaluated.history is not None
    leading = rollout_leading(update_axis)
    document = variant.task if isinstance(variant.task, TaskDocument) else None
    declaration = rollout_fields(prepared, params, update_axis)

    variables, state_coordinates = {}, {}
    if layout.values:
        history = jax.tree.map(np.asarray, evaluated.history)
        n_trials = evaluated.trials.epochs.starts.shape[0]
        trials = [jax.tree.map(itemgetter(i), history) for i in range(n_trials)]
        variables, state_coordinates = layout.dataset_fields(trials, axes=(*leading, "trial"))
    if evaluated.objective is not None:
        for name, term in evaluated.objective.terms.items():
            if not np.isfinite(term.value):
                raise FloatingPointError(f"Nonfinite objective value at {name}")
            value, coverage = term_field("terms", name), term_field("coverage", name)
            variables[value] = declaration.variable(value, term.value, leading)
            variables[coverage] = declaration.variable(coverage, term.covered, leading)
        variables["objective/total"] = declaration.variable("objective/total", evaluated.objective.loss, leading)
        if declaration.kept("objective/trial_loss"):
            variables["objective/trial_loss"] = declaration.variable(
                "objective/trial_loss", evaluated.objective.trial_losses, leading,
            )
    recorded_outputs = prepared.scorer.execution.model_outputs
    trial_fields, trial_coordinates, record_layout = trial_dataset_fields(
        paired.execution.task, evaluated, layout, declaration=declaration, leading=leading, document=document,
        observation_origins=_kept_observations(declaration, paired.execution.observation_origins, layout),
        model_outputs=recorded_outputs,
        places=prepared.scorer.places,
    )
    variables.update(trial_fields)
    state_coordinates.update(trial_coordinates)
    time = np.arange(paired.execution.task.n_steps + 1, dtype=np.float64) * graph.period_seconds
    variation = params.condition_id()
    attrs = {
        "state_sampling": "reset_and_post_transition",
        "state_lifetime": "trial",
        "trial_record": record_layout.model_dump(mode="json"),
    }
    attrs["source_graph_sha256"] = sha256(
        canonical_json_v2_bytes((slot.graph if slot is not None else effective_graph).model_dump(mode="json"))
    ).hexdigest()
    if prepared.varied:
        attrs.update({
            "effective_graph_sha256": canonical_sha256({
                "resolved_graph": paired.executable.resolved.resolved_sha256,
                "model_values": slot.tree.descriptor.sha256 if slot is not None else prepared.member.initial_model,
                "source_overrides": variant.source_overrides,
            }),
            "effective_task_sha256": sha256(
                canonical_json_v2_bytes(variant.task.model_dump(mode="json"))
            ).hexdigest(),
            "variation_sha256": variation,
        })
    coordinate_values = {
        "condition": np.asarray([variation]),
        "trial": np.asarray(prepared.member.trials),
        "state_time": time,
        "transition_start": time[:-1],
        "transition_end": time[1:],
    }
    if update_axis is not None:
        assert isinstance(prepared.member, ResolvedRolloutMember)
        coordinate_values[update_axis] = np.asarray([prepared.member.coordinate])
    coordinates = {
        name: Variable.from_field(
            coordinate_values[name], descriptor.model_copy(update={"dtype": None}), descriptor.dims,
        )
        for name, descriptor in declaration.clock.items()
    }
    dataset = Dataset.from_arrays(
        variables,
        coords=coordinates | state_coordinates,
        attrs=attrs,
        schema_id=STATES_SCHEMA,
    )
    declaration.verify(dataset)
    return dataset


def _kept_observations(
    declaration: EvaluationFields, origins: tuple[tuple[str, str], ...], layout: RawStateLayout,
) -> tuple[tuple[str, str], ...]:
    """The Objective's observations a run records: of a kept state, or as a kept output."""
    states = {
        model_state_address(value.field.key).to_text() for value in layout.values
        if value.field.key.startswith("/v1/model/state/")
    }
    return tuple(
        (operand, origin) for operand, origin in origins
        if origin in states or semantic_key("model", "output", (), origin) in declaration.stored_variables
    )


def _record_rollouts(
    prepared: PreparedRollout, computation: EvaluationComputation, block: Mapping[str, int] | None,
) -> None:
    """Record, without compiling or running them, the calls of a rollout run in blocks of `block` elements of each
    dimension, or whole."""
    from feedbax.mapped_call import prepare

    kernel = prepared.scorer.kernel(capture_state=prepared.layout.capture)
    with numerical_work():
        call = kernel.call(_replica_graphs(prepared))
        mapped = prepare(call)
        static = kernel.static(call)
        coordinate = _coordinate(prepared)
        reads = []
        for planned in mapped.blocks(block or mapped.sizes):
            computation.observe(coordinate, planned, static)
            reads.append(block_slot(coordinate, planned.elements))
        computation.observe_reductions(coordinate, mapped, tuple(reads))


def _rollouts(
    prepared: PreparedRollout, params: RolloutParameters, stopped: Callable[[], bool],
    *, update_axis: str | None, computation: EvaluationComputation, executables: RolloutExecutables,
    kernel: RolloutKernel | None = None, admission: Admission | None = None,
):
    """Evaluate every replicate and trial of one checkpoint in as few calls as `admission`'s memory allows, or in one
    call when there is no admission; None when stopped."""
    from feedbax.mapped_call import Ran, Refused, prepare

    if kernel is None:
        kernel = prepared.scorer.kernel(capture_state=prepared.layout.capture)
    graphs = _replica_graphs(prepared)
    coordinate = _coordinate(prepared)
    reads = []
    with numerical_work():
        call = kernel.call(graphs)
        mapped = prepare(call, compile=executables.compile)
        static = kernel.static(call)

        def observe(block):
            computation.observe(coordinate, block, static)
            reads.append(block_slot(coordinate, block.elements))

        ran = (
            admission.run(mapped, observe=observe, stopped=stopped) if admission is not None
            else mapped.run(mapped.need, observe=observe, stopped=stopped)
        )
    if isinstance(ran, Refused):
        raise MemoryRefused(ran)
    if not isinstance(ran, Ran) or stopped():
        return None
    computation.observe_reductions(coordinate, mapped, tuple(reads))
    if admission is not None:
        append(current_delivery().event_log, "memory_use", {"predicted": ran.predicted, "measured": ran.measured})
    results = tuple(
        _replica_product(prepared, graph, evaluated, params, update_axis)
        for graph, evaluated in zip(graphs, kernel.evaluations(ran, len(graphs)), strict=True)
    )
    return _rollout_product(prepared, results, update_axis)


def _replica_graphs(prepared: PreparedRollout) -> tuple[Graph, ...]:
    return tuple(graph for _, graph in prepared.replicas) or (prepared.graph,)


def _coordinate(prepared: PreparedRollout) -> int | None:
    return prepared.member.coordinate if isinstance(prepared.member, ResolvedRolloutMember) else None


def _replica_product(prepared, graph, evaluated, params, update_axis):
    dataset = rollout_dataset(replace(prepared, graph=graph), evaluated, params, update_axis=update_axis)
    return dataset, None if evaluated.objective is None else float(evaluated.objective.loss)


def _rollout_product(prepared, results, update_axis):
    datasets, totals = zip(*results, strict=True)
    if len(datasets) > 1:
        from feedbax.dataset_replicates import stack_replicates

        dataset = stack_replicates(tuple(replica for replica, _ in prepared.replicas), datasets, after=update_axis)
    else:
        (dataset,) = datasets
    summaries = [total for total in totals if total is not None]
    return dataset, sum(summaries) / len(summaries) if summaries else None, prepared.member, prepared.objective


def _checkpoint_dataset(datasets, *, axis="checkpoint"):
    """Concatenate singleton rollout datasets along their existing checkpoint axis."""
    if len(datasets) == 1:
        return datasets[0]
    import numpy as np

    from feedbax.dataset import Dataset, Variable

    descriptors = [dataset.descriptor.model_copy(deep=True) for dataset in datasets]
    base = descriptors[0]
    member_graphs = [descriptor.attrs.pop("effective_graph_sha256", None) for descriptor in descriptors]
    if any(descriptor != base for descriptor in descriptors[1:]):
        raise CannotRun("/inputs/subject/checkpoint", "selected checkpoints have different dataset layouts")

    def join(name, field):
        values = [dataset.data(name) for dataset in datasets]
        if axis in field.dims:
            if any(value.dtype != values[0].dtype for value in values[1:]):
                raise CannotRun("/inputs/subject/checkpoint", f"selected checkpoints differ in dtype for {name}")
            array = np.concatenate(values, axis=field.dims.index(axis))
        else:
            if any(not np.array_equal(value, values[0]) for value in values[1:]):
                raise CannotRun("/inputs/subject/checkpoint", f"selected checkpoints differ in coordinate {name}")
            array = values[0]
        return Variable.from_field(array, field, field.dims)

    coords = {name: join(name, field) for name, field in base.coords.items()}
    if any(graph is not None for graph in member_graphs):
        coords["effective_graph_sha256"] = Variable(np.asarray(member_graphs), (axis,))
    return Dataset.from_arrays(
        {name: join(name, field) for name, field in base.variables.items()},
        coords=coords, attrs=base.attrs, schema_id=base.schema_id,
    )


def _empty_update_dataset(params: RolloutParameters) -> Dataset:
    import numpy as np

    from feedbax.dataset import Dataset, Variable

    return Dataset.from_arrays({}, coords={
        "update": Variable(np.empty(0, dtype=np.int64), ("update",)),
    }, schema_id=STATES_SCHEMA)


def _series_dataset(
    members, binding, params, stop, *, update_axis, job_id, store, opened: ExitStack,
    computation: EvaluationComputation,
):
    points = {}
    if "live_evaluation_points" in binding:
        pinned = [source.pointer for source in HeldTrainSubject.model_validate(binding["held"]).checkpoints]
        for raw in binding["live_evaluation_points"]:
            point = BoundLiveEvaluationPoint.model_validate(raw)
            if (
                point.evaluation_job_id != job_id
                or point.checkpoint not in pinned
                or point.checkpoint.completed_updates in points
            ):
                raise ValueError("Live Evaluate point differs from its settled checkpoint binding.")
            points[point.checkpoint.completed_updates] = point

    from feedbax.mapped_call import Admission

    datasets, summaries, resolved_members, objectives = [], [], [], set()
    prepared = None
    executables, admission = RolloutExecutables(), Admission()
    with progress.counting(len(members)) if len(members) > 1 else nullcontext() as checkpoints:
        for coordinate, prepare in members:
            if stop.exists():
                return None
            with numerical_work():
                prepared = prepare()
            delivery = points.get(coordinate)
            if delivery is not None and isinstance(point := delivery.result, ScoredEvaluationPoint):
                from feedbax.persistence.live_evaluate import read_live_evaluation_evidence

                if point.member != prepared.member or point.objective != prepared.objective:
                    raise ValueError("Live Evaluate point differs from its resolved scientific binding.")
                evidence = read_live_evaluation_evidence(store, delivery)
                recorded = evidence.trace.computation or evidence.trace.computation_unavailable
                assert recorded is not None
                computation.inherit(recorded)
                set_execution_prefix(point.evidence)
                dataset, summary = _scored_product(opened, store, point, coordinate, params)
                member, objective = point.member, point.objective
            else:
                result = _rollouts(
                    prepared, params, stop.exists, update_axis=update_axis,
                    computation=computation, executables=executables, admission=admission,
                )
                if result is None:
                    return None
                dataset, summary, member, objective = result
            datasets.append(dataset)
            if summary is not None:
                summaries.append(summary)
            resolved_members.append(member)
            objectives.add(objective)
            if checkpoints is not None:
                checkpoints.advance()
    if stop.exists():
        return None
    dataset, summary, effective = _series_product(datasets, summaries, resolved_members, objectives, params, update_axis)
    outputs = (
        rollout_fields(prepared, params, update_axis).outputs(dataset) if prepared is not None else {"summary": dataset}
    )
    return outputs, summary, effective


def _scored_product(opened, store, point, coordinate, params):
    from feedbax.dataset_replicates import replicate_ids

    store.verify_object(point.states.object_ref)
    dataset = opened.enter_context(open_stored_dataset(store, point.states))
    if (
        point.member.coordinate != coordinate
        or dataset.descriptor.schema_id != STATES_SCHEMA
        or dataset.data("update").tolist() != [coordinate]
        or dataset.data("trial").tolist() != list(point.member.trials)
        or (replicate_ids(dataset) or ()) != point.member.replica_ids
    ):
        raise ValueError("Live Evaluate dataset differs from its resolved inputs.")
    totals = dataset.data("objective/total").reshape(-1).tolist()
    if len(totals) != (len(point.member.replica_ids) or 1):
        raise ValueError("Live Evaluate dataset differs from its expected replica count.")
    summary = sum(totals) / len(totals)
    if summary != point.total:
        raise ValueError("Live Evaluate summary differs from its durable dataset.")
    return dataset, summary


def _series_product(datasets, summaries, resolved_members, objectives, params, update_axis):
    if len(objectives) > 1:
        raise CannotRun("/inputs/subject/checkpoint", "selected checkpoints have different Objectives")
    dataset = _checkpoint_dataset(datasets, axis=update_axis) if datasets else _empty_update_dataset(params)
    summary = {"objective/total": sum(summaries) / len(summaries)} if summaries else {}
    effective = ResolvedRolloutBinding(
        members=tuple(resolved_members), seed=params.seed, trial_policy=params.trial_policy,
        objective=objectives.pop(),
    ) if resolved_members else None
    return dataset, summary, effective


def _replay_preparations(
    receipt: Success, store: ImmutableArtifactBlobProvider,
) -> Iterator[PreparedRollout]:
    from feedbax.persistence.checkpoint_publication import model_product, read_retained_checkpoint
    from feedbax.persistence.evaluation_subject import terminal_train_subject_at

    decoded = read_effective_request(receipt, store.get_object)
    _, params, subject = decode_rollout_request(decoded.id, store.get_object(receipt.request.object))
    registry = load_application().bundle
    kept = frozenset(product.name for product in receipt.products["states"]).__contains__
    if isinstance(subject, ContentRef):
        refs = initial_evaluation_references(decoded.inputs)
        yield _prepare_initial_rollout(refs, params, kept=kept, registry=registry, store=store)
        return
    objective_override = read_evaluation_objective(decoded, store)
    (bound,) = receipt.inputs["subject"]
    if is_synthesized_model_product(subject):
        if bound.selection is None:
            raise ValueError("Evaluate receipt lacks its exact Synthesize model selection.")
        synthesized, producer, _ = read_synthesized_model(store, bound.selection.receipt, subject)
        yield _prepare_synthesized_rollout(
            store, synthesized, producer.trial_documents, params, kept=kept, registry=registry,
            objective_override=objective_override,
        )
        return
    source = bound.evaluation_subject
    if source is None:
        raise ValueError("Evaluate receipt lacks its exact retained checkpoint subject")
    if source.terminal_checkpoint is not None:
        if source.terminal_receipt is None:
            raise ValueError("Terminal Evaluate subject lacks its exact Train success")
        pin = terminal_train_subject_at(store, source.terminal_receipt, source.producer.id)
        train, spec = read_terminal_train_subject(store, pin, source.producer.id)
        if train.continuation is None or train.continuation.provenance != source.terminal_checkpoint:
            raise ValueError("Retained Train success names a different checkpoint")
        yield _prepare_stored_rollout(
            store, pin.model, spec, params, train.continuation.clock.completed_updates, kept=kept, registry=registry,
            objective_override=objective_override,
        )
        return
    for publication in source.checkpoints:
        checkpoint, spec = read_retained_checkpoint(store, publication, source.producer)
        yield _prepare_stored_rollout(
            store, model_product(checkpoint), spec, params, checkpoint.clock.completed_updates, kept=kept,
            registry=registry, objective_override=objective_override,
        )


def check_evaluate(replay: ResultReplay) -> ValidityCheckEvidence:
    """Re-lower the successful receipt's exact frozen rollout inputs."""
    from feedbax.contracts.computation_validity import ComputationDifferent, ComputationTrace, ComputationUnconfirmable
    from feedbax.contracts.receipt_validity import CheckOutcome, ValidityCheckEvidence
    from feedbax.persistence.effective_success import SuccessView
    from feedbax.persistence.evidence import read_result_evidence
    from feedbax.validity.computation import UnrecordableArguments, compare_computation

    code = None
    if "code" in replay.checks:
        store = ImmutableArtifactBlobProvider(replay.store_root)
        receipt = SuccessView(store).read_owned_success(replay.receipt).receipt
        if receipt.request.id != replay.request_id or not replay.request_id.startswith("evaluate:"):
            raise ValueError("Validity check names a different Evaluate receipt")
        evidence = read_result_evidence(store, receipt)
        former = evidence.trace.computation if evidence is not None else None
        present = EvaluationComputation()
        try:
            for prepared in _replay_preparations(receipt, store):
                _record_rollouts(
                    prepared, present,
                    block_sizes(former, _coordinate(prepared)) if isinstance(former, ComputationTrace) else None,
                )
        except CannotRun as error:
            code = CheckOutcome(outcome="different", detail=str(error))
        except UnrecordableArguments as error:
            code = CheckOutcome(outcome="unavailable", detail=str(error))
        else:
            replayed = present.snapshot()
            if isinstance(replayed, ComputationUnavailable):
                code = CheckOutcome(outcome="unavailable", detail=replayed.detail)
            elif former is None or replayed is None:
                code = CheckOutcome(outcome="unavailable", detail="Evaluate has no comparable lowered execution")
            else:
                comparison = compare_computation(former, replayed, read_blob=store.get_object)
                if isinstance(comparison, ComputationDifferent):
                    code = CheckOutcome(outcome="different", changes=comparison.changes)
                elif isinstance(comparison, ComputationUnconfirmable):
                    code = CheckOutcome(outcome="unavailable", detail=comparison.reason)
                else:
                    code = CheckOutcome(outcome="equal")
    environment = (
        CheckOutcome(outcome="unavailable", detail="Evaluate has no qualified environment comparison profile")
        if "environment" in replay.checks else None
    )
    return ValidityCheckEvidence(code=code, environment=environment)


def _bound_members(
    store: ImmutableArtifactBlobProvider, model: Pinned, binding: dict, subject, params: RolloutParameters, *,
    kept: Callable[[str], bool], registry: ApplicationRegistryBundle, objective_override: ObjectiveDocument | None,
):
    """What an Evaluate of a Train's or a Synthesize's Model rolls out, from its delivered model: each member's
    coordinate with the call that opens it, the Trains it read, its provenance and its Model's origin. A member
    whose bytes are gone is refused as `output_unreadable`."""
    producer, selection = model.producer, model.selection
    match selection:
        case Synthesized(receipt, key) if key is not None:
            assert isinstance(subject, ProductRef)
            with opening(producer, subject.role):
                source, synthesizer, success = read_synthesized_model(store, receipt, subject)
            origin = SynthesizedModelOrigin(kind="synthesized", key=key, job_id=success.attempt, request_id=producer)
            members = ((None, _opened(producer, subject.role, partial(
                _prepare_synthesized_rollout, store, source, synthesizer.trial_documents, params, kept=kept,
                registry=registry, objective_override=objective_override,
            ))),)
            return members, [], SynthesizedSubjectBinding(receipt=receipt, key=key).provenance(origin), origin
        case Held(held):
            from feedbax.persistence.checkpoint_publication import model_product, read_retained_checkpoint

            pinned = []
            for publication in held.checkpoints:
                output = f"checkpoint/{publication.pointer.completed_updates}"
                with opening(producer, output):
                    checkpoint, authored = read_retained_checkpoint(store, publication, held.producer)
                coordinate = checkpoint.clock.completed_updates
                pinned.append((coordinate, _opened(producer, output, partial(
                    _prepare_stored_rollout, store, model_product(checkpoint), authored, params, coordinate,
                    kept=kept, registry=registry, objective_override=objective_override,
                ))))
            train, provenance = held_train_provenance(held, evaluation_checkpoint_coordinates(subject), store)
            if "live_evaluation_points" in binding:
                provenance.metadata["live_evaluation_points"] = live_points_metadata(binding)
            return tuple(pinned), train, provenance, None
        case Terminal(pin):
            selected, selected_params, best = subject, params, None
            if isinstance(subject, BestRank):
                chosen = subject.candidates[best_bound_rank(subject, binding, store=store)]
                selected, selected_params = chosen.reference, params.for_best_candidate(chosen.key)
                best = best_rank_metadata(subject, binding)
            if not isinstance(selected, ProductRef) or not isinstance(selected.select, LastMember):
                raise ValueError("Store terminal subject requires an authored last checkpoint")
            with opening(producer, selected.role):
                source, authored = read_terminal_train_subject(store, pin, selected.request_id)
            occurrence = source.continuation
            assert occurrence is not None
            coordinate = occurrence.clock.completed_updates
            members = ((coordinate, _opened(producer, selected.role, partial(
                _prepare_stored_rollout, store, pin.model, authored, selected_params, coordinate,
                kept=kept, registry=registry, objective_override=objective_override,
            ))),)
            train, provenance = terminal_train_provenance(pin, source)
            if best is not None:
                provenance.metadata["best_rank"] = best
            return members, train, provenance, None
        case _:
            raise ValueError("Evaluate binding names no Train subject")


def _opened[T](producer: str, output: str, prepare: Callable[[], T]) -> Callable[[], T]:
    """``prepare``, which opens ``producer``'s ``output``, refused as `output_unreadable` when its bytes are gone."""
    def call() -> T:
        with opening(producer, output):
            return prepare()
    return call


@directory_operation()
def main(argv: Sequence[str]) -> int:
    delivery = current_delivery()
    events = _Events(delivery.event_log)
    try:
        events.phase("binding")
        if argv:
            raise ValueError("Evaluate accepts the authored Host input document.")
        job_id = delivery.job_id
        stop = delivery.stop_file
        request = strict_model_validate_json(BoundEvaluationJobInput, delivery.input.read_bytes())
        store = ImmutableArtifactBlobProvider(request.manifest_root)
        computation = EvaluationComputation()
        record_computation(computation.snapshot)
        raw_request = store.get_object(request.canonical_request.request)
        _, params, subject = decode_rollout_request(request.request_id, raw_request)
        decoded = decode_evaluation_request(raw_request)
        events.phase("restoring")
        kept = partial(produced, request.produces)
        registry = load_application().bundle
        loaded_model = None
        model_origin = None
        objective_override = None if isinstance(subject, ContentRef) else read_evaluation_objective(decoded, store)
        if isinstance(subject, ContentRef):
            binding = {}
            refs = initial_evaluation_references(decoded.inputs)
            loaded_model, _ = verified_imported_subject(store, subject)
            model_origin = LoadedModelOrigin(kind="loaded") if loaded_model is not None else InitialModelOrigin(kind="initial")
            members = ((None, partial(_prepare_initial_rollout, refs, params, kept=kept, registry=registry, store=store)),)
            train, provenance = [], initial_evaluation_provenance(refs)
        else:
            inputs = read_bound_inputs()
            if not isinstance(model := inputs.model, Pinned):
                raise CompletionFileError("An Evaluate of a Train or Synthesize reads a pinned Model.")
            binding = subject_binding(inputs)
            members, train, provenance, model_origin = _bound_members(
                store, model, binding, subject, params, kept=kept, registry=registry,
                objective_override=objective_override,
            )
        events.phase("running")
        is_series = isinstance(subject, ProductRef) and isinstance(subject.select, UpdateSeriesMember)
        with ExitStack() as opened:
            result = _series_dataset(
                members, binding, params, stop,
                update_axis=rollout_update_axis(subject),
                job_id=job_id, store=store, opened=opened, computation=computation,
            )
            if result is None or stop.exists():
                return events.result(_Result("stopped"))
            outputs, summary, effective = result
            effective_metadata = {}
            if is_series:
                effective_metadata["placement"] = "live" if "live_evaluation_points" in binding else "ordinary"
            events.phase("finalizing")
            scratch = ImmutableArtifactBlobProvider(delivery.scratch)
            held = {
                name: hold_dataset(store, scratch, output, job_id) for name, output in outputs.items()
                if custody(request.produces, name) is Custody.NOT_KEPT
            }
            with store._exclusive_lock():
                refs = {name: publish_dataset(store, output) for name, output in outputs.items() if name not in held}
                resolved = (
                    store.store_object(canonical_json_v2_bytes(effective.model_dump(mode="json")))
                    if effective is not None else None
                )
                manifest = EvaluationRunManifest(
                    id=evaluation_manifest_id(job_id),
                    status="completed",
                    request=request.canonical_request.request,
                    resolved_binding=resolved,
                    input_training_runs=train,
                    loaded_model=loaded_model,
                    model_origin=model_origin,
                    provenance=provenance,
                    artifacts=[
                        states_artifact(name, refs[name]) if name in refs else states_artifact(name, *held[name])
                        for name in outputs
                    ],
                    summary_metrics=summary,
                    metadata=effective_metadata,
                )
                manifest_ref = store.bind_manifest(
                    manifest.kind, manifest.id, manifest.model_dump_json(exclude_none=True).encode(),
                )
                stage_outputs(
                    store, job_id, manifest_ref.object, *(ref.object_ref for ref in refs.values()),
                    *((resolved,) if resolved is not None else ()),
                )
        receipt = JobReceipt(manifest_id=manifest.id, manifest_sha256=manifest_ref.object.sha256)
        return events.result(_Result("succeeded", receipt=receipt.model_dump(mode="json")))
    except CannotRun as error:
        return events.result(_Result("failed", error={
            "code": "cannot_run", "path": error.path, "phase": events.current_phase,
            "message": str(error),
        }))
    except (Refused, Unreadable) as error:
        return events.result(_Result("failed", error=refused_error(error)))
    except Exception as error:
        return events.result(_Result("failed", error=_error(error, events.current_phase)))
