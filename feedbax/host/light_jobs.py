"""Validate managed light requests and accept their staged Store products."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from hashlib import sha256
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from pydantic import Field, TypeAdapter, field_validator

from feedbax.analysis.report_document import (
    PLOTLY_SCRIPT_NAME, REPORT_HTML_NAME, FigureView, TableView, figure_height, render as render_report,
)
from feedbax.contracts.artifact_custody import (
    ContentObjectRef,
    ContentRetentionTarget,
    ContentTreeRef,
)
from feedbax.contracts.base import StrictModel
from feedbax.contracts.dataset import DATASET_MEDIA_TYPE, DatasetProductRef
from feedbax.contracts.dataset_readers import DatasetInputNames
from feedbax.contracts.effective_success import (
    Bindings,
    BoundMember,
    EvaluationClosure,
    ExcludedProduct,
    LightOrigins,
    NotKeptProduct,
    Products,
    ReceiptProduct,
    RequestObject,
    read_effective_request,
    success_content_ref,
)
from feedbax.contracts.execution_target import AttemptTarget, LOCAL_TARGET
from feedbax.contracts.figure_document import PLOTLY_FIGURE_ROLE, FigureDocument, PlotlyFigureProduct
from feedbax.contracts.model_input import (
    OBJECTIVE_INPUT_MEDIA_TYPE, TASK_INPUT_MEDIA_TYPE, DocumentInput, model_port_reference,
)
from feedbax.contracts.model_checkpoint import MODEL_TREE_MEDIA_TYPE, SemanticModelEncoding
from feedbax.contracts.operation import DatasetPort, ModelPort, OperationDefinition, TaskPort
from feedbax.contracts.request_identity import DecodedRequest
from feedbax.contracts.request_refs import ContentRef, ProductRef, RequestId
from feedbax.contracts.request_specs import (
    AnalysisRequestSpec,
    NumericalSettings,
    RenderRequestSpec,
    ReportRequestSpec,
    SynthesisRequestSpec,
)
from feedbax.contracts.outputs import reads_as_dataset
from feedbax.contracts.strict_json import strict_json_loads
from feedbax.contracts.synthesis import SynthesisMethodExecution
from feedbax.contracts.studio_figure import FigureNames
from feedbax.contracts.table_document import TABLE_ROLE, StoredTableContent, TableDocument, TableProduct
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.content_retention import light_staging_id, read_active_roots
from feedbax.persistence.effective_success import SuccessView
from feedbax.plugins.declarations import DistributionSource, ResolvedDeclaration, missing_declaration

if TYPE_CHECKING:
    from feedbax.analysis.operations import RegisteredOperation
    from feedbax.application.bundle import ApplicationRegistryBundle
    from feedbax.dataset import Dataset
    from feedbax.synthesis.methods import RegisteredSynthesisMethod


type LightDeclaration = ResolvedDeclaration[RegisteredOperation] | ResolvedDeclaration[RegisteredSynthesisMethod]
type LightDefinition = OperationDefinition | SynthesisMethodExecution


class AdmittedDeclaration(StrictModel):
    """The operation or synthesis method a light job was planned and admitted with, as the Host knows it."""

    definition: OperationDefinition | SynthesisMethodExecution
    provider: DistributionSource

    @classmethod
    def of(cls, declaration: LightDeclaration) -> AdmittedDeclaration:
        return cls(definition=declaration.value.definition, provider=declaration.source)

    def require_resolved(self, declaration: LightDeclaration) -> None:
        """Refuse to compute with a declaration other than the admitted one."""
        if AdmittedDeclaration.of(declaration) != self:
            raise ValueError(
                f"Package {self.provider.distribution!r} changed {declaration.key!r} after the step was planned. "
                "Run the step again to use the present code."
            )


class LightDelivery(StrictModel):
    project_id: str
    manifest_root: Path
    request: RequestObject
    retained: dict[RequestId, ContentObjectRef] = Field(default_factory=dict, exclude_if=lambda value: not value)
    excluded: dict[RequestId, ExcludedProduct] = Field(default_factory=dict, exclude_if=lambda value: not value)
    declaration: AdmittedDeclaration | None = Field(default=None, exclude_if=lambda value: value is None)
    """The admitted operation or synthesis method; a Figure or Report delivery has none."""
    input_names: dict[str, DatasetInputNames] = Field(default_factory=dict, exclude_if=lambda value: not value)
    """Current printed names by dataset role, for reader diagnostics."""
    checkpoints: tuple[BoundMember, ...] = Field(default=(), exclude_if=lambda value: not value)
    """The exact checkpoint input's saved updates in requested order, bound by admission through the outputs resolver;
    empty when the input waits on an edge, or the request has none."""
    closure: EvaluationClosure | None = Field(default=None, exclude_if=lambda value: value is None)
    """For a series with updates its Train did not save, the evidence that its lineage will not publish them."""
    keep: bool = Field(default=True, exclude_if=lambda keep: keep)
    """False when the Analyze output is not kept: the worker writes it to its scratch and the Host holds it."""

    @field_validator("manifest_root")
    @classmethod
    def _absolute_manifest_root(cls, value: Path) -> Path:
        if not value.is_absolute():
            raise ValueError("Light delivery requires an absolute manifest root")
        return value


class LightCompletionBindings(StrictModel):
    bindings: tuple[dict, ...]
    origins: LightOrigins


def bound_checkpoints(
    delivery: LightDelivery, bindings: Sequence[Mapping[str, object]],
) -> tuple[tuple[BoundMember, ...], EvaluationClosure | None]:
    """The exact checkpoint input's members and closure: admission's, or else those the Host bound to the input's
    waiting edge."""
    if not bindings:
        return delivery.checkpoints, delivery.closure
    if delivery.checkpoints or len(bindings) != 1:
        raise ValueError("Analyze requires one exact checkpoint binding")
    (binding,) = bindings
    closure = binding["closure"]
    return (
        tuple(BoundMember.model_validate(item) for item in binding["checkpoints"]),
        EvaluationClosure.model_validate(closure) if closure is not None else None,
    )


_PRODUCTS = TypeAdapter(Products)
_ORIGINS = TypeAdapter(LightOrigins)
_PROVIDER = TypeAdapter(DistributionSource)


def resolve_analysis_operation(
    spec: AnalysisRequestSpec, registry: ApplicationRegistryBundle,
) -> ResolvedDeclaration[RegisteredOperation]:
    try:
        operation = registry.operations.resolve(spec.analysis_type)
    except KeyError as error:
        raise ValueError(missing_declaration("operation", spec.analysis_type)) from error
    definition = operation.value.definition
    if operation.key != spec.analysis_type:
        raise ValueError(f"Use the canonical operation key {operation.key!r} in a managed request")
    for port in definition.inputs.values():
        if isinstance(port, TaskPort) and port.task_key is not None:
            task = registry.python_tasks.get(port.task_key)
            if task is None or task.parameters is not operation.value.task_parameters:
                raise ValueError(f"Operation {definition.key!r} requires the declared settings for {port.task_key!r}")
    return operation


def _typed_operation_input(port, members) -> bool:
    if isinstance(port, ModelPort):
        return len(members) == 1 and model_port_reference(members[0].reference)
    if isinstance(port, TaskPort):
        if len(members) != 1:
            return False
        reference = members[0].reference
        return isinstance(reference, ContentRef) and not reference.tree and reference.media_type == TASK_INPUT_MEDIA_TYPE
    return all(_dataset_product(member.reference) for member in members)


def _dataset_product(reference) -> bool:
    """Saved Evaluate states, a Train's metrics, or an operation's dataset."""
    return isinstance(reference, ProductRef) and reads_as_dataset(reference.request_id, reference.role)


def validate_light_request(
    request: DecodedRequest, *, registry: ApplicationRegistryBundle,
    read_document: Callable[[ContentRef], DocumentInput] | None = None,
) -> tuple[str, LightDeclaration | None]:
    """Check declaration and binding metadata before managed dataset delivery."""
    from feedbax.analysis.operation_inputs import require_task_source

    spec = request.spec
    operation = None
    if isinstance(spec, AnalysisRequestSpec):
        operation = resolve_analysis_operation(spec, registry)
    elif isinstance(spec, SynthesisRequestSpec):
        operation = registry.synthesis_methods.record(spec.method)
        if operation.key != spec.method:
            raise ValueError(f"Use the canonical synthesis method key {operation.key!r} in a managed request.")
        settings = operation.value.declaration.settings_model.model_validate(spec.settings)
        if settings.model_dump(mode="json") != spec.settings:
            raise ValueError("Synthesis settings differ from their validated values.")
    output = validate_light_requirements(request, operation.value.definition if operation is not None else None)
    if isinstance(spec, AnalysisRequestSpec) and operation is not None and read_document is not None:
        for role, port in operation.value.definition.inputs.items():
            if isinstance(port, TaskPort):
                reference = request.inputs[role][0].reference
                assert isinstance(reference, ContentRef)
                installed = registry.python_tasks.get(port.task_key) if port.task_key is not None else None
                require_task_source(role, read_document(reference), installed.key if installed else port.task_key)
    if isinstance(spec, AnalysisRequestSpec) and operation is not None and "objective" in request.inputs:
        definition = operation.value.definition
        if "objective" not in definition.inputs:
            params = operation.value.parameter_model.model_validate(spec.params)
            if not definition.requires_objective(params):
                raise ValueError("This operation does not read an Objective with these settings.")
    return output, operation


def validate_light_requirements(request: DecodedRequest, definition: LightDefinition | None) -> str:
    """Validate admitted ports from declaration metadata and authored input references."""
    spec = request.spec
    if isinstance(spec, SynthesisRequestSpec):
        if not isinstance(definition, SynthesisMethodExecution) or definition.key != spec.method:
            raise ValueError("Managed Synthesize requires metadata for its canonical method.")
        if definition.numerical.floating_point_bits != 64 or spec.numerical_settings != NumericalSettings(
            floating_point_bits=64,
        ):
            raise ValueError("Managed Synthesize requires the declared 64-bit environment.")
        if request.inputs.keys() != definition.inputs.keys():
            raise ValueError("Synthesize reads exactly its method's declared Dataset inputs.")
        return "model"
    if isinstance(definition, SynthesisMethodExecution) or definition is not None and not isinstance(spec, AnalysisRequestSpec):
        raise ValueError("Only managed Analyze accepts operation metadata.")
    objective_input = False
    if isinstance(spec, AnalysisRequestSpec):
        if definition is None or definition.key != spec.analysis_type:
            raise ValueError("Managed Analyze requires metadata for its canonical operation.")
        roles = set(definition.inputs)
        objective_input = (
            definition.objective_requirement is not None and "objective" in request.inputs and "objective" not in roles
        )
        if objective_input:
            roles.add("objective")
        (output,) = definition.outputs
    elif isinstance(spec, RenderRequestSpec):
        if isinstance(spec.document, TableDocument):
            roles = (spec.document.dataset,)
            output = TABLE_ROLE
        else:
            roles = spec.document.data
            output = PLOTLY_FIGURE_ROLE
    elif isinstance(spec, ReportRequestSpec):
        roles = spec.document.product_roles
        output = "report"
    else:
        raise ValueError("Expected a registered operation, dataset Figure, or Report document")
    if spec.numerical_settings != NumericalSettings():
        raise ValueError("Managed operation, Figure and Report requests require default numerical settings")

    if request.inputs.keys() != set(roles):
        raise ValueError("Managed light inputs must match the declared roles")
    for role, members in request.inputs.items():
        if not members:
            raise ValueError(f"Managed light input {role!r} requires a member")
        if objective_input and role == "objective":
            if len(members) != 1 or not isinstance(reference := members[0].reference, ContentRef) or (
                reference.tree or reference.media_type != OBJECTIVE_INPUT_MEDIA_TYPE
            ):
                raise ValueError("Objective input requires one immutable Objective document.")
        elif definition is not None:
            port = definition.inputs[role]
            if not _typed_operation_input(port, members):
                raise ValueError(f"Operation input {role!r} differs from its declared {port.kind} port")
        if isinstance(spec, ReportRequestSpec):
            if role in spec.document.repeats:
                if spec.repeat_names.get(role, {}).keys() != {member.key for member in members}:
                    raise ValueError(f"Report input {role!r} must name each of its members on its repeat axis.")
            elif len(members) > 1:
                raise ValueError(f"Report input {role!r} has several members and its block does not repeat.")
        elif len(members) > 1 and not all(_dataset_product(member.reference) for member in members):
            raise ValueError(f"Multiple members of {role!r} must supply saved datasets")
        for member in members:
            reference = member.reference
            if isinstance(reference, ProductRef):
                if isinstance(spec, ReportRequestSpec) and (
                    reference.role != spec.document.product_roles[role] or not reference.request_id.startswith("render:")
                ):
                    raise ValueError(f"Report input {role!r} differs from its declared view product.")
                continue
            if isinstance(spec, AnalysisRequestSpec) and isinstance(reference, ContentRef):
                continue
            if (isinstance(spec, ReportRequestSpec) and isinstance(reference, ContentRef)
                    and spec.document.product_roles[role] == PLOTLY_FIGURE_ROLE):
                PlotlyFigureProduct(content=reference)
                continue
            raise ValueError(f"Input {member.key!r} requires a typed producer product")
    return output


def dataset_member(member: BoundMember | ReceiptProduct) -> DatasetProductRef:
    """Read the shared retained Dataset product encoding used by Evaluate and Analyze."""
    descriptor = member.descriptor
    content = member.content if isinstance(member, BoundMember) else member.recorded
    if (
        content.media_type != DATASET_MEDIA_TYPE
        or not isinstance(descriptor, dict)
        or descriptor.keys() != {"descriptor_sha256"}
    ):
        raise ValueError(
            "Dataset input or output requires typed content and an array descriptor digest"
        )
    return DatasetProductRef.model_validate({"content": content, **descriptor})


def report_artifacts(
    store: ImmutableArtifactBlobProvider,
    spec: ReportRequestSpec,
    bindings: Bindings,
) -> tuple[dict[str, bytes], dict[str, ContentObjectRef]]:
    from feedbax.analysis.table_document import project_table
    from feedbax.plot.figure_labels import project_figure_task_labels

    documents = {}
    script_digest = None
    figures: dict[str, tuple[FigureView, ...]] = {}
    tables: dict[str, tuple[TableView, ...]] = {}
    projected = {}
    view = SuccessView(store)
    for role, kind in spec.document.product_roles.items():
        names = spec.printed_names.get(role, {})
        value_names = spec.repeat_names.get(role, {})
        figure_views = []
        table_views = []
        for member in bindings[role]:
            content = member.content
            value_name = value_names.get(member.key)
            request = None
            if kind == TABLE_ROLE or names:
                if member.selection is None:
                    raise ValueError("Report display names require an exact producer receipt.")
                receipt = view.read_receipt(member.selection.receipt)
                request = read_effective_request(receipt, store.get_object).spec
                if not isinstance(request, RenderRequestSpec):
                    raise ValueError("Reports require a bound view request.")
            if kind == TABLE_ROLE:
                if request is None or not isinstance(request.document, TableDocument):
                    raise ValueError("Expected a bound Table request.")
                product = TableProduct(content=content)
                reference = success_content_ref(product.content)
                assert isinstance(reference, ContentObjectRef)
                stored = StoredTableContent.model_validate(strict_json_loads(store.get_object(reference)))
                table = project_table(stored, request.document, names.get(request.document.dataset, FigureNames()))
                table_views.append(TableView(table, value_name))
                continue
            ref = success_content_ref(content)
            assert isinstance(ref, ContentObjectRef)  # PlotlyFigureProduct requires a blob.
            original = store.get_object(ref)
            height = figure_height(original)
            if names:
                if request is None or not isinstance(request.document, FigureDocument):
                    raise ValueError("Expected a bound Figure request.")
                labelled = project_figure_task_labels(original, request.document, names, base_names=request.names)
                if labelled != original:
                    digest = sha256(labelled).hexdigest()
                    content = content.model_copy(update={"sha256": digest, "size": len(labelled)})
                    projected[digest] = labelled
            figure_views.append(FigureView(PlotlyFigureProduct(content=content), height, value_name))
        if kind == TABLE_ROLE:
            tables[role] = tuple(table_views)
        else:
            figures[role] = tuple(figure_views)
    if figures:
        from plotly.offline import get_plotlyjs  # pyright: ignore[reportMissingTypeStubs]

        script = get_plotlyjs().encode()
        documents[PLOTLY_SCRIPT_NAME] = script
        script_digest = sha256(script).hexdigest()
    report = render_report(spec.document, figures, tables, plotly_script_sha256=script_digest)
    documents.update({REPORT_HTML_NAME: report.html.encode(), "report.md": report.markdown.encode()})
    assets = {}
    for path, content in report.figures.items():
        if (local := projected.get(content.sha256)) is not None:
            documents[path] = local
        else:
            ref = success_content_ref(content)
            assert isinstance(ref, ContentObjectRef)  # PlotlyFigureProduct requires a blob.
            assets[path] = ref
    return documents, assets


def light_staging_target(ref: ContentObjectRef | ContentTreeRef) -> ContentRetentionTarget:
    if isinstance(ref, ContentTreeRef):
        return ContentRetentionTarget(ref_kind="tree", tree=ref)
    return ContentRetentionTarget(ref_kind="object", object=ref)


def staged_product_target(product: ReceiptProduct) -> ContentRetentionTarget:
    """What a worker retains in the Store for `product` until its receipt does: its content, or the descriptor object
    of a product the Store does not keep."""
    if isinstance(product, NotKeptProduct):
        return light_staging_target(product.descriptor_object)
    return light_staging_target(success_content_ref(product.content))


def not_kept_contents(products: object) -> tuple[ContentRef, ...]:
    """The content of each product of a worker's result that the Store does not keep."""
    return tuple(
        product.recorded for items in _PRODUCTS.validate_python(products).values()
        for product in items if isinstance(product, NotKeptProduct)
    )


def _verify_dataset_output(
    store: ImmutableArtifactBlobProvider, product: ReceiptProduct, port: DatasetPort, *,
    restriction_of: Dataset | None = None,
) -> None:
    # Opening a dataset loads JAX; the Host admits light jobs and must not pay for it.
    from feedbax.analysis.operation_inputs import dataset_port, require_dtype, verify_dataset
    from feedbax.contracts.operation import require_restricted_output
    from feedbax.dataset_replicates import replicate_ids, select_replicate
    from feedbax.persistence.dataset import open_stored_dataset

    with open_stored_dataset(store, dataset_member(product)) as dataset:
        if restriction_of is not None:
            source = dataset_port(restriction_of)
            require_restricted_output(source, dataset_port(dataset))
            for name in source.variables.keys() | source.coordinates.keys():
                require_dtype(dataset, name, restriction_of.field_dtype(name))
            before, after = restriction_of.descriptor.dimensions, dataset.descriptor.dimensions
            if before.keys() != after.keys() or any(
                size > before[dim] or (size == 0 and before[dim] != 0) for dim, size in after.items()
            ):
                raise ValueError("The operation's restricted output must narrow its input dimensions.")
            return
        if not port.uses_replicate_axis and replicate_ids(dataset) is not None:
            dataset = select_replicate(dataset, 0)
        verify_dataset(dataset, port, check_dtypes=True)


def _verify_staged_product(
    store: ImmutableArtifactBlobProvider,
    request: DecodedRequest,
    bindings: Bindings,
    product: ReceiptProduct,
    definition: LightDefinition | None,
    *,
    scratch: ImmutableArtifactBlobProvider | None = None,
    held: ImmutableArtifactBlobProvider | None = None,
) -> None:
    """Verify a staged product against its declared output: in the Store, or in `scratch` when it is not kept.

    `held` holds the not-kept outputs this job reads."""
    spec = request.spec
    if isinstance(product, NotKeptProduct):
        if not isinstance(definition, OperationDefinition) or scratch is None:
            raise ValueError("Only a managed Analyze output in its delivery's scratch can be not kept.")
        port = definition.outputs[product.name]
        _verify_operation_output(store, scratch, request, bindings, product, definition, port, held)
        return
    ref = success_content_ref(product.content)
    if isinstance(definition, SynthesisMethodExecution) and product.name == "model":
        from feedbax.persistence.model_tree import read_model_tree

        if not isinstance(ref, ContentTreeRef) or product.content.media_type != MODEL_TREE_MEDIA_TYPE:
            raise ValueError("Synthesize must publish a semantic model tree.")
        model = read_model_tree(store, ref, SemanticModelEncoding.model_validate(product.descriptor))
        if tuple(replica.descriptor.id for replica in model.replicas) != ("0",):
            raise ValueError("Synthesize must publish one model replica.")
        return
    if definition is not None:
        _verify_operation_output(
            store, store, request, bindings, product, definition, definition.outputs[product.name], held,
        )
        return
    if product.descriptor is not None:
        raise ValueError(
            "Managed view and Report products require content without a secondary descriptor"
        )
    if isinstance(spec, RenderRequestSpec) and isinstance(ref, ContentObjectRef):
        if isinstance(spec.document, FigureDocument):
            PlotlyFigureProduct(content=product.content)
            figure = strict_json_loads(store.get_object(ref))
            if not isinstance(figure, dict) or not isinstance(figure.get("data"), list):
                raise ValueError("Managed Figure product must contain Plotly data")
        else:
            TableProduct(content=product.content)
            StoredTableContent.model_validate(strict_json_loads(store.get_object(ref)))
        return
    if (
        isinstance(spec, ReportRequestSpec)
        and isinstance(ref, ContentTreeRef)
        and product.content.media_type is None
    ):
        documents, figures = report_artifacts(store, spec, bindings)
        tree = store.get_tree(ref)
        expected = {path: (sha256(raw).hexdigest(), len(raw)) for path, raw in documents.items()}
        expected.update({path: (ref.sha256, ref.size_bytes) for path, ref in figures.items()})
        actual = {
            file.relative_path: (file.object.sha256, file.object.size_bytes) for file in tree.files
        }
        directories = tuple(sorted({PurePosixPath(path).parent.as_posix() for path in expected if "/" in path}))
        if actual != expected or tree.directories != directories:
            raise ValueError(
                "Managed Report tree differs from the document and its labelled views"
            )
        return
    raise ValueError("Managed product differs from the authored output type")


def _verify_operation_output(
    store: ImmutableArtifactBlobProvider, output: ImmutableArtifactBlobProvider, request: DecodedRequest, bindings: Bindings, product: ReceiptProduct,
    definition: LightDefinition, port: DatasetPort, held: ImmutableArtifactBlobProvider | None,
) -> None:
    if port.schema_ids == "input":
        from contextlib import ExitStack
        from feedbax.host.light_worker import _dataset_inputs

        assert isinstance(definition, OperationDefinition) and port.carries is not None
        with ExitStack() as stack:
            inputs = _dataset_inputs(store, request, {port.carries: bindings[port.carries]}, stack, held=held)
            _verify_dataset_output(output, product, port, restriction_of=inputs[port.carries])
    else:
        _verify_dataset_output(output, product, port)


def publish_light_success(
    payload: Mapping[str, object],
    job_id: str,
    request_id: str,
    origins: Mapping[str, object],
    products: object,
    *,
    checkpoint_bindings: tuple[dict, ...] = (),
    provider: object = None,
    target: AttemptTarget = LOCAL_TARGET,
    execution_evidence: ContentObjectRef | None = None,
    scratch: Path | None = None,
    held: ImmutableArtifactBlobProvider | None = None,
) -> list[str | int]:
    """Bind the same exact inputs independently and commit the Host-accepted attempt.

    A product not kept is verified in the delivery's `scratch`; `held` holds the not-kept outputs the job reads."""
    from feedbax.host.model_checkpoint_input import bind_managed_inputs

    delivery = LightDelivery.model_validate(payload)
    if delivery.request.id != request_id:
        raise ValueError("Light delivery differs from the Host request ID")
    store = ImmutableArtifactBlobProvider(delivery.manifest_root)
    result = _PRODUCTS.validate_python(products)
    exact_origins = _ORIGINS.validate_python(origins)
    root_id = light_staging_id(job_id)
    with store._exclusive_lock():
        view = SuccessView(store)
        request = view.read_request(delivery.request)
        declaration = delivery.declaration
        definition = declaration.definition if declaration is not None else None
        role = validate_light_requirements(request, definition)
        if (declaration is None) != (provider is None):
            raise ValueError("Managed operation success requires its executed provider provenance")
        provider_trace = _PROVIDER.validate_python(provider) if provider is not None else None
        if declaration is not None and provider_trace != declaration.provider:
            raise ValueError("The provider that computed this result differs from the admitted declaration.")
        expected = {role, *definition.outputs} if isinstance(definition, SynthesisMethodExecution) else {role}
        if result.keys() != expected or any(len(items) != 1 or items[0].name != name for name, items in result.items()):
            raise ValueError(f"Managed {request.kind} success requires one member for each product in {sorted(expected)!r}.")
        order = (role, *sorted(expected - {role}))
        ordered = tuple(result[name][0] for name in order)
        if any(isinstance(product, NotKeptProduct) for product in ordered) == delivery.keep:
            raise ValueError("The products' custody differs from the delivery's keep setting.")
        checkpoints, closure = bound_checkpoints(delivery, checkpoint_bindings)
        with bind_managed_inputs(
            view, delivery.request, origins=exact_origins, checkpoints=checkpoints, closure=closure,
        ) as (_, bindings, excluded):
            if view.attempt_ref(job_id) is None:
                (root,) = read_active_roots(store, (root_id,))
                if root.targets != tuple(staged_product_target(product) for product in ordered):
                    raise ValueError("Managed product differs from the exact staged attempt output")
                for product in ordered:
                    _verify_staged_product(
                        store, request, bindings, product, definition,
                        scratch=ImmutableArtifactBlobProvider(scratch) if scratch is not None else None, held=held,
                    )
            success = view.publish_bound(
                delivery.request, attempt=job_id, products=result, bindings=bindings,
                provider=provider_trace, target=target,
                execution_evidence=execution_evidence, excluded=excluded,
            )
        store.release_root(root_id)
    return success.ref.model_dump(mode="json")
