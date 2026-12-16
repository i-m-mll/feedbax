"""Validate managed light requests and accept their staged Store products."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from hashlib import sha256
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from pydantic import Field, TypeAdapter, field_validator

from feedbax.analysis.report_document import (
    PLOTLY_SCRIPT_NAME, REPORT_HTML_NAME, FigureView, TableView, figure_height, render as render_report,
)
from feedbax.contracts.artifact_custody import ContentObjectRef, ContentTreeRef
from feedbax.contracts.base import StrictModel
from feedbax.contracts.dataset_readers import DatasetInputNames
from feedbax.contracts.effective_success import (
    Bindings,
    BoundMember,
    EvaluationClosure,
    ExcludedProduct,
    NotKeptProduct,
    Products,
    ReceiptProduct,
    RequestObject,
    read_effective_request,
    success_content_ref,
)
from feedbax.contracts.execution_target import AttemptTarget, LOCAL_TARGET
from feedbax.contracts.job_inputs import JobInputs, Members, Pinned
from feedbax.contracts.figure_document import PLOTLY_FIGURE_ROLE, FigureDocument, PlotlyFigureProduct
from feedbax.contracts.model_input import (
    OBJECTIVE_INPUT_MEDIA_TYPE, TASK_INPUT_MEDIA_TYPE, DocumentInput, model_port_reference,
)
from feedbax.contracts.model_checkpoint import MODEL_TREE_MEDIA_TYPE, SemanticModelEncoding
from feedbax.contracts.operation import (
    DatasetInputPort, DatasetOutputPort, DatasetPort, ModelPort, OperationDefinition, TaskPort,
)
from feedbax.contracts.request_identity import DecodedRequest
from feedbax.contracts.request_refs import ContentRef, ProductRef, RequestId
from feedbax.contracts.request_specs import (
    AnalysisRequestSpec,
    NumericalSettings,
    RenderRequestSpec,
    ReportRequestSpec,
    SynthesisRequestSpec,
)
from feedbax.contracts.outputs import Custody, custody, reads_as_dataset
from feedbax.contracts.strict_json import strict_json_loads
from feedbax.contracts.synthesis import SynthesisMethodExecution
from feedbax.contracts.studio_figure import FigureNames
from feedbax.contracts.table_document import TABLE_ROLE, StoredTableContent, TableDocument, TableProduct
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import PublishedSuccess, SuccessView
from feedbax.persistence.evidence import staged_outputs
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
    items: dict[str, dict[str, tuple[str, ...]]] = Field(default_factory=dict, exclude_if=lambda value: not value)
    """The items each input member reads of an output whose items its reader names, by role and member key."""
    produces: dict[str, bool | None]
    """Each output the run makes, and whether the Store keeps it; one not kept the worker writes to its scratch and
    the Host holds."""

    @field_validator("manifest_root")
    @classmethod
    def _absolute_manifest_root(cls, value: Path) -> Path:
        if not value.is_absolute():
            raise ValueError("Light delivery requires an absolute manifest root")
        return value


def checkpoint_input(inputs: JobInputs) -> tuple[tuple[BoundMember, ...], EvaluationClosure | None]:
    """A light job's exact checkpoint input, from its delivered inputs: its members and their closure, or none."""
    match inputs.model:
        case None:
            return (), None
        case Pinned(_, Members(members, closure)):
            return members, closure
        case _:
            raise ValueError("A light job's model input is its exact checkpoint input.")


_PRODUCTS = TypeAdapter(Products)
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
) -> tuple[tuple[str, ...], LightDeclaration | None]:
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
    outputs = validate_light_requirements(request, operation.value.definition if operation is not None else None)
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
    return outputs, operation


def light_produces(request: DecodedRequest, outputs: tuple[str, ...], keep: bool) -> dict[str, bool | None]:
    """Each output a light run makes, and whether the Store keeps it: every output of an Analyze operation, and the
    first output of any other run, as its step keeps them; the rest kept."""
    following = outputs if request.kind == "analyze" else outputs[:1]
    return {name: (Custody.KEPT if keep or name not in following else Custody.NOT_KEPT).stored for name in outputs}


def validate_light_requirements(request: DecodedRequest, definition: LightDefinition | None) -> tuple[str, ...]:
    """Validate admitted ports from declaration metadata and authored input references, and return the outputs the
    run makes: an operation's in their declared order, a synthesis method's Model first."""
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
        return ("model", *sorted(set(definition.outputs) - {"model"}))
    if isinstance(definition, SynthesisMethodExecution) or definition is not None and not isinstance(spec, AnalysisRequestSpec):
        raise ValueError("Only managed Analyze accepts operation metadata.")
    objective_input = False
    family = None
    if isinstance(spec, AnalysisRequestSpec):
        if definition is None or definition.key != spec.analysis_type:
            raise ValueError("Managed Analyze requires metadata for its canonical operation.")
        fixed = {role for role, port in definition.inputs.items() if not (isinstance(port, DatasetInputPort) and port.family)}
        family = next((port for port in definition.inputs.values() if isinstance(port, DatasetInputPort) and port.family), None)
        roles = fixed | (request.inputs.keys() - fixed - {"objective"} if family is not None else set())
        objective_input = (
            definition.objective_requirement is not None and "objective" in request.inputs and "objective" not in roles
        )
        if objective_input:
            roles.add("objective")
        outputs = tuple(definition.outputs)
    elif isinstance(spec, RenderRequestSpec):
        if isinstance(spec.document, TableDocument):
            roles = (spec.document.dataset,)
            outputs = (TABLE_ROLE,)
        else:
            roles = spec.document.data
            outputs = (PLOTLY_FIGURE_ROLE,)
    elif isinstance(spec, ReportRequestSpec):
        roles = spec.document.product_roles
        outputs = ("report",)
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
            port = definition.inputs.get(role, family)
            assert port is not None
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
    return outputs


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
                table = project_table(
                    stored, request.document, names.get(request.document.dataset, FigureNames()), own_names=request.names,
                )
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


def staged_product(product: ReceiptProduct) -> ContentObjectRef | ContentTreeRef:
    """What a worker stages in the Store for `product` until its receipt names it: its content, or the descriptor
    object of a product the Store does not keep."""
    if isinstance(product, NotKeptProduct):
        return product.descriptor_object
    return success_content_ref(product.content)


def draft_products(products: object) -> Products:
    """The products of a light worker's result, as its event carries them."""
    return _PRODUCTS.validate_python(products)


def _verify_dataset_output(
    store: ImmutableArtifactBlobProvider, product: ReceiptProduct, port: DatasetPort, *,
    carried: Dataset | None = None,
) -> None:
    """Check a dataset against its declared output: an operation's restriction against the ``carried`` input it
    narrows, its resolved output for its schema and the type of every field, and declared fields, which every
    Synthesize output has, for those fields."""
    # Opening a dataset loads JAX; the Host admits light jobs and must not pay for it.
    from feedbax.analysis.operation_inputs import dataset_port, require_dtype, verify_dataset
    from feedbax.contracts.operation import require_restricted_output
    from feedbax.dataset_replicates import replicate_ids, select_replicate
    from feedbax.persistence.dataset import dataset_member, open_stored_dataset

    fields = port.fields if isinstance(port, DatasetOutputPort) else "declared"
    with open_stored_dataset(store, dataset_member(product)) as dataset:
        if fields == "input":
            assert carried is not None
            source = dataset_port(carried)
            require_restricted_output(source, dataset_port(dataset))
            for name in source.variables.keys() | source.coordinates.keys():
                require_dtype(dataset, name, carried.field_dtype(name))
            before, after = carried.descriptor.dimensions, dataset.descriptor.dimensions
            if before.keys() != after.keys() or any(
                size > before[dim] or (size == 0 and before[dim] != 0) for dim, size in after.items()
            ):
                raise ValueError("The operation's restricted output must narrow its input dimensions.")
            return
        if fields == "resolved":
            descriptor = dataset.descriptor
            schema = (descriptor.schema_id or descriptor.schema_version)
            expected = port.schema_ids if carried is None else (
                carried.descriptor.schema_id or carried.descriptor.schema_version,
            )
            if schema not in expected:
                raise ValueError(f"Operation dataset requires one of {expected}, got {schema!r}")
            if untyped := sorted(
                name for name, field in (descriptor.variables | descriptor.coords).items() if field.dtype is None
            ):
                raise ValueError(f"Resolved output fields must state their types: {untyped}")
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
    if isinstance(port, DatasetOutputPort) and port.schema_ids == "input":
        from contextlib import ExitStack
        from feedbax.host.light_worker import _dataset_inputs

        assert isinstance(definition, OperationDefinition) and port.carries is not None
        with ExitStack() as stack:
            inputs = _dataset_inputs(store, request, {port.carries: bindings[port.carries]}, stack, held=held)
            _verify_dataset_output(output, product, port, carried=inputs[port.carries])
    else:
        _verify_dataset_output(output, product, port)


def publish_light_success(
    payload: Mapping[str, object],
    job_id: str,
    request_id: str,
    inputs: JobInputs,
    products: object,
    *,
    provider: object = None,
    target: AttemptTarget = LOCAL_TARGET,
    execution_evidence: ContentObjectRef | None = None,
    scratch: Path | None = None,
    held: ImmutableArtifactBlobProvider | None = None,
) -> PublishedSuccess:
    """Bind the delivered ``inputs`` independently and commit the Host-accepted attempt.

    A product not kept is verified in the delivery's `scratch`; `held` holds the not-kept outputs the job reads."""
    from feedbax.host.model_checkpoint_input import bind_managed_inputs

    delivery = LightDelivery.model_validate(payload)
    if delivery.request.id != request_id:
        raise ValueError("Light delivery differs from the Host request ID")
    store = ImmutableArtifactBlobProvider(delivery.manifest_root)
    result = _PRODUCTS.validate_python(products)
    with store._exclusive_lock():
        view = SuccessView(store)
        request = view.read_request(delivery.request)
        declaration = delivery.declaration
        definition = declaration.definition if declaration is not None else None
        order = validate_light_requirements(request, definition)
        if (declaration is None) != (provider is None):
            raise ValueError("Managed operation success requires its executed provider provenance")
        provider_trace = _PROVIDER.validate_python(provider) if provider is not None else None
        if declaration is not None and provider_trace != declaration.provider:
            raise ValueError("The provider that computed this result differs from the admitted declaration.")
        if result.keys() != set(order) or any(len(items) != 1 or items[0].name != name for name, items in result.items()):
            raise ValueError(f"Managed {request.kind} success requires one member for each product in {sorted(order)!r}.")
        ordered = tuple(result[name][0] for name in order)
        if delivery.produces.keys() != {product.name for product in ordered} or any(
            custody(delivery.produces, product.name) is not (Custody.NOT_KEPT if isinstance(product, NotKeptProduct) else Custody.KEPT)
            for product in ordered
        ):
            raise ValueError("The products' custody differs from what the delivery produces.")
        checkpoints, closure = checkpoint_input(inputs)
        _, bindings, excluded = bind_managed_inputs(
            view, delivery.request, origins=inputs.origins, checkpoints=checkpoints, closure=closure,
            items=delivery.items,
        )
        if view.attempt_ref(job_id) is None:
            staged = staged_outputs(store, job_id)
            if any(staged_product(product) not in staged for product in ordered):
                raise ValueError("Managed product differs from the exact staged attempt output")
            for product in ordered:
                _verify_staged_product(
                    store, request, bindings, product, definition,
                    scratch=ImmutableArtifactBlobProvider(scratch) if scratch is not None else None, held=held,
                )
        return view.publish_bound(
            delivery.request, attempt=job_id, products=result, bindings=bindings,
            provider=provider_trace, target=target,
            execution_evidence=execution_evidence, excluded=excluded,
        )
