"""Project registered operation controls and store the edits of an Analyze step's analysis document."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

from feedbax.contracts.base import diagnostic_detail
from feedbax.analysis.operations import OperationRegistry
from feedbax.builtins.figure_templates import VelocitySummary, VelocitySummarySettings
from feedbax.component_registry import ComponentRegistry
from feedbax.compiler.model_ports import ModelRegistryPorts
from feedbax.contracts.analysis_document import (
    ANALYSIS_SCHEMA, ELEMENT_FAMILIES, AnalysisDocument, AnalyzeDatasetInput, AnalyzeDefinitionInput, AnalyzeModelInput,
    AnalyzeTaskInput, CompositeElement, DatasetSource, FigureElement, InlineAnalysis, OperationDataset, StepInput,
    TableElement, element_path,
)
from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.figure_document import FigureDocument, FigureTemplateRef, StoredFigureDocument, StoredSpanLayer, VariableBinding, validate_figure_bindings
from feedbax.contracts.project_resolution import diagnostic_refusal
from feedbax.contracts.loaded_model import LOADED_MODEL_SCHEMA_ID
from feedbax.contracts.member_stack import MEMBER
from feedbax.contracts.model_document import ModelDocument
from feedbax.contracts.identity import read_payload
from feedbax.contracts.stored_model import STORED_MODEL_DOCUMENT_SCHEMA_ID, StoredModelDocument
from feedbax.contracts.operation import (
    DatasetInputPort,
    DatasetPort,
    ModelPort,
    TaskPort,
    require_dataset_port,
)
from feedbax.contracts.project import (
    DocumentReference, DocumentEdit, LoadedModelDocument, Payload, Project, RemoveProjectValue, SetProjectValue,
    base_chain, json_pointer_parts, member_name,
)
from feedbax.contracts.project_io import project_declaration_name
from feedbax.contracts.project_inputs import StepReference
from feedbax.contracts.project_resolution import ProjectDiagnostic, ResolutionCode, compose_document
from feedbax.contracts.stored_regions import StoredRegionResolver
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.project_storage import stored_project_value
from feedbax.contracts.studio_analyze import (
    StudioAnalyzeAddFigureLayer,
    StudioAnalyzeAuthoring,
    StudioAnalyzeDeclare,
    StudioAnalyzeEdit,
    StudioAnalyzeFigureValues,
    StudioAnalyzeGroup,
    StudioInputSource,
    StudioAnalyzeRegroup,
    StudioAnalyzeSaveAsDocument,
    StudioAnalyzeUngroup,
    StudioAnalyzeRemove,
    StudioAnalyzeRequest,
    StudioAnalyzeReset,
    StudioAnalyzeTableColumnValues,
    StudioAnalyzeTableValues,
    StudioAnalyzeValues,
    StudioAnalyzeValuesRequest,
    StudioAnalyzeWire,
    StudioFigureColorScaleValues,
    StudioFigureLayerValues,
    StudioFigurePanelValues,
    SourceVerdict,
)
from feedbax.contracts.studio_place import path_parts
from feedbax.contracts.table_document import table_default_format, table_field_dtype, table_header
from feedbax.contracts.studio_project import AuthoredFileAddress, StudioProjectFilePatch
from feedbax.contracts.refusal import Refused
from feedbax.job_requests import JobConflict
from feedbax.planner.project_plan import EVALUATION_MODEL, PlannedAnalyzeRun, PlannedRun, ProjectPlan, RunKey
from feedbax.plot.templates import FigureTemplateRegistry
from feedbax.project_members import figure_role_names, generated_name
from feedbax.web.services.analyze_choices import setting_choices
from feedbax.web.services.analysis_groups import stored_regroup
from feedbax.web.services.analysis_scopes import composed_view, interior, scoped, split_element
from feedbax.web.services.figure_choices import authoring_dataset_port, figure_bindings, figure_port, stored_selections
from feedbax.project_location import ProjectFolderInvalid
from feedbax.web.services.project_plan import ProjectPlanRead, ProjectPlanService
from feedbax.studio.selection import StoredEdit
from feedbax.result_accounts import UNREAD
from feedbax.web.services.value_lists import ValueLists, bound_port, dataset_port
from feedbax.web.services.trial_scope import (
    base_value_edits, changed_from_base, document_write, lit_steps, preview_stored,
)


@dataclass(frozen=True, slots=True)
class OfferedDataset:
    """The port of a dataset a role could read, and whether an operation writes that dataset."""

    port: DatasetPort
    operation_output: bool


def _require_offered(offered: OfferedDataset, expected: DatasetInputPort) -> None:
    """Refuse what Plan refuses: the fields of an operation's output must match too."""
    require_dataset_port(offered.port, expected, fields=offered.operation_output)


def _port(
    source: DatasetSource,
    analysis: AnalysisDocument,
    registry: OperationRegistry,
    states: OfferedDataset | None,
    *,
    inside: bool = False,
) -> OfferedDataset | None:
    """What ``source`` offers, or None when only the plan of the edit can say: a composite's output, or an input of a
    composite's interior."""
    if isinstance(source, StepInput):
        if inside and source.input in analysis.inputs:
            return None
        if source.input != "states" or states is None:
            raise ValueError(f"Unknown Analyze input {source.input!r}.")
        return states
    if isinstance(analysis.operations.get(source.element), CompositeElement):
        return None
    try:
        operation = analysis.operations[source.element].operation
        return OfferedDataset(registry.resolve(operation).value.definition.outputs[source.product], True)
    except KeyError as error:
        raise ValueError(f"Unknown dataset output {source.element}.{source.product}.") from error


def _analysis(project: Project, document: str, regions: StoredRegionResolver) -> AnalysisDocument:
    composed = compose_document(project.documents.get, document, regions=regions)
    if isinstance(composed, ProjectDiagnostic):
        raise ValueError(composed.detail)
    return AnalysisDocument.model_validate(composed.payload)


def _scope_payload(project: Project, document: str, composites: tuple[str, ...], regions: StoredRegionResolver) -> Payload:
    """The payload of ``document`` held by the composites ``composites``: the document's own at the top."""
    payload = _composed_payload(project, document, regions)
    return interior(composed_view(project, payload, regions), composites) if composites else payload


def _composed_payload(project: Project, document: str, regions: StoredRegionResolver) -> Payload:
    composed = compose_document(project.documents.get, document, regions=regions)
    if isinstance(composed, ProjectDiagnostic) or not isinstance(composed.payload, dict):
        raise ValueError(f"{member_name(project.documents, document)} cannot be composed.")
    return composed.payload


def _catalog_analysis(project: Project, document: str, regions: StoredRegionResolver) -> AnalysisDocument | None:
    try:
        return _analysis(project, document, regions)
    except ValueError:
        # The window map already carries the diagnostics of a document that cannot be composed.
        return None


_KIND_NAMES = {"dataset": "Dataset", "model": "Model", "task": "Task", "definition": "Definition"}


def _input_names(
    project: Project, step: str, analysis: AnalysisDocument | None, registry: OperationRegistry,
    regions: StoredRegionResolver,
) -> dict[str, list[StudioInputSource]]:
    """Each declared input's name: the steps, card outputs or document the step binds it to, or its kind."""
    if analysis is None:
        return {}
    inputs = project.steps[step].inputs

    def read(reference) -> StudioInputSource | None:
        if isinstance(reference, StepReference):
            card = project.steps.get(reference.step)
            if card is None:
                return None
            if reference.element is None or reference.product is None:
                return StudioInputSource(group=card.group, name=card.label)
            source = _catalog_analysis(project, card.base.document, regions) if isinstance(card.base, DocumentReference) else None
            if source is None or (element := source.operations.get(reference.element)) is None:
                return None
            try:
                output = registry.resolve(element.operation).value.definition.outputs[reference.product]
            except KeyError:
                return None
            return StudioInputSource(group=card.group, name=card.label, output=[element.label, output.label])
        source = getattr(reference, "source", None)
        if not isinstance(source, DocumentReference):
            return None
        return StudioInputSource(name=member_name(project.documents, source.document))

    names = {}
    for name, declaration in analysis.inputs.items():
        bound = inputs.get(name)
        read_names = [read(reference) for reference in (bound if isinstance(bound, list) else [bound] if bound else [])]
        names[name] = read_names if read_names and None not in read_names else [StudioInputSource(name=_KIND_NAMES[declaration.kind])]
    return names


def _figure_layer_values(figure: StoredFigureDocument) -> dict[str, StudioFigureLayerValues]:
    authored = {key: label for key, layer in figure.layers.items() if (label := (layer.style.label or "").strip())}
    names = set(authored.values())
    values = {}
    for key, layer in figure.layers.items():
        name = authored.get(key) or generated_name(layer.mark.capitalize(), names.__contains__, separator=" ")
        names.add(name)
        values[key] = StudioFigureLayerValues(
            name=name, fill_alpha=layer.style.fill_alpha if isinstance(layer, StoredSpanLayer) else None,
        )
    return values


def _figure_authoring_values(figure: StoredFigureDocument) -> StudioAnalyzeFigureValues:
    scales = {}
    counts = {"ordinal": 0, "continuous": 0}
    for key, scale in figure.color_scales.items():
        counts[scale.kind] += 1
        name = (scale.title or "").strip() or f"{scale.kind.capitalize()} {counts[scale.kind]}"
        scales[key] = StudioFigureColorScaleValues(name=name, legend=scale.legend, palette=scale.palette)
    return StudioAnalyzeFigureValues(
        layers=_figure_layer_values(figure),
        color_scales=scales,
        panels={
            key: StudioFigurePanelValues(name=(panel.title or "").strip() or f"Row {panel.row}, column {panel.col}")
            for key, panel in figure.layout.items()
        },
    )


def _figure_values(analysis: AnalysisDocument | None) -> dict[str, StudioAnalyzeFigureValues]:
    if analysis is None:
        return {}
    return {
        key: _figure_authoring_values(figure)
        for key, view in analysis.views.items()
        if isinstance(view, FigureElement) and isinstance(figure := view.figure, StoredFigureDocument)
    }


def _table_values(analysis: AnalysisDocument | None, row: PlannedAnalyzeRun | None) -> dict[str, StudioAnalyzeTableValues]:
    if analysis is None:
        return {}
    values = {}
    for key, view in analysis.views.items():
        if not isinstance(view, TableElement):
            continue
        (source,) = view.inputs.values()
        port = None
        if row is not None:
            port = bound_port(row, source)
        fields = port.variables | port.coordinates if port is not None else {}
        columns = []
        for column in view.table.columns:
            name = column.value.variable if isinstance(column.value, VariableBinding) else column.value
            field = fields.get(name)
            columns.append(StudioAnalyzeTableColumnValues(
                header=table_header(name, field) if field is not None else None,
                format=table_default_format(table_field_dtype(field)) if field is not None else None,
            ))
        values[key] = StudioAnalyzeTableValues(columns=columns)
    return values


def _resolved_figures(
    analysis: AnalysisDocument, row: PlannedAnalyzeRun | None, templates: FigureTemplateRegistry,
) -> dict[str, FigureDocument]:
    """Each view's figure as the run lowers it, or as its template or inline document gives it before a run."""
    figures = {}
    for name, view in analysis.views.items():
        if isinstance(view, TableElement):
            continue
        figure = row.figures.get(name) if row is not None else None
        if figure is None:
            try:
                if isinstance(view.figure, FigureTemplateRef):
                    template = templates.resolve(view.figure.template)
                    figure = template.function(template.settings_model.model_validate(view.figure.settings))
                elif isinstance(view.figure, StoredFigureDocument):
                    figure = view.figure.lower()
            except (KeyError, ValueError):
                continue
        if figure is not None:
            figures[name] = figure
    return figures


def _sources(
    analysis: AnalysisDocument, registry: OperationRegistry, states: OfferedDataset | None,
    row: PlannedAnalyzeRun | None, templates: FigureTemplateRegistry,
) -> dict[str, dict[str, list[SourceVerdict]]]:
    operations = {}
    ports: list[tuple[DatasetSource, OfferedDataset]] = []
    if states is not None:
        ports.append((StepInput(input="states"), states))
    for name, operation in analysis.operations.items():
        try:
            definition = registry.resolve(operation.operation).value.definition
        except KeyError:
            continue
        operations[name] = definition
        if row is not None:
            ports.extend(
                (OperationDataset(element=name, product=product), OfferedDataset(port, True))
                for product, port in row.dataset_outputs.get(name, {}).items()
            )
    read = {source.input for source, _ in ports if isinstance(source, StepInput)}
    readers = [(StepInput(input=name), declared.kind) for name, declared in analysis.inputs.items() if name not in read]

    def verdicts(element: str, fits: Callable[[OfferedDataset], None] | None, kind: str = "dataset") -> list[SourceVerdict]:
        """Each source of ``element``'s role, refused where it is not of ``kind`` or ``fits`` raises."""
        found = []
        for source, offered in ports:
            refused = None
            if isinstance(source, OperationDataset) and source.element == element:
                refused = "Its own output"
            elif fits is None:
                refused = f"Not a {kind}"
            else:
                try:
                    fits(offered)
                except ValueError:
                    refused = "Not the data this input reads"
            found.append(SourceVerdict(source=source, refused=refused))
        found.extend(
            SourceVerdict(source=source, refused=(
                f"Not a {kind}" if declared != kind else "Its runs are not done" if kind == "dataset" else None
            ))
            for source, declared in readers
        )
        return found

    sources: dict[str, dict[str, list[SourceVerdict]]] = {name: {} for name in analysis.operations | analysis.views}
    for name, definition in operations.items():
        for role, expected in definition.inputs.items():
            sources[name][role] = verdicts(name, None, expected.kind) if isinstance(expected, ModelPort | TaskPort) else verdicts(
                name, lambda offered, expected=expected: _require_offered(offered, expected),
            )
    for name, view in analysis.views.items():
        if isinstance(view, TableElement):
            (role,) = view.inputs
            sources[name][role] = verdicts(name, lambda _: None)
    for name, figure in _resolved_figures(analysis, row, templates).items():
        for role in figure.data:
            use = figure.model_copy(update={
                "data": (role,), "layers": tuple(layer for layer in figure.layers if layer.role == role),
            })
            sources[name][role] = verdicts(
                name, lambda offered, use=use, role=role: validate_figure_bindings(use, {role: offered.port}),
            )
    return sources


def _removal(view: Payload, path: str) -> list[DocumentEdit]:
    """The edits that remove the element at ``path`` of the composed payload ``view`` and every input bound to one of
    its outputs; an output of a composite it gave goes too, with every input bound to that, outward to the card."""
    composites, element = split_element(path)
    scope = interior(view, composites)
    family = next((name for name in ELEMENT_FAMILIES if element in scope.get(name, {})), None)
    if family is None:
        raise ValueError(f"Unknown analysis element {path!r}.")
    edits: list[DocumentEdit] = scoped(composites, [RemoveProjectValue(op="remove", path=pointer((family, element)))])
    gone: Callable[[dict], bool] = lambda source: source.get("element") == element  # noqa: E731
    skip = element
    for depth in range(len(composites), -1, -1):
        scope = interior(view, composites[:depth])
        local: list[DocumentEdit] = [
            RemoveProjectValue(op="remove", path=pointer((name, target, "inputs", role)))
            for name in ELEMENT_FAMILIES for target, value in scope.get(name, {}).items() if target != skip
            for role, source in value.get("inputs", {}).items() if isinstance(source, dict) and gone(source)
        ]
        given = {name for name, output in scope.get("outputs", {}).items() if gone(output)}
        local.extend(RemoveProjectValue(op="remove", path=pointer(("outputs", name))) for name in sorted(given))
        edits.extend(scoped(composites[:depth], local))
        if not given or depth == 0:
            break
        skip = composites[depth - 1]
        gone = lambda source, key=skip, given=given: (  # noqa: E731
            source.get("element") == key and source.get("product") in given
        )
    return edits


def _operation_port(analysis: AnalysisDocument, element: str, role: str, registry: OperationRegistry):
    operation = analysis.operations[element]
    if isinstance(operation, CompositeElement):
        declared = (
            operation.base.inline.inputs.get(role) if isinstance(operation.base, InlineAnalysis) else None
        )
        if declared is None and isinstance(operation.base, InlineAnalysis):
            raise ValueError(f"Unknown composite input {role!r}.")
        return declared
    expected = registry.resolve(operation.operation).value.definition.inputs.get(role)
    if expected is None:
        raise ValueError(f"Unknown operation input {role!r}.")
    return expected


def _wire_edit(
    analysis: AnalysisDocument, wire: StudioAnalyzeWire, registry: OperationRegistry, states: OfferedDataset | None,
    composites: tuple[str, ...] = (),
):
    """The family of the element ``wire`` names, held by ``composites`` whose interior is ``analysis``, and the edit of
    that interior that wires it."""
    _, element = split_element(wire.element)
    family = "operations" if element in analysis.operations else "views"
    if family == "operations":
        expected = _operation_port(analysis, element, wire.role, registry)
        if isinstance(expected, ModelPort | TaskPort | AnalyzeModelInput | AnalyzeTaskInput):
            declared = analysis.inputs.get(wire.source.input) if isinstance(wire.source, StepInput) else None
            if declared is None or declared.kind != expected.kind:
                raise ValueError(f"Choose a {expected.kind} for {wire.role!r}.")
        elif not isinstance(expected, AnalyzeDatasetInput | AnalyzeDefinitionInput | None) and (
            offered := _port(wire.source, analysis, registry, states, inside=bool(composites))
        ) is not None:
            _require_offered(offered, expected)
    elif element not in analysis.views:
        raise ValueError(f"Unknown figure {element!r}.")
    return family, SetProjectValue(
        op="replace", path=pointer((family, element, "inputs", wire.role)),
        value=wire.source.model_dump(mode="json"),
    )


def _declaration(
    project: Project, payload: Payload, analysis: AnalysisDocument, change: StudioAnalyzeDeclare,
    chosen: frozenset[str], registry: OperationRegistry, regions: StoredRegionResolver,
) -> tuple[str, list[DocumentEdit], list[StudioProjectFilePatch]]:
    """The input of the document ``change`` reads through, the document edits that declare it, pass it into each
    composite on the way and wire the role, and the step patches that bind it for the ``chosen`` steps."""
    composites, element = split_element(change.element)
    view = composed_view(project, payload, regions) if composites else payload
    held = AnalysisDocument.model_validate(interior(view, composites)) if composites else analysis
    if element not in held.operations:
        raise ValueError(f"Unknown operation {change.element!r}.")
    expected = _operation_port(held, element, change.role, registry)
    if not isinstance(expected, ModelPort | TaskPort | AnalyzeModelInput | AnalyzeTaskInput):
        raise ValueError(f"Operation input {change.role!r} reads a dataset.")
    binding = change.binding.model_dump(mode="json", exclude_none=True)
    steps = [project.steps[step] for step in sorted(chosen)]

    def bound(name: str) -> bool:
        return all(
            (value := step.inputs.get(name)) is not None and not isinstance(value, list)
            and value.model_dump(mode="json", exclude_none=True) == binding
            for step in steps
        )

    name = next((
        name for name, declared in analysis.inputs.items() if declared.kind == expected.kind and bound(name)
    ), None)
    edits: list[DocumentEdit] = []
    files: list[StudioProjectFilePatch] = []
    if name is None:
        name = generated_name(change.role, lambda name: name in analysis.inputs or any(name in step.inputs for step in steps))
        declaration = {"kind": expected.kind}
        edits.append(
            SetProjectValue(op="add", path=pointer(("inputs", name)), value=declaration) if "inputs" in payload
            else SetProjectValue(op="add", path=pointer(("inputs",)), value={name: declaration})
        )
        files = [
            StudioProjectFilePatch(address=AuthoredFileAddress(kind="step", id=step_id), patches=[
                SetProjectValue(op="add", path=pointer(("inputs", name)), value=binding) if step.inputs
                else SetProjectValue(op="add", path=pointer(("inputs",)), value={name: binding}),
            ])
            for step_id, step in zip(sorted(chosen), steps)
        ]
    outer = name
    for depth, key in enumerate(composites):
        wires = interior(view, composites[:depth])["operations"][key].get("inputs", {})
        declarations = interior(view, composites[:depth + 1]).get("inputs", {})
        inner = next((
            role for role, declared in declarations.items()
            if declared.get("kind") == expected.kind and wires.get(role) == {"input": outer}
        ), None)
        if inner is None:
            inner = generated_name(change.role, (declarations.keys() | wires.keys()).__contains__)
            edits.extend(scoped(composites[:depth + 1], [
                SetProjectValue(op="add", path=pointer(("inputs", inner)), value={"kind": expected.kind}) if declarations
                else SetProjectValue(op="add", path=pointer(("inputs",)), value={inner: {"kind": expected.kind}}),
            ]))
            edits.extend(scoped(composites[:depth], [
                SetProjectValue(op="add", path=pointer(("operations", key, "inputs", inner)), value={"input": outer})
                if wires else SetProjectValue(
                    op="add", path=pointer(("operations", key, "inputs")), value={inner: {"input": outer}},
                ),
            ]))
        outer = inner
    edits.extend(scoped(composites, [SetProjectValue(
        op="replace", path=pointer(("operations", element, "inputs", change.role)), value={"input": outer},
    )]))
    return name, edits, files


def _review_declaration(plan: ProjectPlan, key: RunKey, name: str, change: StudioAnalyzeDeclare) -> None:
    """Refuse a declared input the plan of the stored edit cannot read on ``key``'s run."""
    paths = (f"inputs.{name}", f"{element_path('operations', change.element)}.inputs.{change.role}")
    for problem in plan.diagnostics:
        if problem.step == key.step and problem.variant in (None, key.variant) and problem.row in (None, key.row) and any(
            problem.path == path or problem.path.startswith(f"{path}.") for path in paths
        ):
            raise ValueError(problem.detail)


def _review_wire(
    plan: ProjectPlan, key: RunKey, analysis: AnalysisDocument, family: str, wire: StudioAnalyzeWire,
    states: DatasetPort | None,
) -> None:
    """Refuse a wire the plan of ``proposal`` cannot resolve on ``key``'s run."""
    problems = [
        problem for problem in plan.diagnostics
        if (problem.variant, problem.step, problem.row) == (key.variant, key.step, key.row)
    ]
    path = element_path(family, wire.element)
    if family == "views" and isinstance(analysis.views[wire.element], FigureElement):
        row = next((row for row in plan.rows if row.key == key and isinstance(row, PlannedAnalyzeRun)), None)
        figure = row.figures.get(wire.element) if row is not None else None
        label = member_name(analysis.views, wire.element)
        if figure is None or row is None:
            problem = next((problem for problem in problems if problem.element == wire.element), None)
            raise ValueError(problem.detail if problem is not None else f"Cannot resolve figure {label}.")
        if wire.role not in figure.data:
            raise ValueError(f"{label} has no input {wire.role!r}.")
        inputs = analysis.views[wire.element].inputs | {wire.role: wire.source}
        schemas = {}
        for role, binding in inputs.items():
            if isinstance(binding, StepInput):
                port = states if binding.input == "states" else row.dataset_inputs.get(binding.input)
            else:
                port = row.dataset_outputs.get(binding.element, {}).get(binding.product)
            if port is None:
                raise ValueError(f"No dataset can be read for figure input {role!r}.")
            schemas[role] = port
        validate_figure_bindings(figure, schemas)
    for problem in problems:
        if problem.path in {f"{path}.inputs", f"{path}.inputs.{wire.role}"}:
            raise ValueError(problem.detail)


def _parameter_edits(
    payload: Payload, edits: list[DocumentEdit], registry: OperationRegistry, composed: Callable[[], Payload],
) -> list[DocumentEdit]:
    """Give the first parameter write of an operation a container when its defaults were omitted, inside a composite
    too, whose interior ``composed`` gives."""
    scopes: dict[tuple[str, ...], tuple[dict, set[str]]] = {}

    def scope(prefix: tuple[str, ...]) -> tuple[dict, set[str]]:
        if prefix not in scopes:
            held = interior(composed(), prefix[1::4]) if prefix else payload
            operations = dict(held.get("operations", {})) if isinstance(held, dict) else {}
            present = {key for key, value in operations.items() if isinstance(value, dict) and "params" in value}
            scopes[prefix] = operations, present
        return scopes[prefix]

    adapted = []
    for edit in edits:
        parts = json_pointer_parts(edit.path)
        depth = 0
        while parts[depth:depth + 1] == ("operations",) and parts[depth + 2:depth + 4] == ("base", "inline"):
            depth += 4
        prefix, rest = parts[:depth], parts[depth:]
        if rest[:1] != ("operations",) or len(rest) < 2:
            adapted.append(edit)
            continue
        operations, present = scope(prefix)
        key = rest[1]
        match rest[2:]:
            case ():
                if isinstance(edit, SetProjectValue) and isinstance(edit.value, dict):
                    operations[key] = edit.value
                    present.discard(key)
                    if "params" in edit.value:
                        present.add(key)
                elif isinstance(edit, RemoveProjectValue):
                    operations.pop(key, None)
                    present.discard(key)
            case ("params",):
                if isinstance(edit, SetProjectValue):
                    present.add(key)
                elif isinstance(edit, RemoveProjectValue):
                    present.discard(key)
            case ("params", *_):
                operation = operations.get(key)
                if (
                    isinstance(edit, SetProjectValue) and key not in present and isinstance(operation, dict)
                    and "operation" in operation
                ):
                    try:
                        registry.resolve(operation["operation"])
                    except KeyError:
                        pass
                    else:
                        adapted.append(SetProjectValue(op="add", path=pointer((*prefix, "operations", key, "params")), value={}))
                        present.add(key)
        adapted.append(edit)
    return adapted


def analyze_edit(
    project: Project,
    plan: ProjectPlan,
    key: RunKey,
    document: str,
    change: StudioAnalyzeWire | StudioAnalyzeDeclare | StudioAnalyzeEdit | StudioAnalyzeRemove | StudioAnalyzeReset
    | StudioAnalyzeRegroup,
    chosen: frozenset[str],
    registry: OperationRegistry,
    states: OfferedDataset | None,
    regions: StoredRegionResolver,
    *,
    compile_candidate: Callable[[Project], ProjectPlan],
) -> tuple[StoredEdit, ProjectPlan]:
    """Store ``change`` of ``document``, which ``key``'s step reads, for the ``chosen`` steps by the document rule.

    The chosen steps read ``document`` or a document based on it; when other steps read it too, a document based on
    it holds the change for the chosen ones. A wire is refused when the plan of the stored edit cannot resolve it.
    """
    chosen = chosen or frozenset({key.step})

    def users(name: str) -> frozenset[str]:
        return plan.document_users(key.variant, name)

    if key.step not in chosen or not chosen <= lit_steps(project.documents, users, document):
        raise ValueError("The chosen steps no longer match this document.")
    family = None
    declared = None
    bindings: list[StudioProjectFilePatch] = []
    if isinstance(change, StudioAnalyzeGroup | StudioAnalyzeUngroup | StudioAnalyzeSaveAsDocument):
        stored = stored_regroup(project, document, change, chosen, users, regions).stored
        return stored, compile_candidate(preview_stored(project, stored)) if stored.files or stored.created else plan
    if isinstance(change, StudioAnalyzeWire):
        composites, _ = split_element(change.element)
        analysis = AnalysisDocument.model_validate(_scope_payload(project, document, composites, regions))
        family, edit = _wire_edit(analysis, change, registry, states, composites)
        edits: list[DocumentEdit] = scoped(composites, [edit])
    elif isinstance(change, StudioAnalyzeDeclare):
        declared, edits, bindings = _declaration(
            project, _composed_payload(project, document, regions), _analysis(project, document, regions), change, chosen,
            registry, regions,
        )
    elif isinstance(change, StudioAnalyzeEdit):
        edits = list(change.edits)
    elif isinstance(change, StudioAnalyzeRemove):
        payload = _composed_payload(project, document, regions)
        edits = _removal(composed_view(project, payload, regions), change.element)
    else:
        edits = base_value_edits(project, document, change.paths, regions=regions)
    stored = document_write(
        project, document, edits, chosen, users,
        adapt=lambda payload: _parameter_edits(payload, edits, registry, lambda: composed_view(project, payload, regions)),
        regions=regions,
    ).then(bindings)
    if not (stored.files or stored.created):
        return stored, plan
    candidate = preview_stored(project, stored)
    reviewed = compile_candidate(candidate)
    if family is not None:
        _review_wire(reviewed, key, analysis, family, change, states.port if states is not None else None)
    if declared is not None:
        _review_declaration(reviewed, key, declared, change)
    return stored, reviewed


def _add_figure_layer(
    project: Project, document: str, change: StudioAnalyzeAddFigureLayer, regions: StoredRegionResolver,
) -> tuple[str, StudioAnalyzeEdit]:
    view = _analysis(project, document, regions).views.get(change.view)
    if not isinstance(view, FigureElement) or not isinstance(view.figure, StoredFigureDocument):
        raise ValueError("Select a view with an inline Figure.")
    used = set(view.figure.layers)
    for name in project.documents:
        if name != document and document in base_chain(project.documents, name):
            based = _catalog_analysis(project, name, regions)
            child = based.views.get(change.view) if based is not None else None
            if isinstance(child, FigureElement) and isinstance(child.figure, StoredFigureDocument):
                used.update(child.figure.layers)
    key = generated_name(change.layer.mark, used.__contains__)
    edit = SetProjectValue(
        op="add", path=pointer(("views", change.view, "figure", "layers", key)),
        value=stored_project_value(change.layer),
    )
    return key, StudioAnalyzeEdit(kind="edit", edits=[edit])


def _common_fields(
    left: dict[str, FieldDescriptor], right: dict[str, FieldDescriptor],
) -> dict[str, FieldDescriptor]:
    return {
        name: field if field == other else field.model_copy(update={
            "inline_values": field.inline_values if field.inline_values == other.inline_values else None,
            "label": field.label if field.label == other.label else None,
        })
        for name, field in left.items()
        if (other := right.get(name)) is not None
        and field.model_dump(exclude={"inline_values", "label"}) == other.model_dump(exclude={"inline_values", "label"})
    }


def _states_port(
    service: ProjectPlanService, view: ProjectPlanRead, row: PlannedAnalyzeRun | None, key: RunKey, bound: bool,
) -> OfferedDataset | None:
    """The ``states`` port of ``key`` once every Evaluate run it stacks is saved, or none when the step has no
    ``states`` input. Plan describes every field it declares. The saved states add the coordinate values Plan does not
    list, and the fields they share that Plan does not declare, read from ``summary`` and the outputs that hold those
    coordinates, or from every output when Plan declares no port."""
    if not bound or row is None:
        return None
    bindings = row.inputs.get("states", ())
    planned = row.dataset_inputs.get("states")
    if any(binding.producer_element is not None for binding in bindings):
        return OfferedDataset(planned, True) if planned is not None else None
    members = [binding.producer for binding in bindings]
    if not members or any(member is None or member.variant != key.variant for member in members):
        return None
    states = None
    for member in dict.fromkeys(members):
        standing = view.evaluations.standings.get(member)
        if standing is None or (success := standing.success) is None or isinstance(success.evaluation_detail(), UNREAD):
            return None
        result = service.jobs.read_listed_evaluation_result(
            project=view.settled.project_id, store=view.settled.store_path, job_id=success.job_id,
        )
        if result.receipt != success.successful_receipt:
            raise ValueError("A selected Evaluate receipt changed.")
        items = cast(PlannedRun, view.settled.plan.row(member)).field_items
        unlisted = result.outputs if planned is None or items is None else items.read(
            name for name, field in planned.coordinates.items() if field.inline_values is None
        )
        with result.open(unlisted) as dataset:
            descriptor = dataset.descriptor
        schema = descriptor.schema_id
        if schema is None:
            raise ValueError("The saved states have no declared dataset schema.")
        if states is None:
            states = DatasetPort(
                schema_ids=(schema,), variables=descriptor.variables, coordinates=descriptor.coords,
            )
        elif states.schema_ids != (schema,):
            raise ValueError("The selected Evaluate states have different dataset schemas.")
        else:
            states = DatasetPort(
                schema_ids=states.schema_ids,
                variables=_common_fields(states.variables, descriptor.variables),
                coordinates=_common_fields(states.coordinates, descriptor.coords),
            )
    assert states is not None
    if planned is None:
        return OfferedDataset(states, False)
    coordinates = {
        name: field.model_copy(update={"inline_values": saved.inline_values})
        if field.inline_values is None and (saved := states.coordinates.get(name)) is not None
        and saved.dims == field.dims else field
        for name, field in planned.coordinates.items()
    }
    declared = planned.variables.keys() | planned.coordinates.keys()
    return OfferedDataset(planned.model_copy(update={
        "variables": planned.variables | {
            name: field for name, field in states.variables.items() if name not in declared
        },
        "coordinates": coordinates | {
            name: field for name, field in states.coordinates.items() if name not in declared
        },
    }), False)


def _state_models(
    project: Project, plan: ProjectPlan, row: PlannedAnalyzeRun, components: ComponentRegistry,
    regions: StoredRegionResolver,
) -> list[ModelDocument]:
    members = dict.fromkeys(binding.producer for binding in row.inputs.get("states", ()))
    documents = dict.fromkeys(
        name for member in members if member is not None and isinstance(run := plan.row(member), PlannedRun)
        if (name := run.document_ids.get(EVALUATION_MODEL) or run.document_ids.get("inputs.subject")) is not None
    )
    models = []
    for name in documents:
        document = compose_document(project.documents.get, name, regions=regions)
        if not isinstance(document, ProjectDiagnostic) and document.schema_id == LOADED_MODEL_SCHEMA_ID:
            loaded = LoadedModelDocument.model_validate(document.payload)
            document = compose_document(project.documents.get, loaded.model.document, regions=regions)
        if not isinstance(document, ProjectDiagnostic) and document.schema_id == STORED_MODEL_DOCUMENT_SCHEMA_ID:
            models.append(read_payload(StoredModelDocument, document.payload).lower(components))
    return models


def _step_diagnostics(plan: ProjectPlan, key: RunKey) -> tuple[ProjectDiagnostic, ...]:
    """The Problems that belong to no step, then those of ``key``'s step; no other step's."""
    part = plan.parts.get((key.variant, key.step))
    return (*plan.project_diagnostics, *(part.diagnostics if part is not None else ()))


def analyze_authoring(
    service: ProjectPlanService, project_id: str, body: StudioAnalyzeRequest
) -> StudioAnalyzeAuthoring:
    regions = service.folders.regions
    snapshot = service.folders.read(project_id, revision=body.revision)
    project = snapshot.project
    key = RunKey(body.key.variant, body.key.step, body.key.row)
    step = project.steps.get(key.step)
    if (
        step is None
        or step.kind != "analyze"
        or not isinstance(step.base, DocumentReference)
        or step.base.pointer
        or step.deltas
    ):
        raise ProjectFolderInvalid(f"{member_name(project.steps, key.step)} has no named Analysis document.")
    document = None if step.base.unresolved else project.documents.get(step.base.document)
    if body.change and (document is None or document.schema_id != ANALYSIS_SCHEMA):
        raise ProjectFolderInvalid("The selected step has no saved analysis document.")
    bound = step.inputs.get("states")
    references = bound if isinstance(bound, list) else [] if bound is None else [bound]
    states_available = bool(references) and all(
        isinstance(reference, StepReference) and not reference.variants and not reference.unresolved
        for reference in references
    )
    try:
        settled = service.folders.read_plan(project_id, revision=body.revision, steps={(key.variant, key.step)})
        plan = settled.plan
        if plan.variants and plan.variants[0] != key.variant:
            raise ValueError(f"The Analyze step is shared by all variants and is edited in {plan.variants[0]!r}, not {key.variant!r}")
        problems = []
        lists = ValueLists()
        row = analyze_row if isinstance(analyze_row := plan.row(key), PlannedAnalyzeRun) else None
        step_problems = [
            problem for problem in _step_diagnostics(plan, key)
            if problem.step == key.step and problem.variant in (None, key.variant) and problem.row in (None, key.row)
        ]
        if row is None and not step_problems:
            raise ValueError(f"Run {key.row!r} no longer belongs to {member_name(project.steps, key.step)}.")
        if bound is not None and not states_available and not any(
            problem.path.startswith("inputs.states") for problem in step_problems
        ):
            problems.append(ProjectDiagnostic(
                ResolutionCode.BAD_REFERENCE, "inputs.states", "Select Evaluate runs of this variant.", key.step,
                variant=key.variant, row=key.row,
            ))
        states = None
        stacked = {
            (binding.producer.variant, binding.producer.step) for binding in row.inputs.get("states", ())
            if binding.producer is not None
        } if row is not None and states_available else set()
        if stacked:
            view = service.read(project_id, revision=body.revision, steps=stacked)
            states = _states_port(service, view, row, key, states_available)
        registry = service.jobs.registries.operations
        templates = service.jobs.registries.figure_templates
        definitions = list(registry.definitions())
        stored = StoredEdit([])
        saved_document = step.base.document
        change = body.change
        created_layer = None
        if isinstance(change, StudioAnalyzeAddFigureLayer):
            created_layer, change = _add_figure_layer(project, saved_document, change, regions)
        if change:
            # The edit chooses its document by the steps that read it, which every step of the variant may.
            users_plan = service.folders.read_variant_plan(project_id, revision=body.revision, variant=key.variant).plan
            stored, plan = analyze_edit(
                project, users_plan, key, saved_document, change, frozenset(body.chosen_steps), registry, states, regions,
                compile_candidate=lambda edited: (
                    candidate := service.folders.candidate(settled, edited)
                ).plan(candidate.steps | {(key.variant, key.step)}),
            )
            if stored.files or stored.created:
                project = preview_stored(project, stored)
                base = project.steps[key.step].base
                assert isinstance(base, DocumentReference)
                saved_document = base.document
                candidate = plan.row(key)
                row = candidate if isinstance(candidate, PlannedAnalyzeRun) else None
        analysis = _catalog_analysis(project, saved_document, regions)
        sources = _sources(analysis, registry, states, row, templates) if analysis is not None else {}
        figures = _resolved_figures(analysis, row, templates) if analysis is not None else {}
        figure_roles = {name: figure_role_names(figure.data) for name, figure in figures.items()} | {
            name: figure_role_names(view.inputs) for name, view in analysis.views.items() if isinstance(view, TableElement)
        } if analysis is not None else {}
        problems.extend(
            problem for problem in _step_diagnostics(plan, key)
            if (problem.variant, problem.step, problem.row) == (key.variant, key.step, key.row)
            and problem.element is not None
            and path_parts(problem.path)[3:4] in (("params",), ("inputs",), ("table",), ("figure",))
        )
        choices = setting_choices(
            analysis, registry, row,
            _state_models(project, plan, row, service.folders.registries.components, regions),
            ModelRegistryPorts(service.folders.registries.components), lists,
        ) if analysis is not None and row is not None else {}
    except (JobConflict, Refused, KeyError, ValueError) as error:
        raise ProjectFolderInvalid(diagnostic_detail(error)) from error
    planned_states = row.dataset_inputs.get("states") if row is not None and states_available else None
    member = planned_states.coordinates.get(MEMBER) if planned_states is not None else None
    stack = planned_states if member is not None and member.dims else None
    states = authoring_dataset_port(port) if (port := states.port if states is not None else stack) is not None else None
    selections = stored_selections(analysis, figures) if analysis is not None else {}
    figure_inputs = {
        name: figure_port(authoring_dataset_port(port), StepInput(input=name), lists, selections)
        for name, port in row.dataset_inputs.items()
    } if row is not None else {}
    binding_status = {}
    if analysis is not None and row is not None:
        for name, figure in figures.items():
            schemas = {}
            for role, source in analysis.views[name].inputs.items():
                port = bound_port(row, source)
                if port is not None:
                    schemas[role] = port
            plan_problems = {
                pointer(parts[4:]): problem.detail for problem in problems
                if problem.element == name and (parts := path_parts(problem.path))[3:4] == ("figure",)
            }
            binding_status[name] = figure_bindings(figure, schemas, plan_problems=plan_problems)
    outputs = {
        name: {role: authoring_dataset_port(port) for role, port in ports.items()}
        for name, ports in row.dataset_outputs.items()
    } if row is not None else {}
    return StudioAnalyzeAuthoring(
        revision=snapshot.revision,
        document=saved_document,
        operations=definitions,
        states=dataset_port(states) if states is not None else None,
        operation_outputs={
            name: {role: dataset_port(port) for role, port in ports.items()}
            for name, ports in outputs.items()
        },
        sources=sources,
        choices=choices,
        figure=StoredFigureDocument.from_lowered(VelocitySummary(VelocitySummarySettings())),
        figure_values=_figure_values(analysis),
        table_values=_table_values(analysis, row),
        figure_roles=figure_roles,
        figure_inputs=figure_inputs,
        figure_outputs={
            name: {
                role: figure_port(port, OperationDataset(element=name, product=role), lists, selections)
                for role, port in ports.items()
            }
            for name, ports in outputs.items()
        },
        figure_bindings=binding_status,
        input_names=_input_names(project, key.step, analysis, registry, regions),
        created_layer=created_layer if stored.files or stored.created else None,
        changed=changed_from_base(project, saved_document, regions=regions),
        files=stored.files,
        created=list(stored.created),
        problems=[
            diagnostic_refusal(
                problem, declaration=project_declaration_name(settled.configuration.project),
            ) for problem in problems
        ],
    )


def analyze_values(service: ProjectPlanService, project_id: str, body: StudioAnalyzeValuesRequest) -> StudioAnalyzeValues:
    """The choices of one coordinate of a planned port that lie in a range."""
    key = RunKey(body.key.variant, body.key.step, body.key.row)
    plan = service.folders.read_plan(project_id, revision=body.revision, steps={(key.variant, key.step)}).plan
    row = analyze_row if isinstance(analyze_row := plan.row(key), PlannedAnalyzeRun) else None
    port = bound_port(row, body.address.source) if row is not None else None
    if port is None or body.address.coordinate not in port.coordinates:
        raise ProjectFolderInvalid("The run's plan has no such coordinate.")
    choices = ValueLists().choices(port, body.address.coordinate)
    first, count = body.range.first, body.range.count
    return StudioAnalyzeValues(
        count=len(choices), choices=choices.between(first, len(choices) if count is None else first + count),
    )
