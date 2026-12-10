"""Pydantic models for graph specifications."""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Iterator, Mapping
from types import UnionType
from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple, Union, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator
from feedbax.contracts.base import SharedModel
from feedbax.contracts.studio_refinements import validate_cross_field_refinements

from feedbax.contracts.acausal import ACAUSAL_GRAPH_SCHEMA_ID, AcausalGraphSpec
from feedbax.contracts._causal_inputs import InputDriverConflict, input_driver_conflicts
from feedbax.contracts.array_values import _parse_array_value_payload
from feedbax.contracts.value_schema import ValueSchema


GRAPH_SPEC_SCHEMA_ID = "feedbax.spec.graph"
GRAPH_SPEC_SCHEMA_VERSION = "feedbax.spec.graph.v6"


STUDIO_VALUE_SPEC_SCHEMA_VERSION = "feedbax.spec.studio.value.v2"
LEGACY_STUDIO_VALUE_SPEC_SCHEMA_V1 = "feedbax.spec.studio.value.v1"
LEGACY_STUDIO_VALUE_SPEC_FRONTEND_SCHEMA_V1 = "feedbax.studio.value.v1"
STUDIO_VALUE_SPEC_SCHEMA_ID = "feedbax.spec.studio.value"


def _is_value_spec_like_payload(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    schema_id = value.get("schema_id")
    schema_version = value.get("schema_version")
    return (
        schema_id == STUDIO_VALUE_SPEC_SCHEMA_ID
        or (isinstance(schema_version, str) and schema_version.startswith("feedbax.studio.value."))
        or (
            isinstance(schema_version, str)
            and schema_version.startswith(f"{STUDIO_VALUE_SPEC_SCHEMA_ID}.")
        )
    )


def _validate_nested_value_specs(value: Any) -> Any:
    array_value = _parse_array_value_payload(value)
    if array_value is not None:
        return array_value.model_dump(mode="json")
    if _is_value_spec_like_payload(value):
        return StudioValueSpec.model_validate(value).model_dump(mode="json", exclude_none=True)
    if isinstance(value, list):
        return [_validate_nested_value_specs(item) for item in value]
    if isinstance(value, dict):
        return {key: _validate_nested_value_specs(item) for key, item in value.items()}
    return value


# Use Any for nested param values to avoid recursive type issues
ParamValue = Union[int, float, str, bool, None, List[Any], Dict[str, Any]]


class ParamSchema(BaseModel):
    """Schema for a component parameter."""

    model_config = ConfigDict(extra="forbid")

    name: str
    type: Literal["int", "float", "bool", "str", "enum", "array", "object", "bounds2d"]
    default: Optional[ParamValue] = None
    min: Optional[float] = None
    max: Optional[float] = None
    step: Optional[float] = None
    options: Optional[List[str]] = None
    option_labels: Optional[Dict[str, str]] = None
    option_fields: Optional[Dict[str, List[str]]] = None
    """For a choice among options that each read some of the component's other fields, those fields by option."""
    option_descriptions: Optional[Dict[str, str]] = None
    required: bool = False
    nested_schema: Optional[List["ParamSchema"]] = None


def parameter_schema_from_model(
    model: type[BaseModel], *, properties: Mapping[str, Any] | None = None,
) -> tuple[ParamSchema, ...]:
    """Project authored model fields into the shared authoring controls."""
    if properties is None:
        properties = model.model_json_schema(by_alias=False).get("properties", {})
    schemas: list[ParamSchema] = []
    for name, model_field in model.model_fields.items():
        field_schema = properties.get(name, {})
        extra = field_schema.get("feedbax", {})
        annotation = model_field.annotation
        origin = get_origin(annotation)
        args = tuple(arg for arg in get_args(annotation) if arg is not type(None))
        base = args[0] if origin in (Union, UnionType) and len(args) == 1 else annotation
        options = get_args(base) if get_origin(base) is Literal else ()
        text_options = options if all(isinstance(option, str) for option in options) else ()
        if options and not text_options:
            base = type(options[0]) if len({type(item) for item in options}) == 1 else object
        if extra.get("type"):
            field_type = extra["type"]
        elif text_options:
            field_type = "enum"
        elif base is bool:
            field_type = "bool"
        elif base is int:
            field_type = "int"
        elif base is float:
            field_type = "float"
        elif base is str:
            field_type = "str"
        elif get_origin(base) in (list, tuple):
            field_type = "array"
        elif get_origin(base) in (dict, Mapping):
            field_type = "object"
        else:
            field_type = "object"
        default = field_schema.get("default")
        schemas.append(
            ParamSchema(
                name=name,
                type=field_type,
                default=default,
                required=bool(extra.get("required", model_field.is_required())),
                min=next(
                    (item.ge for item in model_field.metadata if hasattr(item, "ge")),
                    None,
                ),
                max=next(
                    (item.le for item in model_field.metadata if hasattr(item, "le")),
                    None,
                ),
                step=extra.get("step"),
                options=extra.get("options") or (list(text_options) if text_options else None),
                option_labels=extra.get("option_labels"),
                option_fields=extra.get("option_fields"),
                option_descriptions=extra.get("option_descriptions"),
                nested_schema=extra.get("nested_schema"),
            )
        )
    return tuple(schemas)


class ComponentSpec(SharedModel):
    """Specification for a component instance in a graph."""

    type: str
    params: Dict[str, ParamValue] = Field(default_factory=dict)
    revision: Optional[Annotated[StrictInt, Field(gt=0)]] = None
    input_ports: List[str] = Field(default_factory=list)
    output_ports: List[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def validate_value_spec_params(cls, data: Any) -> Any:
        """Normalize typed parameter declarations instead of passing dicts through."""
        if isinstance(data, dict) and isinstance(data.get("params"), dict):
            return {
                **data,
                "params": {
                    key: _validate_nested_value_specs(value)
                    for key, value in data["params"].items()
                },
            }
        return data


class ParameterConstraintSpec(SharedModel):
    """Structural constraint for a graph node parameter array.

    ``mask`` uses trainability semantics: truthy entries keep the parameter value,
    while falsy entries are projected to ``value`` at initialization and after
    optimizer updates.
    """

    node: str
    role: str
    mask: ParamValue
    value: ParamValue = 0.0


WIRE_ID_PATTERN = r"^[A-Za-z0-9_-]+$"


def derived_wire_id(wire_id: str | None, node: str, segment: str) -> str | None:
    """Name a generated segment of an explicitly addressed authored wire."""
    if wire_id is None:
        return None
    from feedbax.contracts.canonical_json import canonical_json_v2_bytes

    return "wire-" + hashlib.sha256(canonical_json_v2_bytes([wire_id, node, segment])).hexdigest()


class WireSpec(SharedModel):
    """Specification for a wire connecting two ports.

    A recurrent `state_output` initializer can opt into
    `seed_channel_history` when it feeds a Channel directly or through Ravel or SelectState.
    Fresh trial preparation then repeats the initial sample through the delay.
    """

    id: str | None = Field(default=None, pattern=WIRE_ID_PATTERN, exclude_if=lambda value: value is None)
    source_node: str
    source_port: str
    target_node: str
    target_port: str
    recurrent_initializer: Optional[Dict[str, Any]] = None

    @property
    def is_recurrent(self) -> bool:
        return self.recurrent_initializer is not None

    def authored_id(self) -> str:
        """Address an older wire without changing its stored model identity."""
        if self.id is not None:
            return self.id
        from feedbax.contracts.canonical_json import canonical_json_v2_bytes

        endpoints = [self.source_node, self.source_port, self.target_node, self.target_port]
        return "wire-" + hashlib.sha256(canonical_json_v2_bytes(endpoints)).hexdigest()


class AdditiveGraphChannelTargetSpec(SharedModel):
    """Target for a named additive graph-channel adapter."""

    kind: Literal["edge", "input"]
    target_node: str
    target_port: str
    source_node: Optional[str] = None
    source_port: Optional[str] = None

    @model_validator(mode="after")
    def validate_target(self) -> "AdditiveGraphChannelTargetSpec":
        validate_cross_field_refinements(type(self).__name__, self)
        return self


class AdditiveGraphChannelAdapterSpec(SharedModel):
    """Named external additive input to materialize into a graph."""

    label: str
    input_key: str
    target: AdditiveGraphChannelTargetSpec
    adapter_node: Optional[str] = None
    payload_shape: Optional[List[int]] = None
    payload_dtype: Optional[str] = None
    provenance_role: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DerivedDimensionRuleSpec(SharedModel):
    """Rule that derives one node builder parameter from resolved graph shapes."""

    node: str
    param: str
    source: Literal["input_port"] = "input_port"
    port: str
    axis: int = -1
    metadata: Dict[str, Any] = Field(default_factory=dict)


class UserPortSpec(SharedModel):
    """User-defined ports for a subgraph."""

    inputs: List[str] = Field(default_factory=list)
    outputs: List[str] = Field(default_factory=list)


class CanvasPositionSpec(BaseModel):
    """Canvas x/y position."""

    x: float
    y: float


class CanvasSizeSpec(BaseModel):
    """Canvas width/height dimensions."""

    width: float
    height: float


class CanvasViewportSpec(CanvasPositionSpec):
    """Canvas viewport including zoom."""

    zoom: float


class TapPositionSpec(SharedModel):
    """Tap placement relative to graph nodes."""

    afterNode: str
    targetNode: Optional[str] = None


class TapTransform(SharedModel):
    """Transform applied by a tap."""

    type: str
    params: Dict[str, ParamValue] = Field(default_factory=dict)
    intervention: Optional["StudioInterventionTransformSpec"] = None


class TapSpec(SharedModel):
    """Specification for a tap (probe or intervention point)."""

    id: str
    type: Literal["probe", "intervention"]
    position: TapPositionSpec
    paths: Dict[str, str] = Field(default_factory=dict)
    transform: Optional[TapTransform] = None


class BarnacleSpec(SharedModel):
    """Specification for a barnacle (attached probe/intervention)."""

    id: str
    kind: Literal["probe", "intervention"]
    timing: Literal["input", "output"]
    label: str
    read_paths: List[str] = Field(default_factory=list)
    write_paths: List[str] = Field(default_factory=list)
    transform: str = ""


class RetentionPolicySpec(SharedModel):
    """How long a selected observable must be retained during execution."""

    mode: Literal["stream", "window", "trajectory"] = "trajectory"
    window_size: Optional[int] = None
    order: Optional[int] = None
    reason: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RetainedObservableTargetSpec(SharedModel):
    """Target of a retained observable/probe."""

    kind: Literal[
        "port",
        "edge",
        "graph_output",
        "recurrent_carry",
        "state_path",
        "task_data",
    ]
    selector: str
    node_id: Optional[str] = None
    port: Optional[str] = None
    edge_id: Optional[str] = None
    path: Optional[str] = None
    timing: Optional[Literal["input", "output", "step", "initial", "final"]] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RetainedObservableSpec(SharedModel):
    """Declarative probe/data-retention request.

    This replaces treating probes as default graph nodes. A retained
    observable may attach to a port, edge, graph output, recurrent carry,
    state path, or task data selector, and can be consumed by losses,
    rollout artifacts, Studio Data projection, or analysis.
    """

    id: str = Field(default_factory=lambda: f"observable:{uuid.uuid4().hex}")
    label: Optional[str] = None
    selector: Optional[str] = None
    target: Optional[RetainedObservableTargetSpec] = None
    retention: RetentionPolicySpec = Field(default_factory=RetentionPolicySpec)
    value_schema: Optional[ValueSchema] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class AnalysisInputConsumerSpec(BaseModel):
    """Studio consumer metadata for an analysis input requirement."""

    page_id: Optional[str] = None
    node_id: Optional[str] = None
    input_port: Optional[str] = None
    analysis_type: Optional[str] = None
    role: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class GraphMetadata(SharedModel):
    """Metadata for a graph."""

    name: str
    description: Optional[str] = None
    created_at: str
    updated_at: str
    version: str = "1.0.0"
    save_revision: int = Field(
        default=0,
        ge=0,
        description="Optimistic-concurrency revision for Studio project saves.",
    )
    author: Optional[str] = None
    tags: Optional[List[str]] = None


class GraphSpec(SharedModel):
    """Complete specification for a computation graph."""

    schema_id: Literal[GRAPH_SPEC_SCHEMA_ID] = Field(
        default=GRAPH_SPEC_SCHEMA_ID,
        description="Stable machine-readable schema identity for GraphSpec payloads.",
    )
    schema_version: Literal[GRAPH_SPEC_SCHEMA_VERSION] = Field(
        default=GRAPH_SPEC_SCHEMA_VERSION,
        description="Machine-readable GraphSpec schema version.",
    )
    step_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    nodes: Dict[str, ComponentSpec] = Field(default_factory=dict)
    wires: List[WireSpec] = Field(default_factory=list)
    additive_channel_adapters: List[AdditiveGraphChannelAdapterSpec] = Field(default_factory=list)
    input_ports: List[str] = Field(default_factory=list)
    output_ports: List[str] = Field(default_factory=list)
    input_bindings: Dict[str, Tuple[str, str]] = Field(default_factory=dict)
    output_bindings: Dict[str, Tuple[str, str]] = Field(default_factory=dict)
    subgraphs: Optional[Dict[str, "GraphSubgraphSpec"]] = None
    derived_dimensions: List[DerivedDimensionRuleSpec] = Field(default_factory=list)
    barnacles: Optional[Dict[str, List[BarnacleSpec]]] = None
    user_ports: Optional[Dict[str, UserPortSpec]] = None
    taps: Optional[List[TapSpec]] = None
    retained_observables: Optional[List[RetainedObservableSpec]] = None
    parameter_constraints: List[ParameterConstraintSpec] = Field(default_factory=list)
    metadata: Optional[GraphMetadata] = None

    @model_validator(mode="after")
    def _unique_wire_ids(self) -> "GraphSpec":
        validate_cross_field_refinements("GraphSpec", self)
        return self

    @field_validator("subgraphs", mode="before")
    @classmethod
    def validate_subgraph_schema_family(cls, value: Any) -> Any:
        if value is None:
            return None
        if not isinstance(value, dict):
            return value
        from feedbax.contracts.acausal import ACAUSAL_GRAPH_SCHEMA_ID, AcausalGraphSpec

        subgraphs: dict[str, GraphSubgraphSpec] = {}
        for node_id, raw_subgraph in value.items():
            if isinstance(raw_subgraph, (GraphSpec, AcausalGraphSpec)):
                subgraphs[str(node_id)] = raw_subgraph
                continue
            if not isinstance(raw_subgraph, dict):
                raise ValueError(
                    "GraphSpec.subgraphs values must be schema-bearing graph payloads: "
                    f"node_id={node_id!r}, value_type={type(raw_subgraph).__name__}"
                )
            schema_id = raw_subgraph.get("schema_id", GRAPH_SPEC_SCHEMA_ID)
            if schema_id == GRAPH_SPEC_SCHEMA_ID:
                subgraphs[str(node_id)] = GraphSpec.model_validate(raw_subgraph)
            elif schema_id == ACAUSAL_GRAPH_SCHEMA_ID:
                subgraphs[str(node_id)] = AcausalGraphSpec.model_validate(raw_subgraph)
            else:
                raise ValueError(
                    "Unsupported GraphSpec subgraph schema_id: "
                    f"node_id={node_id!r}, schema_id={schema_id!r}, "
                    f"expected one of {GRAPH_SPEC_SCHEMA_ID!r}, {ACAUSAL_GRAPH_SCHEMA_ID!r}"
                )
        return subgraphs


GraphSubgraphSpec = Union[GraphSpec, AcausalGraphSpec]


def graph_input_driver_conflicts(
    graph: GraphSpec, base_path: str = ""
) -> Iterator[InputDriverConflict]:
    """Find competing drivers in a causal graph and its causal interiors."""
    yield from input_driver_conflicts(graph.wires, graph.input_bindings, base_path)
    for node, subgraph in (graph.subgraphs or {}).items():
        if isinstance(subgraph, GraphSpec):
            token = node.replace("~", "~0").replace("/", "~1")
            yield from graph_input_driver_conflicts(subgraph, f"{base_path}/subgraphs/{token}")


class GraphInteriorDomainMismatch(ValueError):
    """Raised when a consumer receives a subgraph from an unsupported domain."""


def schema_id_for_subgraph(subgraph: GraphSubgraphSpec | Mapping[str, Any]) -> str | None:
    """Return the stable schema id for a causal or acausal subgraph payload."""
    if isinstance(subgraph, GraphSpec):
        return GRAPH_SPEC_SCHEMA_ID
    if isinstance(subgraph, AcausalGraphSpec):
        return ACAUSAL_GRAPH_SCHEMA_ID
    schema_id = subgraph.get("schema_id") if isinstance(subgraph, dict) else None
    return schema_id if isinstance(schema_id, str) else None


def expected_subgraph_schema_id_for_domain(domain_id: str | None) -> str | None:
    """Return the interior schema id for domains this backend can distinguish."""
    if domain_id is None:
        return None
    if domain_id == "feedbax.domain.causal":
        return GRAPH_SPEC_SCHEMA_ID
    if domain_id in {"feedbax.domain.acausal", "feedbax.domain.mechanics"}:
        return ACAUSAL_GRAPH_SCHEMA_ID
    return None


def require_causal_subgraph(
    subgraph: GraphSubgraphSpec,
    *,
    node_name: str,
    node_type: str,
    consumer: str,
) -> GraphSpec:
    """Return a causal subgraph or raise a typed domain-mismatch error."""
    if isinstance(subgraph, GraphSpec):
        return subgraph
    raise GraphInteriorDomainMismatch(
        f"{consumer} requires a causal GraphSpec interior for node {node_name!r} "
        f"({node_type}), but received schema_id={ACAUSAL_GRAPH_SCHEMA_ID!r}. "
        "Acausal interiors must be handled by an acausal domain compiler."
    )


def validate_subgraph_domain(
    subgraph: GraphSubgraphSpec,
    *,
    expected_domain: str | None,
    node_name: str,
    node_type: str,
    consumer: str,
) -> None:
    """Raise when a subgraph payload does not match the node's interior domain."""
    expected_schema_id = expected_subgraph_schema_id_for_domain(expected_domain)
    actual_schema_id = schema_id_for_subgraph(subgraph)
    if expected_schema_id is None or actual_schema_id == expected_schema_id:
        return
    raise GraphInteriorDomainMismatch(
        f"{consumer} received an interior for node {node_name!r} ({node_type}) "
        f"with schema_id={actual_schema_id!r}, but domain {expected_domain!r} "
        f"requires schema_id={expected_schema_id!r}."
    )


class EdgeRoutingPoint(BaseModel):
    """A point in edge routing."""

    x: float
    y: float


class EdgeRouting(BaseModel):
    """Routing information for an edge."""

    style: Literal["bezier", "elbow"] = "bezier"
    points: List[EdgeRoutingPoint] = Field(default_factory=list)


class EdgeUIState(BaseModel):
    """UI state for an edge."""

    routing: EdgeRouting


class NodeUIState(BaseModel):
    """UI state for a node."""

    position: CanvasPositionSpec
    label: Optional[str] = None
    collapsed: bool = False
    selected: bool = False
    reversed: bool = False
    size: Optional[CanvasSizeSpec] = None


class TapUIState(BaseModel):
    """UI state for a tap."""

    position: CanvasPositionSpec
    selected: Optional[bool] = None


class AssemblyViewUIState(BaseModel):
    """Optional mechanics assembly-view UI state.

    This is view-only state. Older graph payloads omit it and load with the
    defaults below; the acausal graph remains the only persisted model.
    """

    active_view: Literal["graph", "assembly", "split"] = "graph"
    expanded_rows: List[str] = Field(default_factory=list)
    selected_row: Optional[str] = None
    split_ratio: float = 0.42


class GraphUIState(BaseModel):
    """UI state for the entire graph."""

    viewport: CanvasViewportSpec = Field(
        default_factory=lambda: CanvasViewportSpec(x=0, y=0, zoom=1)
    )
    node_states: Dict[str, NodeUIState] = Field(default_factory=dict)
    edge_states: Optional[Dict[str, EdgeUIState]] = None
    subgraph_states: Optional[Dict[str, "GraphUIState"]] = None
    tap_states: Optional[Dict[str, TapUIState]] = None
    assembly_view: Optional[AssemblyViewUIState] = None

















class StudioSelectorRef(BaseModel):
    """Typed reference to a schema-backed Studio selector target."""

    namespace: Literal[
        "graph_port",
        "graph_edge",
        "graph_output",
        "recurrent_carry",
        "retained_observable",
        "probe",
        "state_path",
        "task_object",
        "task_data",
        "task_binding",
        "mechanics_object",
        "biomechanics_object",
        "artifact_field",
        "analysis_output",
        "custom",
    ]
    compact: str
    target_id: Optional[str] = None
    path: Optional[str] = None
    expected_shape: Optional[List[Any]] = None
    dtype: Optional[str] = None
    units: Optional[str] = None
    frame: Optional[str] = None
    role: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class StudioValueEnumerableSpec(BaseModel):
    """Enumerable ValueSpec axis payload consumed by train matrix expansion."""

    model_config = ConfigDict(extra="forbid")

    form: Literal["list", "range", "sampler"]
    values: Optional[List[Any]] = None
    start: Optional[float] = None
    stop: Optional[float] = None
    count: Optional[int] = None
    scale: Literal["linear", "log"] = "linear"
    sampler: Optional[Dict[str, Any]] = None
    n: Optional[int] = None

    @model_validator(mode="after")
    def validate_form_payload(self) -> "StudioValueEnumerableSpec":
        validate_cross_field_refinements(type(self).__name__, self)
        return self


class StudioValueVariationSpec(BaseModel):
    """Where and how a Studio value varies."""

    model_config = ConfigDict(extra="forbid")

    scope: Literal["fixed", "snapshot", "run", "replicate", "trial", "epoch", "timestep", "sweep"]
    enumerable: Optional[StudioValueEnumerableSpec] = None
    stochastic_policy: Optional[Literal["shared_per_run", "resample_per_replicate"]] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_scope_payload(self) -> "StudioValueVariationSpec":
        validate_cross_field_refinements(type(self).__name__, self)
        return self


def _legacy_value_form(mode: Any) -> str:
    return "literal" if mode == "constant" else str(mode)


def _legacy_variation(data: Dict[str, Any]) -> Dict[str, Any]:
    mode = data.get("mode")
    metadata = dict(data.get("metadata") or {})
    scope = data.get("sampling_scope") or ("fixed" if mode == "constant" else "run")
    if scope == "replicate":
        policy = "resample_per_replicate"
    elif scope == "run":
        policy = "shared_per_run"
    else:
        policy = None
    variation: Dict[str, Any] = {
        "scope": scope,
        "metadata": {"migrated_from_sampling_scope": data.get("sampling_scope")},
    }
    if policy:
        variation["stochastic_policy"] = policy
    if metadata.get("indexed_constant") is True:
        values = data.get("value") if isinstance(data.get("value"), list) else [data.get("value")]
        variation["scope"] = "sweep"
        variation["enumerable"] = {"form": "list", "values": values}
    elif scope == "sweep" and isinstance(data.get("distribution"), dict):
        distribution = data["distribution"]
        parameters = distribution.get("parameters")
        if distribution.get("family") == "categorical" and isinstance(parameters, dict):
            values = parameters.get("values")
            if isinstance(values, list):
                variation["enumerable"] = {"form": "list", "values": values}
        if "enumerable" not in variation:
            n = metadata.get("sweep_n") or metadata.get("axis_count")
            if not isinstance(n, int):
                raise ValueError("legacy distribution sweep ValueSpec requires metadata.sweep_n")
            variation["enumerable"] = {"form": "sampler", "sampler": distribution, "n": n}
    return variation


class StudioValueSpec(BaseModel):
    """Declarative value used by Studio task timelines and parameter fields."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = STUDIO_VALUE_SPEC_SCHEMA_VERSION
    value_form: Literal[
        "literal", "reference", "expression", "function", "schedule", "distribution"
    ]
    variation: StudioValueVariationSpec = Field(
        default_factory=lambda: StudioValueVariationSpec(scope="fixed")
    )
    mode: str
    value: Optional[Any] = None
    reference: Optional[StudioSelectorRef] = None
    expression: Optional[str] = None
    function_id: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None
    distribution: Optional[Dict[str, Any]] = None
    schedule: Optional[Dict[str, Any]] = None
    sampling_scope: Optional[str] = None
    dtype: Optional[str] = None
    shape: Optional[List[Any]] = None
    units: Optional[str] = None
    frame: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def migrate_legacy_value_spec(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        version = data.get("schema_version", LEGACY_STUDIO_VALUE_SPEC_SCHEMA_V1)
        if version == STUDIO_VALUE_SPEC_SCHEMA_VERSION:
            if "mode" not in data and "value_form" in data:
                mode = "constant" if data["value_form"] == "literal" else data["value_form"]
                return {**data, "mode": mode}
            return data
        if version not in {
            LEGACY_STUDIO_VALUE_SPEC_SCHEMA_V1,
            LEGACY_STUDIO_VALUE_SPEC_FRONTEND_SCHEMA_V1,
        }:
            raise ValueError(
                f"unsupported StudioValueSpec schema_version {version!r}; "
                f"expected {STUDIO_VALUE_SPEC_SCHEMA_VERSION}"
            )
        if "mode" not in data:
            raise ValueError("legacy StudioValueSpec requires mode")
        return {
            **data,
            "schema_version": STUDIO_VALUE_SPEC_SCHEMA_VERSION,
            "value_form": _legacy_value_form(data["mode"]),
            "variation": _legacy_variation(data),
        }

    @model_validator(mode="after")
    def validate_value_variation(self) -> "StudioValueSpec":
        validate_cross_field_refinements(type(self).__name__, self)
        return self


class StudioInterventionValueBounds(BaseModel):
    """Optional lower and upper bounds for clamp-style interventions."""

    min: Optional[Any] = None
    max: Optional[Any] = None


class StudioInterventionTransformSpec(BaseModel):
    """Narrow Studio-authored intervention semantics for graph taps."""

    operation: str
    target_selector: Optional[StudioSelectorRef] = None
    value: Optional[StudioValueSpec] = None
    bounds: Optional[StudioInterventionValueBounds] = None
    parameters: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class StudioTaskDataSpec(BaseModel):
    """Scenario-owned task data that may be bound into a model graph."""

    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    kind: str
    role: Optional[str] = None
    path: str
    bindable: bool
    expected_shape: Optional[List[Any]] = None
    dtype: Optional[str] = None
    units: Optional[str] = None
    frame: Optional[str] = None
    value_spec: Optional[StudioValueSpec] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class StudioTaskBinding(BaseModel):
    """Binding from a scenario task data into a graph input port."""

    model_config = ConfigDict(extra="forbid")

    id: str
    source_data_id: str
    target_node_id: str
    target_port: str
    role: str
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def reject_legacy_task_binding_field_names(cls, data: Any) -> Any:
        if isinstance(data, dict) and "source_output_id" in data:
            raise ValueError(
                "task_binding_spec.bindings[].source_output_id was renamed to "
                "source_data_id in feedbax.spec.studio.task_bindings.v2"
            )
        return data


class StudioTaskBindingSpec(BaseModel):
    """Scenario-owned task data surface and its model bindings."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["feedbax.spec.studio.task_bindings.v3"] = (
        "feedbax.spec.studio.task_bindings.v3"
    )
    exposed_data: List[StudioTaskDataSpec] = Field(default_factory=list)
    bindings: List[StudioTaskBinding] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def reject_legacy_task_binding_contract(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        if data.get("schema_version") == "feedbax.studio.task_bindings.v1":
            raise ValueError(
                "feedbax.studio.task_bindings.v1 is no longer accepted; use "
                "feedbax.spec.studio.task_bindings.v2 with exposed_data and source_data_id"
            )
        if "exposed_outputs" in data:
            raise ValueError(
                "task_binding_spec.exposed_outputs was renamed to exposed_data in "
                "feedbax.spec.studio.task_bindings.v2"
            )
        return data









class SemanticAnchor(BaseModel):
    """Stable reference from presentation state to one authored semantic element."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    semantic_document_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    authored_path: str = Field(pattern=r"^/")




























class ValidationError(BaseModel):
    """A validation error."""

    type: str
    message: str
    location: Optional[Dict[str, str]] = None


class ValidationWarning(BaseModel):
    """A validation warning."""

    type: str
    message: str
    location: Optional[Dict[str, str]] = None


class ValidationResult(BaseModel):
    """Result of graph validation."""

    valid: bool
    errors: List[ValidationError] = Field(default_factory=list)
    warnings: List[ValidationWarning] = Field(default_factory=list)
    cycles: List[List[str]] = Field(default_factory=list)


# Enable forward references
AcausalGraphSpec.model_rebuild(
    _types_namespace={"ComponentSpec": ComponentSpec, "GraphMetadata": GraphMetadata}
)
GraphSpec.model_rebuild(_types_namespace={"AcausalGraphSpec": AcausalGraphSpec})
GraphUIState.model_rebuild()
ParamSchema.model_rebuild()


def task_binding_id(source_data_id: str, node_id: str, port: str) -> str:
    return f"task:{source_data_id}->{node_id}:{port}"
