"""Versioned schema migration registries for durable Feedbax artifacts and specs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from feedbax.contracts.artifact_custody import (
    CONTENT_BINDING_SCHEMA_ID,
    CONTENT_BINDING_SCHEMA_VERSION,
    CONTENT_MANIFEST_REF_SCHEMA_ID,
    CONTENT_MANIFEST_REF_SCHEMA_VERSION,
    CONTENT_TREE_SCHEMA_ID,
    CONTENT_TREE_SCHEMA_VERSION,
)
from feedbax.contracts.component import (
    COMPONENT_DEFINITION_SCHEMA_ID,
    COMPONENT_DEFINITION_SCHEMA_VERSION,
)
from feedbax.contracts.expressions import (
    PATH_EXPRESSION_SCHEMA_ID,
    PATH_EXPRESSION_SCHEMA_VERSION,
)
from feedbax.contracts.domain import (
    DOMAIN_COMPILE_REPORT_SCHEMA_ID,
    DOMAIN_COMPILE_REPORT_SCHEMA_VERSION,
)
from feedbax.contracts.figure_layout import (
    DATA_DERIVED_AXIS_RANGE_SCHEMA_ID,
    DATA_DERIVED_AXIS_RANGE_SCHEMA_VERSION,
)
from feedbax.contracts.graph import (
    GRAPH_SPEC_SCHEMA_ID,
    GRAPH_SPEC_SCHEMA_VERSION,
    GraphSpec,
)
from feedbax.contracts.acausal import (
    ACAUSAL_GRAPH_SCHEMA_ID,
    ACAUSAL_GRAPH_SCHEMA_VERSION,
    AcausalGraphSpec,
)
from feedbax.contracts.representation import (
    REPRESENTATION_SCHEMA_ID,
    REPRESENTATION_SCHEMA_VERSION,
)
from feedbax.contracts.base import ArtifactMigrationRecord
from feedbax.contracts.manifest import (
    EVALUATION_RUN_SPEC_SCHEMA_ID,
    EVALUATION_RUN_SPEC_SCHEMA_VERSION,
    EVALUATION_RUN_MANIFEST_SCHEMA_VERSION,
)
from feedbax.contracts.manifest import (
    SCHEMA_VERSION as MANIFEST_SCHEMA_VERSION,
)
from feedbax.contracts.schema_namespace import (
    SchemaNamespaceKind,
    validate_schema_identity,
    validate_schema_version,
)
from feedbax.contracts.studio_api import (
    STUDIO_API_TRANSPORT_SCHEMA_ID,
    STUDIO_API_TRANSPORT_SCHEMA_VERSION,
)
from feedbax.contracts.scientific_compiler_schema import (
    COMPILATION_FAILURE_SCHEMA_ID,
    COMPILATION_FAILURE_SCHEMA_VERSION,
    COMPILATION_RECORD_SCHEMA_ID,
    COMPILATION_RECORD_SCHEMA_VERSION,
    GRAPH_DOCUMENT_SCHEMA_ID,
    GRAPH_DOCUMENT_SCHEMA_VERSION,
    RESOLVED_GRAPH_SCHEMA_ID,
    RESOLVED_GRAPH_SCHEMA_VERSION,
)

RUN_CONFORMANCE_SCHEMA_ID = "feedbax.run_conformance"
RUN_CONFORMANCE_SCHEMA_VERSION = "feedbax.run_conformance.v2"
REALIZED_DEPLOYMENT_RECORD_SCHEMA_ID = "feedbax.manifest.realized_deployment"
REALIZED_DEPLOYMENT_RECORD_SCHEMA_VERSION = "feedbax.manifest.realized_deployment.v1"
RUN_ASSEMBLY_REQUEST_SCHEMA_ID = "feedbax.spec.run_assembly_request"
RUN_ASSEMBLY_REQUEST_SCHEMA_VERSION = "feedbax.spec.run_assembly_request.v9"
STUDIO_TRAINING_ASSEMBLY_SCHEMA_ID = "feedbax.spec.studio.training_assembly"
STUDIO_TRAINING_ASSEMBLY_SCHEMA_VERSION = "feedbax.spec.studio.training_assembly.v1"
TRAINING_DIAGNOSTICS_SCHEMA_ID = "feedbax.manifest.training_diagnostics"
TRAINING_DIAGNOSTICS_SCHEMA_VERSION = "feedbax.manifest.training_diagnostics.v4"

MigrationPayload = Mapping[str, Any]
ComponentParamMigrationFn = Callable[[dict[str, Any]], dict[str, Any]]


class MigrationError(ValueError):
    """Base class for Feedbax artifact migration failures."""


class UnknownSpecFamily(MigrationError):
    """Raised when a structured spec kind is not registered."""


class UnsupportedSpecVersion(MigrationError):
    """Raised when a structured spec version cannot be accepted or migrated."""


class UnsupportedComponentMigration(MigrationError):
    """Raised when a component ID or parameter schema cannot be migrated."""


class MissingComponentOwner(UnsupportedComponentMigration):
    """Raised when a durable component ID does not name a loadable owner."""


@dataclass(frozen=True)
class ComponentMigration:
    """One deterministic component type or parameter-schema migration edge."""

    source_type: str
    target_type: str
    migration_id: str
    owner: str
    target_param_schema_version: str
    source_param_schema_version: str | None = None
    migrate_params: ComponentParamMigrationFn | None = None
    description: str = ""
    matches_unversioned: Callable[[Mapping[str, Any]], bool] | None = None

    def __post_init__(self) -> None:
        if not self.target_param_schema_version:
            raise ValueError("Component migration requires an explicit target parameter version")

    def apply(
        self,
        params: Mapping[str, Any],
        *,
        source_param_schema_version: str | None = None,
    ) -> tuple[str, dict[str, Any], str]:
        """Apply this component edge to a parameter payload."""
        if source_param_schema_version != self.source_param_schema_version:
            raise UnsupportedComponentMigration(
                "Unsupported component parameter schema version: "
                f"type={self.source_type!r}, owner={self.owner!r}, "
                f"source_version={source_param_schema_version!r}, "
                f"expected_source_version={self.source_param_schema_version!r}, "
                f"target_type={self.target_type!r}, "
                f"target_version={self.target_param_schema_version!r}"
            )
        migrated = dict(params)
        if self.migrate_params is not None:
            migrated = self.migrate_params(migrated)
        return self.target_type, migrated, self.target_param_schema_version


@dataclass(frozen=True)
class SpecSchemaFamily:
    """Identity and current schema version for one structured spec family.

    Attributes:
        kind: Stable public kind, usually the provider schema/model name.
        current_version: Current accepted version for this family.
        schema_id: Stable namespaced schema identity. Defaults to ``kind``.
        description: Short human-facing context for registry consumers.
        namespace: Resolved governed namespace for this family.
    """

    kind: str
    current_version: str
    schema_id: str | None = None
    description: str = ""
    namespace: SchemaNamespaceKind | None = None

    @property
    def identity(self) -> str:
        """Return the stable schema identity for this family."""
        return self.schema_id or self.kind


@dataclass(frozen=True)
class SpecMigrationResult:
    """A structured spec payload accepted at its current version."""

    kind: str
    schema_id: str
    source_version: str
    target_version: str
    payload: dict[str, Any]
    migration_records: list[ArtifactMigrationRecord]


class SpecSchemaRegistry:
    """Schema identity and current version of each structured spec family."""

    def __init__(self) -> None:
        self._families: dict[str, SpecSchemaFamily] = {}

    def register_family(self, family: SpecSchemaFamily) -> None:
        """Register one structured spec family.

        Raises:
            ValueError: If the kind or current version is empty, or already registered.
        """
        if not family.kind:
            raise ValueError("Structured spec family kind must be non-empty")
        if not family.current_version:
            raise ValueError("Structured spec family current_version must be non-empty")
        if family.kind in self._families:
            raise ValueError(f"Structured spec family already registered: {family.kind!r}")
        namespace = validate_schema_identity(family.identity, family=family.kind)
        validate_schema_version(family.current_version, family=family.kind)
        if family.namespace is not None and namespace != family.namespace:
            raise ValueError(
                "Structured spec family namespace mismatch: "
                f"kind={family.kind!r}, schema_id={family.identity!r}, "
                f"declared={family.namespace.value!r}, resolved={namespace.value!r}"
            )
        self._families[family.kind] = (
            family if family.namespace is not None else replace(family, namespace=namespace)
        )

    def families(self) -> tuple[SpecSchemaFamily, ...]:
        """Return registered families sorted by kind."""
        return tuple(self._families[kind] for kind in sorted(self._families))

    def resolve(self, kind: str) -> SpecSchemaFamily:
        """Return the schema family for ``kind`` or raise a clear diagnostic."""
        try:
            return self._families[kind]
        except KeyError as exc:
            known = ", ".join(sorted(self._families)) or "<none>"
            raise UnknownSpecFamily(
                f"Unknown Feedbax structured spec family {kind!r}; known families: {known}"
            ) from exc

    def current_version(self, kind: str) -> str:
        """Return the current version registered for a structured spec kind."""
        return self.resolve(kind).current_version

    def check(
        self,
        kind: str,
        payload: MigrationPayload,
        *,
        source_version: str | None = None,
        target_version: str | None = None,
        assume_current: bool = False,
    ) -> SpecMigrationResult:
        """Accept a structured spec payload at the expected version, or refuse it.

        The expected version is ``target_version`` or the family's current
        version. A payload with no ``schema_version`` is refused unless
        ``assume_current`` is set by a caller that is deliberately stamping a
        new current spec payload.

        Raises:
            UnsupportedSpecVersion: If the version found is not the one expected.
        """
        family = self.resolve(kind)
        payload_dict = dict(payload)
        expected = target_version or family.current_version
        found = source_version or _payload_schema_version(payload_dict)
        if found is None:
            if not assume_current:
                raise UnsupportedSpecVersion(
                    "Structured spec payload is missing schema_version: "
                    f"kind={family.kind!r}, schema_id={family.identity!r}, "
                    f"expected_version={expected!r}"
                )
            found = family.current_version
        if found != expected:
            raise UnsupportedSpecVersion(
                "Unsupported Feedbax structured spec version: "
                f"kind={family.kind!r}, schema_id={family.identity!r}, "
                f"found_version={found!r}, expected_version={expected!r}"
            )
        return SpecMigrationResult(
            kind=family.kind,
            schema_id=family.identity,
            source_version=found,
            target_version=expected,
            payload=payload_dict,
            migration_records=[],
        )


def _payload_schema_version(payload: Mapping[str, Any]) -> str | None:
    schema_version = payload.get("schema_version")
    return schema_version if isinstance(schema_version, str) and schema_version else None


def _mapping_payload(payload: Mapping[str, Any] | GraphSpec) -> dict[str, Any]:
    if isinstance(payload, (GraphSpec, AcausalGraphSpec)):
        return payload.model_dump(mode="json")
    return dict(payload)


def _record_with_graph_path(record: ArtifactMigrationRecord, path: str) -> ArtifactMigrationRecord:
    return record.model_copy(
        update={"metadata": {**record.metadata, "graph_path": path}},
    )


def _resolve_graph_component_revisions(
    payload: dict[str, Any], component_registry: Any | None,
) -> dict[str, Any]:
    nodes = payload.get("nodes")
    if component_registry is None or not isinstance(nodes, Mapping):
        return payload
    decoded = {}
    for name, raw_node in nodes.items():
        if not isinstance(raw_node, Mapping):
            decoded[name] = raw_node
            continue
        resolution = component_registry.resolve_component_spec(
            raw_node["type"],
            raw_node.get("params", {}),
            revision=raw_node.get("revision"),
            complete_params=False,
        )
        decoded[name] = {
            **raw_node,
            "type": resolution.type_id, "params": resolution.params, "revision": resolution.revision,
        }
    return {**payload, "nodes": decoded}


def migrate_graph_spec(
    payload: Mapping[str, Any] | GraphSpec,
    *,
    source_version: str | None = None,
    target_version: str | None = None,
    path: str = "graph",
    registry: SpecSchemaRegistry | None = None,
    component_registry: Any | None = None,
    resolve_components: bool = False,
) -> SpecMigrationResult:
    """Read a causal graph and optionally apply registered component revision histories."""
    return _read_graph_spec(
        payload,
        source_version=source_version,
        target_version=target_version,
        path=path,
        registry=registry or default_spec_registry,
        component_registry=component_registry,
        resolve_components=resolve_components,
        acausal=False,
    )


def migrate_acausal_graph_spec(
    payload: Mapping[str, Any] | AcausalGraphSpec,
    *,
    source_version: str | None = None,
    target_version: str | None = None,
    path: str = "graph",
    registry: SpecSchemaRegistry | None = None,
    component_registry: Any | None = None,
    resolve_components: bool = True,
) -> SpecMigrationResult:
    """Read an acausal graph and apply its registered component revision histories."""
    return _read_graph_spec(
        payload,
        source_version=source_version,
        target_version=target_version,
        path=path,
        registry=registry or default_spec_registry,
        component_registry=component_registry,
        resolve_components=resolve_components,
        acausal=True,
    )


def _read_graph_spec(
    payload: Mapping[str, Any] | GraphSpec | AcausalGraphSpec,
    *,
    source_version: str | None,
    target_version: str | None,
    path: str,
    registry: SpecSchemaRegistry,
    component_registry: Any | None,
    resolve_components: bool,
    acausal: bool,
) -> SpecMigrationResult:
    kind = "AcausalGraphSpec" if acausal else "GraphSpec"
    schema = ACAUSAL_GRAPH_SCHEMA_ID if acausal else GRAPH_SPEC_SCHEMA_ID
    payload_dict = _mapping_payload(payload)
    schema_id = payload_dict.get("schema_id")
    if schema_id is not None and schema_id != schema:
        raise UnsupportedSpecVersion(
            f"Unsupported Feedbax {kind} schema identity: "
            f"path={path!r}, schema_id={schema_id!r}, expected={schema!r}"
        )
    result = registry.check(
        kind, payload_dict, source_version=source_version, target_version=target_version,
        assume_current=True,
    )
    current = ACAUSAL_GRAPH_SCHEMA_VERSION if acausal else GRAPH_SPEC_SCHEMA_VERSION
    migrated = dict(result.payload)
    if resolve_components and result.target_version == current:
        migrated = _resolve_graph_component_revisions(migrated, component_registry)
    migrated.setdefault("schema_id", schema)
    migrated.setdefault("schema_version", result.target_version)
    records = [_record_with_graph_path(record, path) for record in result.migration_records]

    if isinstance(subgraphs := migrated.get("subgraphs"), Mapping):
        children = {}
        for node_id, raw_subgraph in sorted(subgraphs.items()):
            if not isinstance(raw_subgraph, (Mapping, GraphSpec, AcausalGraphSpec)):
                children[node_id] = raw_subgraph
                continue
            nested_acausal = acausal or isinstance(raw_subgraph, AcausalGraphSpec) or (
                isinstance(raw_subgraph, Mapping) and
                raw_subgraph.get("schema_id") == ACAUSAL_GRAPH_SCHEMA_ID
            )
            nested = _read_graph_spec(
                raw_subgraph,
                source_version=None,
                target_version=None if nested_acausal != acausal else target_version,
                path=f"{path}.subgraphs[{node_id!r}]",
                registry=registry,
                component_registry=component_registry,
                resolve_components=resolve_components or nested_acausal,
                acausal=nested_acausal,
            )
            children[node_id] = nested.payload
            records.extend(nested.migration_records)
        migrated["subgraphs"] = children

    return replace(result, payload=migrated, migration_records=records)


def _register_default_spec_families(registry: SpecSchemaRegistry) -> None:
    """Populate schema identities for emitted Feedbax spec families."""

    def _family(
        kind: str,
        schema_id: str,
        current_version: str,
        *,
        description: str,
    ) -> SpecSchemaFamily:
        return SpecSchemaFamily(
            kind=kind,
            schema_id=schema_id,
            current_version=current_version,
            description=description,
        )

    families = [
        _family(
            "GraphDocument",
            GRAPH_DOCUMENT_SCHEMA_ID,
            GRAPH_DOCUMENT_SCHEMA_VERSION,
            description="Complete authored semantic graph document.",
        ),
        _family(
            "ResolvedGraph",
            RESOLVED_GRAPH_SCHEMA_ID,
            RESOLVED_GRAPH_SCHEMA_VERSION,
            description="Canonical executable semantic graph with source and key schedules.",
        ),
        _family(
            "CompilationRecord",
            COMPILATION_RECORD_SCHEMA_ID,
            COMPILATION_RECORD_SCHEMA_VERSION,
            description="Successful graph compilation evidence with structured diagnostics.",
        ),
        _family(
            "CompilationFailureRecord",
            COMPILATION_FAILURE_SCHEMA_ID,
            COMPILATION_FAILURE_SCHEMA_VERSION,
            description="Failed graph compilation evidence with source-mapped diagnostics.",
        ),
        *(
            _family(
                kind,
                schema_id,
                schema_version,
                description=description,
            )
            for kind, schema_id, schema_version, description in (
                (
                    "ContentTree",
                    CONTENT_TREE_SCHEMA_ID,
                    CONTENT_TREE_SCHEMA_VERSION,
                    "Canonical role-free directory-tree descriptor.",
                ),
                (
                    "ContentManifestRef",
                    CONTENT_MANIFEST_REF_SCHEMA_ID,
                    CONTENT_MANIFEST_REF_SCHEMA_VERSION,
                    "Logical manifest kind/id pinned to exact bytes.",
                ),
                (
                    "ContentBinding",
                    CONTENT_BINDING_SCHEMA_ID,
                    CONTENT_BINDING_SCHEMA_VERSION,
                    "Runtime role binding kept separate from content-tree identity.",
                ),
            )
        ),
        _family(
            "GraphSpec",
            GRAPH_SPEC_SCHEMA_ID,
            GRAPH_SPEC_SCHEMA_VERSION,
            description="Canvas-authored executable graph specification.",
        ),
        _family(
            "AcausalGraphSpec",
            ACAUSAL_GRAPH_SCHEMA_ID,
            ACAUSAL_GRAPH_SCHEMA_VERSION,
            description="Durable acausal graph interior specification.",
        ),
        _family(
            "DataDerivedAxisRange",
            DATA_DERIVED_AXIS_RANGE_SCHEMA_ID,
            DATA_DERIVED_AXIS_RANGE_SCHEMA_VERSION,
            description="Finite rendered-data range shared by named Cartesian panel axes.",
        ),
        _family(
            "ComponentDefinition",
            COMPONENT_DEFINITION_SCHEMA_ID,
            COMPONENT_DEFINITION_SCHEMA_VERSION,
            description="Discoverable component metadata and port typing contract.",
        ),
        _family(
            "AdditiveGraphChannelAdapterSpec",
            "feedbax.spec.graph.additive_channel_adapter",
            GRAPH_SPEC_SCHEMA_VERSION,
            description="Graph-embedded external additive channel adapter.",
        ),
        _family(
            "AdditiveGraphChannelTargetSpec",
            "feedbax.spec.graph.additive_channel_target",
            GRAPH_SPEC_SCHEMA_VERSION,
            description="Target address for an additive graph-channel adapter.",
        ),
        _family(
            "PopulationStructureSpec",
            "feedbax.spec.population_structure",
            "feedbax.spec.population_structure.v1",
            description="Reusable nested spec for hidden-unit population assignments.",
        ),
        _family(
            "RetainedObservableSpec",
            "feedbax.spec.graph.retained_observable",
            "feedbax.spec.graph.retained_observable.v1",
            description="Graph-embedded retained-observable request.",
        ),
        _family(
            "DomainCompileReport",
            DOMAIN_COMPILE_REPORT_SCHEMA_ID,
            DOMAIN_COMPILE_REPORT_SCHEMA_VERSION,
            description=(
                "Derived authoring compile report cache. Unknown or old versions are "
                "dropped on project load and the node reverts to never_compiled."
            ),
        ),
        _family(
            "EvaluationRunSpec",
            EVALUATION_RUN_SPEC_SCHEMA_ID,
            EVALUATION_RUN_SPEC_SCHEMA_VERSION,
            description="Managed rollout specification projected into its evaluation manifest.",
        ),
        _family(
            "PathExpression",
            PATH_EXPRESSION_SCHEMA_ID,
            PATH_EXPRESSION_SCHEMA_VERSION,
            description="Composable manifest path-expression and value-query AST.",
        ),
        _family(
            "CheckpointSelectionSpec",
            "feedbax.spec.checkpoint_selection",
            "feedbax.spec.checkpoint_selection.v1",
            description="Declarative generic checkpoint-selection request.",
        ),
    ]

    for kind, schema_id, description in (
        ("ArtifactRef", "feedbax.manifest.artifact_ref", "Manifest artifact reference."),
        (
            "ArtifactValidationRecord",
            "feedbax.manifest.artifact_validation_record",
            "Artifact validation provenance record.",
        ),
        (
            "ArtifactMigrationRecord",
            "feedbax.manifest.artifact_migration_record",
            "Artifact migration provenance record.",
        ),
        ("SpecPayload", "feedbax.manifest.spec_payload", "Manifest-embedded inline spec wrapper."),
        ("ArrayStoreRef", "feedbax.manifest.array_store_ref", "Manifest array-store ref."),
        (
            "CheckpointScorerIdentity",
            "feedbax.manifest.checkpoint_selection.scorer",
            "Checkpoint-selection scorer identity record.",
        ),
        (
            "CheckpointSelectionBank",
            "feedbax.manifest.checkpoint_selection.bank",
            "Checkpoint-selection validation/evaluation bank record.",
        ),
        (
            "CheckpointCandidateRef",
            "feedbax.manifest.checkpoint_selection.candidate",
            "Checkpoint-selection candidate reference.",
        ),
        (
            "CheckpointScoreSummary",
            "feedbax.manifest.checkpoint_selection.score_summary",
            "Checkpoint-selection score summary.",
        ),
        (
            "CheckpointSelectionGroup",
            "feedbax.manifest.checkpoint_selection.group",
            "Checkpoint-selection run or replicate group.",
        ),
        ("GraphSpecManifest", "feedbax.manifest.graph_spec", "Durable graph-spec manifest."),
        (
            "GraphSpecLoadResult",
            "feedbax.manifest.graph_spec_load_result",
            "GraphSpec manifest load and migration custody result.",
        ),
        (
            "ModelArtifactManifest",
            "feedbax.manifest.model_artifact",
            "Durable model-artifact manifest.",
        ),
        ("TrainingRunManifest", "feedbax.manifest.training_run", "Durable training-run manifest."),
        (
            "EvaluationRunManifest",
            "feedbax.manifest.evaluation_run",
            "Durable evaluation-run manifest.",
        ),
        (
            "CheckpointSelectionManifest",
            "feedbax.manifest.checkpoint_selection",
            "Durable checkpoint-selection manifest.",
        ),
    ):
        families.append(
            _family(
                kind,
                schema_id,
                EVALUATION_RUN_MANIFEST_SCHEMA_VERSION
                if kind == "EvaluationRunManifest"
                else MANIFEST_SCHEMA_VERSION,
                description=description,
            )
        )

    for kind, schema_id, version, description in (
        (
            "ArrayStorePayload",
            "feedbax.manifest.array_store",
            "feedbax.manifest.array_store.v1",
            "Portable role-addressed array-store metadata payload.",
        ),
        (
            "ArrayRecord",
            "feedbax.manifest.array_record",
            "feedbax.manifest.array_roles.v1",
            "Per-array role metadata embedded in array stores.",
        ),
    ):
        families.append(
            _family(
                kind,
                schema_id,
                version,
                description=description,
            )
        )

    families.append(
        _family(
            "StudioApiTransport",
            STUDIO_API_TRANSPORT_SCHEMA_ID,
            STUDIO_API_TRANSPORT_SCHEMA_VERSION,
            description="Shared schema identity for Studio HTTP transport models.",
        )
    )
    families.append(
        _family(
            "RepresentationSpec",
            REPRESENTATION_SCHEMA_ID,
            REPRESENTATION_SCHEMA_VERSION,
            description="Component-owned workspace representation declaration.",
        )
    )

    for kind, schema_id, current_version, description in (
        (
            "StudioTaskBindingSpec",
            "feedbax.spec.studio.task_bindings",
            "feedbax.spec.studio.task_bindings.v3",
            "Scenario task-data to graph binding specification.",
        ),
        (
            "StudioValueSpec",
            "feedbax.spec.studio.value",
            "feedbax.spec.studio.value.v2",
            "Structured Studio-authored value.",
        ),
    ):
        families.append(_family(kind, schema_id, current_version, description=description))

    for family in families:
        registry.register_family(family)


default_spec_registry = SpecSchemaRegistry()
_register_default_spec_families(default_spec_registry)
