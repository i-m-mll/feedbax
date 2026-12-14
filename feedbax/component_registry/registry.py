from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import dataclass, replace
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, List, Mapping, Optional

from pydantic import BaseModel

from feedbax.contracts.model_values import register_owner_type
from feedbax.contracts.portable import ComponentOwner, GraphTemplate

from feedbax.contracts.component import (
    ComponentDefinition,
    ComponentHeadline,
    DynamicPortLayout,
    derive_dynamic_port_layout,
)
from feedbax.contracts.acausal import AcausalGraphSpec
from feedbax.contracts.domain import CAUSAL_DOMAIN_ID
from feedbax.contracts.migrations import MissingComponentOwner, UnsupportedComponentMigration
from feedbax.contracts.representation import validate_representation_against_component
from feedbax.registry_errors import RegistryCollisionError
from feedbax.plugins.declarations import (
    DeclarationRegistry, DistributionSource, ResolvedDeclaration, missing_declaration,
)

from .declarations import DeclaredComponent
from .discovery import compile_owner, component_declaration_key, source_path

if TYPE_CHECKING:
    from feedbax.plugins.bootstrap import PackageDeclarations


logger = logging.getLogger(__name__)


def require_revision(value: Any) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"Component revision must be a strictly positive integer: {value!r}")
    return value


@dataclass(frozen=True)
class ComponentResolution:
    type_id: str
    params: dict[str, Any]
    revision: int
    meta: DeclaredComponent



@dataclass(frozen=True)
class TemplateBuilderIssue:
    template_type: str
    node_path: str
    node_type: str
    reason: str
    template_id: str | None = None

    @property
    def summary(self) -> str:
        template_ref = self.template_id or self.template_type
        return f"{template_ref}: {self.node_path} uses {self.node_type!r}, {self.reason}"


class ComponentRegistry:
    def __init__(
        self, declarations: Iterable[tuple[type[ComponentOwner], DistributionSource]],
    ) -> None:
        self._components = DeclarationRegistry[DeclaredComponent]("component")
        self.register_declarations(declarations)

    def register_declarations(
        self, declarations: Iterable[tuple[type[ComponentOwner], DistributionSource]],
    ) -> None:
        """Compile all declarations before making any of them visible."""
        self._components.require_mutable()
        components = self._components.copy()
        for owner, source in sorted(declarations, key=lambda item: issubclass(item[0], GraphTemplate)):
            key = component_declaration_key(owner, source)
            compilation = copy(self)
            compilation._components = components
            meta, definition_sources = compile_owner(owner, key=key, source=source, registry=compilation)
            runtime_type = meta.params.runtime_type
            conflict = next(
                (item for item in components.values() if item.params.runtime_type is runtime_type),
                None,
            )
            if conflict is not None:
                raise RegistryCollisionError(
                    f"Component runtime type already registered: {runtime_type!r} "
                    f"({conflict.name!r}, {meta.name!r})"
                )
            self._validate_representation(meta)
            components.add(
                key, source, owner,
                replace(meta, source_paths=(*definition_sources, *_declared_source_paths(meta))),
            )
            register_owner_type(owner, key)
        self._components = components

    def component_source_paths(self, root: Path) -> dict[str, tuple[str, ...] | None]:
        """Project owner sources inside a checkout; None denotes incomplete coverage."""
        root = root.resolve()
        result: dict[str, tuple[str, ...] | None] = {}
        for name, meta in sorted(self._components.items()):
            sources = meta.source_paths
            if not sources or any(
                path is None or not path.is_absolute() or not path.is_relative_to(root)
                for path in sources
            ):
                result[name] = None
            else:
                result[name] = tuple(
                    sorted(
                        {path.relative_to(root).as_posix() for path in sources if path is not None}
                    )
                )
        return result

    def seal(self) -> None:
        self._components.seal()

    def declaration_record(self, key: str) -> ResolvedDeclaration[DeclaredComponent]:
        return self._components.record(key)

    def _component(self, key: str) -> DeclaredComponent | None:
        try:
            return self.declaration_record(key).value
        except KeyError:
            return None

    def resolve_component_spec(
        self,
        type_id: str,
        params: Mapping[str, Any],
        *,
        revision: int | None = None,
        complete_params: bool = True,
    ) -> ComponentResolution:
        """Resolve a node against its current declaration, optionally completing its parameters."""
        if revision is not None:
            require_revision(revision)
        meta = self._component(type_id)
        if meta is None:
            owner = self._owner_for_missing_type(type_id)
            if owner is not None and not self._has_owner(owner):
                raise MissingComponentOwner(missing_declaration("component", type_id))
            raise UnsupportedComponentMigration(f"Unknown component type {type_id!r}")
        if revision is not None and revision != meta.revision:
            raise UnsupportedComponentMigration(
                f"Component {type_id!r} is written at revision {revision}; "
                f"its current revision is {meta.revision}"
            )
        context = {
            name: value
            for name, value in params.items()
            if name in meta.params.build_context_fields
        }
        authored = {name: value for name, value in params.items() if name not in context}
        effective = (
            meta.params.require(authored).model_dump(mode="json") if complete_params else authored
        )
        return ComponentResolution(
            type_id=type_id,
            params={**effective, **context},
            revision=meta.revision,
            meta=meta,
        )

    def should_resolve_component_spec(self, type_id: str) -> bool:
        return type_id in self._components or "." in type_id

    def get(self, name: str) -> Optional[DeclaredComponent]:
        """Read the registered declaration. Its facets are shared with other readers."""
        return self._component(name)

    def parameter_model(self, type_id: str, revision: int | None) -> type[BaseModel] | None:
        """Read the registered parameter model if it owns this declaration revision."""
        meta = self._component(type_id)
        return meta.params.model if meta is not None and revision in (None, meta.revision) else None

    def owner_class(self, type_id: str, revision: int | None) -> type[ComponentOwner] | None:
        """Read the registered owner class for this declaration revision."""
        meta = self._component(type_id)
        return meta.owner_class if meta is not None and revision in (None, meta.revision) else None

    def dynamic_port_layout(
        self,
        name: str,
        params: Mapping[str, Any],
    ) -> DynamicPortLayout | None:
        """Derive a component's dynamic ports from an isolated parameter snapshot."""

        meta = self._component(name)
        if meta is None or meta.dynamic_port_policy is None:
            return None
        effective_params = meta.params.require(params).model_dump(mode="python")
        return derive_dynamic_port_layout(meta.dynamic_port_policy, effective_params)

    def serialize_component(
        self,
        component: Any,
        *,
        type_id: str | None = None,
        revision: int | None = None,
    ) -> tuple[str, dict[str, Any], int]:
        """Serialize one runtime leaf through the declaration that owns it."""

        if revision is not None:
            require_revision(revision)
        from feedbax.runtime.graph import Component

        if not isinstance(component, Component):
            raise ValueError(
                f"GraphNode {type(component).__name__!r} executes in Python but has no portable Component contract"
            )
        if type_id is not None:
            meta = self._component(type_id)
            if meta is None:
                raise ValueError(f"Unknown bound component type {type_id!r}")
            if revision != meta.revision:
                raise UnsupportedComponentMigration(
                    "Runtime component binding has unsupported revision: "
                    f"type={type_id!r}, bound={revision!r}, "
                    f"current={meta.revision!r}"
                )
        else:
            matches = [
                candidate
                for candidate in self._components.values()
                if candidate.alias_of is None and type(component) is candidate.params.runtime_type
            ]
            if len(matches) != 1:
                names = sorted(candidate.name for candidate in matches)
                raise ValueError(
                    "Programmatic graph component reverse resolution must match exactly one "
                    f"registered runtime type; runtime={type(component).__name__!r}, "
                    f"matches={names!r}"
                )
            meta = self.declaration_record(matches[0].name).value
        return meta.name, meta.params.dump(component), meta.revision

    def names(self) -> List[str]:
        return list(self._components.keys())

    def list_all(self) -> List[ComponentDefinition]:
        return [self._to_definition(meta) for meta in self._components.values()]

    def template_builder_issues(
        self,
        meta: DeclaredComponent | None = None,
    ) -> list[TemplateBuilderIssue]:
        """Return template graph nodes that cannot be materialized as executable graph nodes."""

        metas = [meta] if meta is not None else list(self._components.values())
        issues: list[TemplateBuilderIssue] = []
        for template_meta in metas:
            if template_meta.template_graph is None:
                continue
            issues.extend(
                self._template_graph_builder_issues(
                    template_meta,
                    template_meta.template_graph,
                    node_path="template_graph",
                )
            )
        return issues

    def _template_graph_builder_issues(
        self,
        template_meta: DeclaredComponent,
        graph: Any,
        *,
        node_path: str,
    ) -> list[TemplateBuilderIssue]:
        if isinstance(graph, AcausalGraphSpec):
            from feedbax.compiler.acausal_compiler import (
                compile_acausal_authoring_report,
            )

            report = compile_acausal_authoring_report(
                graph,
                node_path=[template_meta.name],
                component_registry=self,
            )
            return [
                TemplateBuilderIssue(
                    template_type=template_meta.name,
                    template_id=template_meta.template_id,
                    node_path=node_path,
                    node_type="AcausalGraphSpec",
                    reason=diagnostic.message,
                )
                for diagnostic in report.diagnostics
                if diagnostic.severity == "error"
            ]
        issues: list[TemplateBuilderIssue] = []
        subgraphs = dict(getattr(graph, "subgraphs", None) or {})
        nodes = getattr(graph, "nodes", {})
        for node_id, node in nodes.items():
            current_path = f"{node_path}/nodes/{node_id}"
            node_type = str(getattr(node, "type", ""))
            if required_interior_domain(node_type, self) is not None or node_id in subgraphs:
                subgraph = subgraphs.get(node_id)
                if subgraph is None:
                    issues.append(
                        TemplateBuilderIssue(
                            template_type=template_meta.name,
                            template_id=template_meta.template_id,
                            node_path=current_path,
                            node_type=node_type,
                            reason="requires a subgraph but none is registered",
                        )
                    )
                else:
                    issues.extend(
                        self._template_graph_builder_issues(
                            template_meta,
                            subgraph,
                            node_path=f"{current_path}/subgraph",
                        )
                    )
                continue

            node_meta = self._component(node_type)
            if node_meta is None:
                issues.append(
                    TemplateBuilderIssue(
                        template_type=template_meta.name,
                        template_id=template_meta.template_id,
                        node_path=current_path,
                        node_type=node_type,
                        reason="has no registered component metadata or builder",
                    )
                )
            elif node_meta.builder is None:
                issues.append(
                    TemplateBuilderIssue(
                        template_type=template_meta.name,
                        template_id=template_meta.template_id,
                        node_path=current_path,
                        node_type=node_type,
                        reason="is registered but has no executable builder",
                    )
                )
        return issues

    def _to_definition(self, meta: DeclaredComponent) -> ComponentDefinition:
        from feedbax.compiler.normalization import stamp_component_versions

        meta = deepcopy(meta)
        return ComponentDefinition(
            name=meta.name,
            headline=ComponentHeadline.for_type(meta.name, meta.headline_field),
            category=meta.category,
            param_schema=[] if meta.is_composite else meta.param_schema,
            input_ports=meta.input_ports,
            output_ports=meta.output_ports,
            icon=meta.icon,
            library=meta.library,
            replaced_by_input=dict(meta.compiler.replaced_by_input),
            default_params={} if meta.is_composite else meta.default_params,
            port_types=meta.port_types,
            dynamic_port_policy=meta.dynamic_port_policy,
            domain=meta.domain,
            interior_domain=meta.interior_domain,
            is_composite=meta.is_composite,
            template_graph=(
                stamp_component_versions(meta.template_graph, self)
                if meta.template_graph is not None
                else None
            ),
            template_ui_state=meta.template_ui_state,
            template_id=meta.template_id,
            template_kind=meta.template_kind,
            provenance=meta.provenance,
            identity=meta.identity,
            owner=meta.owner,
            revision=meta.revision,
            trainable_by_default=meta.trainable_by_default,
            reset_outputs=list(meta.compiler.reset_outputs),
            representation=meta.representation,
        )

    def _validate_representation(self, meta: DeclaredComponent) -> None:
        if meta.representation is None:
            return
        issues = validate_representation_against_component(
            meta.representation,
            component_name=meta.name,
            param_schema=meta.param_schema,
            input_ports=meta.input_ports,
        )
        if issues:
            formatted = "; ".join(f"{issue.path}: {issue.message}" for issue in issues)
            raise ValueError(
                f"Invalid representation contract for component {meta.name!r}: {formatted}"
            )

    def _owner_for_missing_type(self, type_id: str) -> str | None:
        if "." in type_id:
            owner, _name = type_id.split(".", 1)
            return owner or None
        return None

    def _has_owner(self, owner: str) -> bool:
        return any(meta.owner == owner for meta in self._components.values())


def _declared_source_paths(meta: DeclaredComponent) -> tuple[Path | None, ...]:
    params = meta.params
    rules = (
        params.runtime_type,
        meta.output_prototype_fn,
        *(
            ()
            if meta.compiler.input_prototype_parameter is None
            else (meta.compiler.input_prototype_parameter.resolve,)
        ),
    )
    return (
        *meta.source_paths,
        *(source_path(rule) for rule in rules if rule is not None),
    )


def required_interior_domain(node_type: str, registry: Any) -> str | None:
    """Return the required interior domain for a composite component type."""
    meta = None
    if isinstance(registry, Mapping):
        meta = registry.get(node_type)
    else:
        get_meta = getattr(registry, "get", None)
        if callable(get_meta):
            meta = get_meta(node_type)
        elif isinstance(registry, (list, tuple)):
            for item in registry:
                if getattr(item, "name", None) == node_type:
                    meta = item
                    break
    if meta is None:
        return None
    is_composite = (
        bool(meta.get("is_composite", False))
        if isinstance(meta, Mapping)
        else bool(getattr(meta, "is_composite", False))
    )
    if not is_composite:
        return None
    interior_domain = (
        meta.get("interior_domain")
        if isinstance(meta, Mapping)
        else getattr(meta, "interior_domain", None)
    )
    return interior_domain if isinstance(interior_domain, str) and interior_domain else None


def format_missing_interior_message(
    *,
    node_name: str,
    node_type: str,
    domain_id: str,
) -> str:
    """Return a human-facing missing-interior error message."""
    if not domain_id or domain_id == CAUSAL_DOMAIN_ID:
        return f"{node_type} node {node_name!r} requires a subgraph, but none was provided"
    label = domain_id.removeprefix("feedbax.domain.").replace("_", " ")
    article = "an" if label[:1].lower() in {"a", "e", "i", "o", "u"} else "a"
    return (
        f"Node {node_name!r} ({node_type}) requires {article} {label} interior "
        f"({domain_id}) but none is present. Open it in Studio and save."
    )


def installed_components(
    packages: Iterable[PackageDeclarations],
) -> tuple[tuple[type[ComponentOwner], DistributionSource], ...]:
    """The concrete component owners each scanned package defines."""
    from feedbax.runtime.graph import Component

    return tuple(
        (owner, package.source)
        for package in packages
        for owner in package.subclasses(ComponentOwner, Component)
    )
