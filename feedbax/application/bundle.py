"""Feedbax application registry bundle and declared plugin family keys."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Generic, TypeVar

from feedbax.analysis.operations import OperationRegistry
from feedbax.component_registry import ComponentRegistry
from feedbax.contracts.expression_registry import FunctionRegistry
from feedbax.plot.templates import FigureTemplateRegistry
from feedbax.synthesis.methods import SynthesisMethodRegistry
from feedbax.tasks.registry import PythonTaskRegistry
from feedbax.training.methods import TrainingMethodRegistry

from feedbax.plugins.bootstrap import PackageLoadFailure
from feedbax.plugins.declarations import DeclarationRegistry, DistributionSource


T = TypeVar("T")


@dataclass(frozen=True)
class ApplicationRegistryBundle:
    """Fresh registries owned by one completed application bootstrap."""

    components: ComponentRegistry
    training_methods: TrainingMethodRegistry
    synthesis_methods: SynthesisMethodRegistry
    operations: OperationRegistry
    expression_functions: FunctionRegistry
    python_tasks: PythonTaskRegistry
    figure_templates: FigureTemplateRegistry
    package_sources: tuple[DistributionSource, ...]

    def declaration_registries(self) -> tuple[DeclarationRegistry, ...]:
        return (
            self.components._components, self.python_tasks._declarations,
            self.training_methods._declarations, self.synthesis_methods._declarations, self.operations._entries,
            self.figure_templates._declarations,
        )

    def declarations(self) -> Iterator[tuple[str, str, object]]:
        """Every registered value as its family, its key and itself; a renamed value once, by its current key."""
        for registry in self.declaration_registries():
            for family, key, declaration in registry.bindings():
                if key == declaration.key:
                    yield family, key, declaration.value
        for key in self.expression_functions.keys():
            yield "expression function", key, self.expression_functions.resolve(key)

    def seal(self) -> None:
        self.components.seal()
        self.training_methods.seal()
        self.synthesis_methods.seal()
        self.operations.seal()
        self.expression_functions.seal()
        self.python_tasks.seal()
        self.figure_templates.seal()


@dataclass(frozen=True)
class RegistryKey(Generic[T]):
    family: str
    attribute: str
    expected_type: type[T]


@dataclass(frozen=True)
class PluginProvenance:
    source: DistributionSource


@dataclass(frozen=True)
class BootstrapState:
    bundle: ApplicationRegistryBundle
    failures: tuple[PackageLoadFailure, ...] = ()
    """The packages that failed to import and contribute nothing to ``bundle``."""

    @property
    def provenance(self) -> tuple[PluginProvenance, ...]:
        return tuple(PluginProvenance(source) for source in self.bundle.package_sources)

    def registry(self, key: RegistryKey[T]) -> T:
        value = getattr(self.bundle, key.attribute)
        if not isinstance(value, key.expected_type):
            raise TypeError(f"Unexpected {key.family!r} registry type {type(value).__name__}")
        return value



COMPONENTS = RegistryKey("components", "components", ComponentRegistry)
TRAINING_METHODS = RegistryKey("training_methods", "training_methods", TrainingMethodRegistry)
SYNTHESIS_METHODS = RegistryKey("synthesis_methods", "synthesis_methods", SynthesisMethodRegistry)
OPERATIONS = RegistryKey("operations", "operations", OperationRegistry)
EXPRESSION_FUNCTIONS = RegistryKey("expression_functions", "expression_functions", FunctionRegistry)
PYTHON_TASKS = RegistryKey("python_tasks", "python_tasks", PythonTaskRegistry)
FIGURE_TEMPLATES = RegistryKey("figure_templates", "figure_templates", FigureTemplateRegistry)


def empty_application_registry_bundle(
    components: ComponentRegistry, package_sources: tuple[DistributionSource, ...],
) -> ApplicationRegistryBundle:
    """Create core services around a registry of discovered components."""
    from feedbax.expression_builtins import register_builtins

    expression_functions = FunctionRegistry()
    register_builtins(expression_functions)
    return ApplicationRegistryBundle(
        components=components,
        training_methods=TrainingMethodRegistry(),
        synthesis_methods=SynthesisMethodRegistry(),
        operations=OperationRegistry(),
        expression_functions=expression_functions,
        python_tasks=PythonTaskRegistry(),
        figure_templates=FigureTemplateRegistry(),
        package_sources=package_sources,
    )

