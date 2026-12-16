"""Compose the same installed declarations for application and worker processes."""

from __future__ import annotations

from functools import lru_cache

from feedbax.analysis.operations import OperationDeclaration
from feedbax.analysis.packaged_documents import AnalysisDocumentDeclaration, register_analysis_document
from feedbax.component_registry import ComponentRegistry
from feedbax.component_registry.registry import installed_components
from feedbax.plot.templates import FigureTemplateDeclaration, register_figure_template
from feedbax.registry_errors import RegistryCollisionError
from feedbax.synthesis.methods import SynthesisMethodDeclaration, register_synthesis_method
from feedbax.tasks.registry import PythonTask, register_python_task
from feedbax.training.methods import TrainingMethodDeclaration, register_training_method

from feedbax.application.bundle import BootstrapState, empty_application_registry_bundle
from feedbax.plugins.bootstrap import (
    BootstrapError,
    BootstrapErrorCode,
    PackageDeclarations,
    PackageLoadFailure,
    installed_declarations,
    installed_packages,
    installed_scan,
    scan_packages,
    tolerate_package_failures,
)
from feedbax.plugins.declarations import CallableDeclaration, DistributionSource, declaration_key


def build_application(
    packages: tuple[PackageDeclarations, ...] | None = None,
    failures: tuple[PackageLoadFailure, ...] = (),
) -> BootstrapState:
    packages = installed_declarations() if packages is None else packages
    components = ComponentRegistry(installed_components(packages))
    bundle = empty_application_registry_bundle(components, tuple(package.source for package in packages))
    for package in packages:
        source = package.source
        current = package.source.package
        try:
            for task in package.subclasses(PythonTask):
                current = f"{task.__module__}.{task.__qualname__}"
                key = declaration_key(task.__name__, vars(task).get("key"), source)
                register_python_task(bundle.python_tasks, task, key=key, source=source)
            for function, declaration in package.functions:
                current = f"{function.__module__}.{function.__qualname__}"
                if isinstance(declaration, AnalysisDocumentDeclaration):
                    register_analysis_document(bundle.documents, function, declaration, source=source)
                    continue
                if not isinstance(declaration, CallableDeclaration):
                    raise TypeError(f"Unknown Feedbax declaration {type(declaration).__qualname__}")
                key = declaration_key(function.__name__, declaration.key, source)
                if isinstance(declaration, OperationDeclaration):
                    bundle.operations.register_declaration(function, declaration, key=key, source=source)
                elif isinstance(declaration, TrainingMethodDeclaration):
                    register_training_method(bundle.training_methods, function, declaration, key=key, source=source)
                elif isinstance(declaration, SynthesisMethodDeclaration):
                    register_synthesis_method(bundle.synthesis_methods, function, declaration, key=key, source=source)
                elif isinstance(declaration, FigureTemplateDeclaration):
                    register_figure_template(bundle.figure_templates, function, declaration, key=key, source=source)
                else:
                    raise TypeError(f"Unknown Feedbax declaration {type(declaration).__qualname__}")
        except (TypeError, ValueError) as error:
            code = (
                BootstrapErrorCode.NAMESPACE_COLLISION
                if isinstance(error, RegistryCollisionError)
                else BootstrapErrorCode.REGISTRATION_FAILURE
            )
            raise BootstrapError(
                code, f"Cannot register {current!r} from {source.distribution!r}: {error}",
                plugin_id=source.distribution,
            ) from error
    return BootstrapState(bundle, failures)


@lru_cache(maxsize=1)
def _sealed_application(sources: tuple[DistributionSource, ...]) -> BootstrapState:
    scan = scan_packages(sources)
    state = build_application(scan.packages, scan.failures)
    state.bundle.seal()
    return state


def load_application() -> BootstrapState:
    """Load the application registry from the distributions installed in this process."""
    installed_scan()
    return _sealed_application(installed_packages())


async def compose_application() -> BootstrapState:
    """Load the registry for Studio's backend, which reports a package that fails to import instead of stopping."""
    tolerate_package_failures()
    return load_application()
