"""The one way tests get the application's registries."""

from dataclasses import replace

import pytest

from feedbax.application.bundle import ApplicationRegistryBundle
from feedbax.application.composition import build_application, load_application
from feedbax.application.stored_regions import StoredRegionRegistries
from feedbax.component_registry import ComponentRegistry
from feedbax.component_registry.registry import installed_components
from feedbax.plugins.bootstrap import installed_declarations


def application_registries(**overrides) -> ApplicationRegistryBundle:
    """The installed application's sealed registries, with any family replaced by ``overrides``."""
    bundle = load_application().bundle
    return replace(bundle, **overrides) if overrides else bundle


def application_regions() -> StoredRegionRegistries:
    """The stored-region resolver of the installed application's sealed registries."""
    return StoredRegionRegistries(application_registries())


def new_application_registry_bundle() -> ApplicationRegistryBundle:
    """Fresh, mutable registries of the installed application, for a test that registers its own declarations."""
    return build_application().bundle


def installed_component_registry() -> ComponentRegistry:
    """A fresh, mutable component registry of the installed components."""
    return ComponentRegistry(installed_components(installed_declarations()))


@pytest.fixture(name="application_registry_bundle")
def registry_bundle_fixture() -> ApplicationRegistryBundle:
    """Return fresh caller-owned registries for explicit lifecycle tests."""
    return new_application_registry_bundle()
