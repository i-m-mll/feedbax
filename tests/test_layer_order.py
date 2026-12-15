"""The declared layer order of ``feedbax``.

Every module belongs to the layer of the longest prefix in ``LAYERS`` that names it. A module may import
its own layer and any layer below it, at any scope (module, function, class, ``TYPE_CHECKING``), and
nothing above it. Since no layer imports upward, the layers cannot form an import cycle.

``UPWARD`` lists each import that does not yet satisfy the order, with its reason. It may only shrink:
an import that now satisfies the order must be removed from it.

The Studio Service routes tickets and reads the Activity, so the modules it runs (``SERVICE``) load none of
``NOT_IN_SERVICE``, which bring the registries, the planner and JAX: no import the Service can execute reaches one.

A ``feedbax`` command is a client of a backend, so what its process runs loads none of ``NOT_IN_CLIENT``: the modules
that discover the project's packages, load the registries, plan, or prepare an environment.
"""

from __future__ import annotations

import ast
from collections.abc import Collection, Iterable
from pathlib import Path

import pytest

from feedbax.__main__ import _STANDALONE_COMMANDS

ROOT = Path(__file__).resolve().parents[1]

LAYERS: tuple[tuple[str, ...], ...] = (
    (
        # The root facade's exports are lazy, so it imports nothing at load.
        "feedbax", "feedbax._atomic", "feedbax._real_path", "feedbax._recent", "feedbax._distribution_provenance", "feedbax._frozen_json",
        "feedbax._interpolation", "feedbax._ode", "feedbax._private_json", "feedbax._secure_fs",
        "feedbax.backends", "feedbax.checkpoint_coordinates", "feedbax.feeds", "feedbax.file_feed", "feedbax.home", "feedbax.phases", "feedbax.plugins", "feedbax.process_state", "feedbax.registry_errors", "feedbax.revision",
        # The Host bootstrap loads these from the installed files without the rest of Feedbax.
        "feedbax.host.cache", "feedbax.host.delivery", "feedbax.host.io", "feedbax.host.jax_cache", "feedbax.host.launcher", "feedbax.host.process",
        "feedbax.host.protocol", "feedbax.host.python", "feedbax.host.source_roster", "feedbax.host.watchdog",
        # Any computation reports its progress and claims its memory, which read only the delivery.
        "feedbax.host.progress", "feedbax.progress", "feedbax.host.memory",
    ),
    ("feedbax.contracts",),
    ("feedbax.mapped_call",),
    ("feedbax.examples",),
    ("feedbax.runtime.timing",),
    ("feedbax.expression_builtins",),
    ("feedbax.dataset", "feedbax.dataset_replicates", "feedbax.dataset_sweep"),
    ("feedbax.runtime",),
    ("feedbax.expression_compile",),
    ("feedbax.runtime.epoch_windows",),
    ("feedbax.builtins.runtime",),
    ("feedbax.component_registry",),
    ("feedbax.acausal",),
    ("feedbax.mechanics",),
    ("feedbax.builtins.acausal",),
    ("feedbax.builtins.mechanics",),
    ("feedbax.builtins.control",),
    ("feedbax.builtins.components",),
    ("feedbax.compiler",),
    ("feedbax.builtins.models",),
    ("feedbax.builtins.templates",),
    ("feedbax.tasks", "feedbax.trial_dataset_coordinates"),
    ("feedbax.objectives",),
    ("feedbax.execution",),
    ("feedbax.linear",),
    ("feedbax.synthesis",),
    ("feedbax.training",),
    ("feedbax.analysis", "feedbax.pca"),
    ("feedbax.plot",),
    ("feedbax.builtins",),
    ("feedbax.application", "feedbax.help"),
    ("feedbax.planner",),
    ("feedbax.persistence", "feedbax.result_accounts"),
    ("feedbax.validity",),
    ("feedbax.host",),
    ("feedbax.studio",),
    (
        "feedbax.project_environment", "feedbax.project_files", "feedbax.project_folder", "feedbax.project_location", "feedbax.project_members",
        "feedbax.project_model_assets", "feedbax.project_model_selection",
    ),
    ("feedbax.jobs", "feedbax.host_evidence", "feedbax.job_status"),
    ("feedbax.orchestration",),
    ("feedbax.web",),
    ("feedbax.bin", "feedbax.desktop"),
    ("feedbax.__main__", "feedbax.cli"),
)

UPWARD: dict[tuple[str, str], str] = {
    ("feedbax/builtins/mechanics/direct_force_components.py", "feedbax.builtins.templates.mechanics_templates"): (
        "PointMass's default template is the point-mass template graph, which is built from PointMass"
    ),
    ("feedbax/component_registry/registry.py", "feedbax.compiler.acausal_compiler"): (
        "the registry checks an acausal template graph by compiling it"
    ),
    ("feedbax/component_registry/registry.py", "feedbax.compiler.normalization"): (
        "a component definition is stamped with versions by the compiler's normalization"
    ),
    ("feedbax/contracts/model_input.py", "feedbax.tasks.registry"): (
        "reading a stored Python task input resolves its selection through the task registry it is given"
    ),
    ("feedbax/contracts/model_values.py", "feedbax.component_registry"): (
        "model owner facts are read from the component registry passed in (annotation only)"
    ),
    ("feedbax/contracts/rollout.py", "feedbax.compiler.graph"): (
        "rollout semantics take the compiled graph key schedule (annotation only)"
    ),
    ("feedbax/jobs.py", "feedbax.orchestration.targets"): (
        "the job service resolves the execution target a job names"
    ),
}


SERVICE: tuple[str, ...] = (
    "feedbax.desktop.__main__", "feedbax.desktop.activity", "feedbax.desktop.backends", "feedbax.desktop.connection",
    "feedbax.desktop.control", "feedbax.desktop.release", "feedbax.desktop.service", "feedbax.desktop.transport",
)
NOT_IN_SERVICE: tuple[str, ...] = ("feedbax.application", "feedbax.planner", "feedbax.jobs", "feedbax.project_folder")



NOT_IN_CLIENT: tuple[str, ...] = (
    "feedbax.application", "feedbax.plugins.bootstrap", "feedbax.planner", "feedbax.project_environment",
)
"""``feedbax.plugins.declarations`` is the metadata the contracts validate keys with, and loads no package."""

BACKEND_DEFINITIONS: dict[str, frozenset[str]] = {
    "feedbax.bin.project_commands": frozenset({"CommandBackend", "answered", "loaded_application", "run_project_command"}),
}
"""What a module on a client's path defines for the backend alone, which the command route calls; a client imports
the module and never runs these."""

CLIENT_EXCEPTIONS: dict[str, str] = {
    "runpod": "its client of the remote-runs owner is in `desktop/remote_control.py` with the owner's routes, which import the planner",
}
"""The commands whose client still loads what it should not, with the reason. It may only shrink."""


def _module(path: Path) -> str:
    parts = path.relative_to(ROOT).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _imports(path: Path, *, typing: bool = True, without: Collection[str] = ()) -> list[str]:
    """The modules ``path`` imports, at any scope but in the definitions ``without`` names; without ``typing``, not
    those only a type checker imports."""
    module = _module(path)
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    defined = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef | ast.FunctionDef)}
    skipped = {id(inner) for name in without for inner in ast.walk(defined[name])}
    skipped |= set() if typing else {
        id(inner) for node in ast.walk(tree)
        if isinstance(node, ast.If) and ast.unparse(node.test) in ("TYPE_CHECKING", "typing.TYPE_CHECKING")
        for statement in node.body for inner in ast.walk(statement)
    }
    found = []
    for node in ast.walk(tree):
        if id(node) in skipped:
            continue
        if isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                anchor = package.split(".")[: len(package.split(".")) - node.level + 1]
                base = ".".join([*anchor, *([node.module] if node.module else [])])
            found.extend(f"{base}.{alias.name}" for alias in node.names)
    return [_resolve(name) for name in found if name.startswith("feedbax.")]


def _resolve(name: str) -> str:
    """The module an imported name lives in: an imported attribute resolves to its module."""
    while name not in MODULES:
        name = name.rpartition(".")[0]
    return name


def _rank(module: str) -> tuple[int, str] | None:
    best = None
    for rank, layer in enumerate(LAYERS):
        for prefix in layer:
            if (module == prefix or (prefix != "feedbax" and module.startswith(prefix + "."))) and (best is None or len(prefix) > len(best[1])):
                best = (rank, prefix)
    return best


def _sources() -> list[Path]:
    return sorted((ROOT / "feedbax").rglob("*.py"))


MODULES = frozenset(_module(path) for path in sorted((ROOT / "feedbax").rglob("*.py")))


def test_every_module_has_a_layer() -> None:
    assert [_module(path) for path in _sources() if _rank(_module(path)) is None] == []


def test_every_layer_prefix_names_a_module() -> None:
    assert [prefix for layer in LAYERS for prefix in layer if prefix not in MODULES] == []


def test_no_module_imports_a_higher_layer() -> None:
    upward = {}
    for path in _sources():
        source = _rank(_module(path))
        assert source is not None
        for target in _imports(path):
            rank = _rank(target)
            if rank is not None and rank[0] > source[0]:
                upward[(path.relative_to(ROOT).as_posix(), target)] = f"{source[1]} imports {rank[1]}"
    assert sorted(set(upward) - set(UPWARD)) == [], "\n".join(
        f"{path} imports {target} ({upward[(path, target)]})" for path, target in sorted(set(upward) - set(UPWARD))
    )
    assert sorted(set(UPWARD) - set(upward)) == [], "these imports now satisfy the order; remove them from UPWARD"


def _path(module: str) -> Path:
    base = ROOT / Path(*module.split("."))
    return base / "__init__.py" if base.is_dir() else base.with_suffix(".py")


def _within(module: str, prefixes: tuple[str, ...]) -> bool:
    return any(module == prefix or module.startswith(prefix + ".") for prefix in prefixes)


def _loading(roots: Iterable[str], forbidden: tuple[str, ...], *, excepted: Collection[tuple[str, str]] = ()) -> list[str]:
    """How each module of ``forbidden`` that running ``roots`` can load is reached: by every import of each module
    loaded, with the packages it runs, but those of ``excepted`` and of `BACKEND_DEFINITIONS`."""
    reached: dict[str, str | None] = dict.fromkeys(roots)
    pending = list(reached)
    while pending:
        module = pending.pop()
        source = _path(module).relative_to(ROOT).as_posix()
        for target in _imports(_path(module), typing=False, without=BACKEND_DEFINITIONS.get(module, ())):
            if (source, target) in excepted:
                continue
            parts = target.split(".")
            for loaded in (".".join(parts[:end]) for end in range(2, len(parts) + 1)):
                if loaded in MODULES and loaded not in reached:
                    reached[loaded] = module
                    pending.append(loaded)

    def chain(module: str) -> str:
        links = [module]
        while (parent := reached[links[-1]]) is not None:
            links.append(parent)
        return " <- ".join(links)

    return [chain(module) for module in sorted(reached) if _within(module, forbidden)]


def test_the_service_loads_no_registry_planner_or_project_folder() -> None:
    assert _loading(SERVICE, NOT_IN_SERVICE, excepted=UPWARD) == []


@pytest.mark.parametrize("command", ["project", *_STANDALONE_COMMANDS])
def test_a_command_loads_no_project_package_registry_or_planner(command: str) -> None:
    """Caught: a command that plans, loads a project's packages or prepares an environment in the caller's process.

    Every command of ``PROJECT_COMMANDS`` is the one client, reached from the console's entry."""
    roots = [_STANDALONE_COMMANDS[command][0]] if command in _STANDALONE_COMMANDS else ["feedbax.cli", "feedbax.__main__"]
    loading = _loading(roots, NOT_IN_CLIENT)
    if command in CLIENT_EXCEPTIONS:
        assert loading, "this command now loads none; remove it from CLIENT_EXCEPTIONS"
    else:
        assert loading == []


def test_only_the_service_prepares_an_environment() -> None:
    """Caught: a command or a backend that syncs an environment another backend is running in."""
    assert [
        _module(path) for path in _sources() if any(
            isinstance(node, ast.Call) and ast.unparse(node.func).rpartition(".")[2] == "project_environment"
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        )
    ] == ["feedbax.desktop.backends"]
