"""Render the shared authoring catalog and its individual entries as JSON."""

import argparse
import json

from pydantic import BaseModel

from feedbax.bin.project_commands import CommandOutput
from feedbax.contracts.studio_authoring import AuthoringCatalog
from feedbax.application.composition import load_application


def configure_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "selector", nargs="?",
        help="Family, step kind or registry. Qualify with family:, step: or registry: as needed.",
    )


def _select(catalog: AuthoringCatalog, selector: str) -> tuple[str, str]:
    aliases = {
        entry.schema_id: name
        for name, entry in catalog.document_families.items()
        if entry.schema_id is not None
    }
    fields = {"step": "step_payloads", "family": "document_families", "registry": "registries"}
    kind, separator, name = selector.partition(":")
    for candidate_kind, field in fields.items():
        if separator and candidate_kind != kind:
            continue
        lookup = name if separator else selector
        entries = getattr(catalog, field)
        candidate = (
            aliases.get(lookup, lookup)
            if candidate_kind == "family" and lookup not in entries else lookup
        )
        if candidate in entries:
            return field, candidate
    available = [
        f"{kind}:{name}"
        for kind, field in fields.items()
        for name in getattr(catalog, field)
    ]
    available.extend(f"family:{name}" for name in aliases)
    raise ValueError(
        f"unknown authoring selector {selector!r}. Available selectors: {', '.join(available)}"
    )


def run(args: argparse.Namespace, output: CommandOutput) -> int:
    from feedbax.plugins.bootstrap import BootstrapError
    from feedbax.studio.authoring import authoring_surface

    from feedbax.contracts.refusal import PackagesUnloadable, Place, Refused, UnknownSelector

    try:
        state = load_application()
    except BootstrapError as error:
        raise Refused(PackagesUnloadable(detail=str(error))) from error
    catalog = authoring_surface(state)
    result = catalog
    if args.selector is not None:
        try:
            field, name = _select(catalog, args.selector)
        except ValueError as error:
            raise Refused(UnknownSelector(detail=str(error), at=Place(path=args.selector))) from error
        entry = getattr(catalog, field)[name]
        if output.json:
            result = catalog.model_copy(update={
                "step_payloads": {}, "document_families": {}, "registries": {}, field: {name: entry},
            })
        else:
            result = entry
    if output.json:
        output.response(result, exclude_unset=False)
    else:
        payload = result.model_dump(mode="json", by_alias=True) if isinstance(result, BaseModel) else result
        output.write(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0
