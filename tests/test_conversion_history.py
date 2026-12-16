"""What a Store keeps of the conversions of request ids that earlier releases made: records no release writes any
longer, read as history."""

import json

from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.store_closure import StoreClosureRef
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.store_check import check_store
from tests.support.application_registry import application_registries
from tests.support.commands import backend, command
from tests.support.conversion_record import write_conversion
from tests.support.project_analyze_plan import _project
from tests.support.saved_project import save_project
from feedbax.web.services.project_folder import ProjectFolderService

ASIDE = f"analyze:{'a' * 64}"


def _project_with_store(tmp_path):
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    save_project(folders.root / "base", _project(), store=str(store.root))
    return folders, store


def _gc_plan(state, folders) -> dict:
    code, out, err = command(state, "store", "gc", "--json", folders.root / "base")
    assert code == 0, err
    return json.loads(out)


def test_a_retirement_that_set_aside_results_is_listed_checked_and_collected_and_cannot_be_restored(
    tmp_path, inline_host,
):
    """A Store holds the record of a retirement that removed results a conversion had set aside, written in the form
    an earlier release gave it. Caught: `store retired`, `check` or `gc` fails on the record or does not list it, or a
    restore of it puts anything back instead of saying the trash holds nothing."""
    folders, store = _project_with_store(tmp_path)
    record = store.store_object(canonical_json_v2_bytes({
        "schema_version": "feedbax.store.retirement.v1", "retired_at": "2026-12-15T12:00:00Z", "source": "code",
        "reason": "set aside by a conversion", "selectors": ["--set-aside"],
        "plan": {"set_aside": {"requests": [ASIDE], "refs": [], "files": []}},
    }))
    name = record.sha256
    assert store.compare_and_swap_ref(
        f"retired/{name}", expected=None, replacement=StoreClosureRef(roots=(record,)).model_dump(mode="json"),
    )
    assert check_store(store).findings == ()
    with backend(folders.root, host=inline_host) as state:
        code, out, err = command(state, "store", "retired", "--project-dir", folders.root / "base")
        assert code == 0, err
        assert "1 results set aside\t0 objects" in out and name[:16] in out, out
        _gc_plan(state, folders)
        code, out, err = command(state, "store", "restore", name[:12], "--project-dir", folders.root / "base")
        assert code == 2 and f"The trash no longer holds removal {name}" in err, (code, err)


def test_a_store_with_the_record_of_a_conversion_is_checked_and_collected(tmp_path, inline_host):
    """A Store holds the record a conversion of request ids left, with the requests it restated, set aside and the
    retirements made before it. Caught: `check` or `gc` fails on the Store, or collects the record's object while
    its ref names it."""
    folders, store = _project_with_store(tmp_path)
    write_conversion(
        store, ids={f"train:{'b' * 64}": f"train:{'c' * 64}"}, left={ASIDE: "its producer cannot be resolved"},
        retired=frozenset({"0" * 64}),
    )
    assert check_store(store).findings == ()
    with backend(folders.root, host=inline_host) as state:
        plan = _gc_plan(state, folders)
    named = store.read_ref("conversions/request-ids")
    assert named is not None
    held = StoreClosureRef.model_validate(named).roots[0]
    assert held.sha256 not in {item["object"] for item in plan["unreferenced"]}
