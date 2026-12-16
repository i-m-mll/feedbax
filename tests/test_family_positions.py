"""A family's member by position is the member the whole expansion gives at that position, and asking for members binds
only those asked for, whatever the family's size."""

from math import prod
from types import SimpleNamespace

from hypothesis import given, settings, strategies as st
import numpy as np
import pytest

from feedbax.contracts import member_family
from feedbax.contracts.member_family import FamilyPositions, expand_family, expand_members, member_at
from feedbax.contracts.project import Project
from feedbax.contracts.set_document import SET_DOCUMENT_SCHEMA_ID, SetEntry, read_set
from feedbax.contracts.stored_members import scoped_set_member_id
from feedbax.contracts.studio_sets import StudioMemberKey, StudioSetMembersRequest
from feedbax.contracts.studio_trials import StudioMemberRange
from feedbax.execution.trial_record import SetChoices, trial_set_entries
from feedbax.project_location import ProjectFolderInvalid
from feedbax.web.services.set_authoring import set_members
from tests.support.set_view import BASE, PROJECT

pytest_plugins = ["tests.support.set_view"]

REVISION = "0" * 64


@st.composite
def families(draw):
    """A family of named and sequence indices (two to four values each), crossed or zipped."""
    zipped = draw(st.booleans())
    names = draw(st.lists(st.sampled_from(["a", "b", "c"]), min_size=1, max_size=3, unique=True))
    shared = draw(st.integers(2, 4))
    over = {}
    sizes = []
    for name in names:
        size = shared if zipped else draw(st.integers(1, 4))
        sizes.append(size)
        if draw(st.booleans()):
            over[name] = {
                f"v{position}": {"value": position * 10, "label": f"{name}{position}"} if position % 2 else position * 10
                for position in range(size)
            }
        else:
            first = draw(st.integers(-3, 3))
            over[name] = f"{first}..{first + size - 1}"
    return SetEntry.model_validate({
        "label": "Family", "over": over, "combination": "zip" if zipped else "cross",
        "task_variables": {"x": {"label": "X", "type": {"base": "real"}, "value": f"{names[0]} + 1"}},
    }), shared if zipped else prod(sizes)


@settings(max_examples=60, deadline=None)
@given(families())
def test_a_member_at_a_position_is_the_one_the_whole_expansion_has_there_and_its_key_gives_the_position_back(drawn):
    """Catches a member box that shows another member than the plan's at the same position (the last index varies
    fastest), or a key that opens the wrong one."""
    entry, count = drawn
    expanded = list(expand_family("fam", entry))
    assert len(expanded) == count
    positions = FamilyPositions("fam", entry)
    assert positions.count == count
    for ordinal, expected in enumerate(expanded):
        assert member_at("fam", entry, ordinal) == expected
        assert positions.ordinal(expected.key) == ordinal
    assert positions.ordinal("fam-nowhere") is None
    assert positions.ordinal("other-0") is None
    with pytest.raises(IndexError):
        positions.at(count)


def _project(entries: int, size: int) -> Project:
    """A Set of ``entries`` entries, the first a family of ``size`` members and the rest plain."""
    shown = {"over": {"n": f"0..{size - 1}"}}
    return Project.model_validate({"steps": {}, "documents": {"bank": {
        "label": "Bank", "schema": SET_DOCUMENT_SCHEMA_ID, "payload": {"entries": {
            "fam": {"label": "Family", **shown},
            **{f"plain{index}": {"label": f"Plain {index}"} for index in range(entries - 1)},
        }},
    }}})


def _folders(project: Project):
    return SimpleNamespace(read=lambda *_, **__: SimpleNamespace(project=project))


@pytest.fixture
def binds(monkeypatch):
    """The members bound so far, counted at the one place a member's body is substituted."""
    bound = []
    original = member_family._expand_selection

    def count(member, selection):
        bound.append(selection.key)
        return original(member, selection)

    monkeypatch.setattr(member_family, "_expand_selection", count)
    return bound


@pytest.mark.parametrize("size", [4, 1024])
@pytest.mark.parametrize("entries", [1, 100])
def test_a_range_of_members_binds_that_many_and_a_key_binds_one(binds, entries, size):
    """Catches a members read that binds the whole family, or every family of the Set, to show the few in view."""
    project = _project(entries, size)
    width = 3
    first = size - width - 1
    asked = set_members(_folders(project), "p", StudioSetMembersRequest(
        revision=REVISION, set="bank", entry="fam", members=StudioMemberRange(first=first, count=width),
    ))
    assert asked.count == size
    assert [(member.ordinal, member.key) for member in asked.members] == [
        (ordinal, f"fam-{ordinal}") for ordinal in range(first, first + width)
    ]
    assert len(binds) == width
    binds.clear()
    keyed = set_members(_folders(project), "p", StudioSetMembersRequest(
        revision=REVISION, set="bank", entry="fam", members=StudioMemberKey(key=f"fam-{size - 1}"),
    ))
    assert [member.ordinal for member in keyed.members] == [size - 1]
    assert len(binds) == 1
    with pytest.raises(ProjectFolderInvalid):
        set_members(_folders(project), "p", StudioSetMembersRequest(
            revision=REVISION, set="bank", entry="fam", members=StudioMemberKey(key=f"fam-{size}"),
        ))


@pytest.mark.parametrize("size", [4, 1024])
@pytest.mark.parametrize("sampling", ["weighted", "listed", "cooccurring"])
def test_labelling_sampled_trials_binds_at_most_one_member_each_and_names_the_member_the_trial_got(binds, size, sampling):
    """Catches a trial's Set labels that expand every member of every entry, or that name the neighbouring member where
    a choice falls on the first or last member of an entry."""
    set_entries = read_set(_project(3, size).documents.get, "bank").entries
    reference = list(expand_members(set_entries, unique_labels=True))
    choices = SetChoices("bank", "bank", sampling == "cooccurring", set_entries)
    picked = [1, size, size + 1, size + 2]
    variables = []
    for choice in picked:
        item = reference[choice - 1]
        variables.append(
            {scoped_set_member_id("bank", member.key): np.asarray(member.key == item.key) for member in reference}
            if sampling == "cooccurring"
            else {"bank": np.asarray(item.key if sampling == "listed" else choice)}
        )
    binds.clear()
    got = [trial_set_entries(trial, [choices]) for trial in variables]
    assert len(binds) <= len(picked)
    assert [[(entry.entry, entry.member, entry.label) for entry in entries] for entries in got] == [
        [(reference[choice - 1].source_key, reference[choice - 1].key if reference[choice - 1].coordinates else None,
          reference[choice - 1].value.label)]
        for choice in picked
    ]


def test_the_route_answers_a_range_and_a_key_of_a_stored_family_and_refuses_what_is_not_one(studio):
    """Catches a route that lists the members in another order than the Set view does, or answers for a plain entry."""
    folders, client = studio
    revision = folders.read(PROJECT).revision

    def ask(entry, members):
        return client.post(f"{BASE}/authoring/set-members", json={
            "revision": revision, "set": "bank", "entry": entry, "members": members,
        })

    seen = {member["key"]: member for member in client.post(f"{BASE}/authoring/set-view", json={
        "revision": revision, "step": "kick-check", "set": "bank",
    }).json()["models"][0]["entries"][1]["members"]}
    window = ask("pulse", {"first": 1, "count": 2})
    assert window.status_code == 200, window.text
    assert window.json()["count"] == 4
    assert [member["ordinal"] for member in window.json()["members"]] == [1, 2]
    assert all(
        {name: member[name] for name in ("key", "label", "indices", "variables")} == seen[member["key"]]
        for member in window.json()["members"]
    )
    (keyed,) = ask("pulse", {"key": window.json()["members"][1]["key"]}).json()["members"]
    assert keyed["ordinal"] == 2
    assert ask("nominal", {}).status_code == 422
    assert ask("pulse", {"key": "pulse-nope"}).status_code == 422
