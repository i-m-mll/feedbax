"""A reader of a project's plan that holds what it was sent and asks only for what differs, as a Studio window does."""

from __future__ import annotations

from collections import Counter
import json
from threading import Event
from typing import Any

from feedbax.contracts.jobs import StudioPlanCheckFailed, StudioPlanStepChecked, StudioPlanStepCompiled
from tests.support.checked_runs import _within, completed_part, sent_event
from tests.support.hang import HANG_SECONDS
from tests.support.plan_steps import subscribed_steps

KINDS = {"plan-structure": StudioPlanStepCompiled, "train-runs": StudioPlanStepChecked}

type At = tuple[str, str]


class PlanReader:
    """Reads revisions of one project over ``client``, and holds each step's parts of the last one read."""

    def __init__(self, client: Any, url: str) -> None:
        self.client, self.url = client, url
        self.project = client.post(url + "/op/readProject", json={}).json()["project_id"]
        self.parts: dict[str, dict[At, tuple[int, dict]]] = {kind: {} for kind in KINDS}
        self.headers: dict[str, dict] = {}
        self.order: list[At] = []
        self.rows_sent: Counter[str] = Counter()
        self.bytes_sent = 0
        self.read_again = 0
        """How many events completed a part it did not hold, after which it read the reply again."""

    def read(self, *, others: tuple[PlanReader, ...] = ()) -> None:
        """Hold the saved revision, every step compiled and checked, as ``others`` do from the same events."""
        readers = (self, *others)
        for reader in readers:
            reader.rows_sent.clear()
            reader.bytes_sent = reader.read_again = 0
        revision = self.client.post(self.url + "/op/readProject", json={}).json()["revision"]
        arrived = Event()
        with subscribed_steps(self.client.app.state.project_folders.step_events, [self.project], arrived.set) as events:
            pending = [reader._asked(revision) for reader in readers]
            while any(any(steps.values()) for steps in pending):
                assert arrived.wait(HANG_SECONDS)
                arrived.clear()
                for event in events():
                    assert not isinstance(event, StudioPlanCheckFailed), event
                    for reader, steps in zip(readers, pending, strict=True):
                        reader._take(event, revision, steps)

    def _asked(self, revision: str) -> dict[str, set[At]]:
        pending = {}
        for kind in KINDS:
            reply = self._reply(kind, revision)
            self.order = [(step["variant"], step["step_id"]) for step in reply["order"]]
            # Every step is checked anew, also one whose part the reply gives.
            pending[kind] = set(self.order) if kind == "train-runs" else {
                (step["variant"], step["step_id"]) for step in reply.get("pending", ())
            }
            self._started = reply.get("started_check", 0)
        return pending

    def _reply(self, kind: str, revision: str, **query: Any) -> dict:
        response = self.client.get(f"{self.url}/{kind}", params={
            "revision": revision, **query,
            **({"held": ",".join(str(part) for part, _ in self.parts[kind].values())} if self.parts[kind] else {}),
        })
        assert response.status_code == 200, response.text
        reply = response.json()
        self.headers[kind] = {name: reply["window_map"][name] for name in ("variants", "regroup_refused")}
        self._hold(kind, reply, len(response.content))
        return reply

    def _take(self, event: Any, revision: str, pending: dict[str, set[At]]) -> None:
        kind = next(kind for kind, type in KINDS.items() if isinstance(event, type))
        at = event.step.variant, event.step.step_id
        if isinstance(event, StudioPlanStepChecked) and event.check < self._started:
            return
        data = sent_event(event)
        share = data["structure"] if kind == "plan-structure" else data["runs"]
        if share["revision"] != revision or at not in pending[kind]:
            return
        since = share["parts"][0].get("since")
        if since is not None and since != self.parts[kind].get(at, (None,))[0]:
            self.read_again += 1
            self._reply(kind, revision, **({"start": False} if kind == "train-runs" else {}))
        else:
            self._hold(kind, share, len(json.dumps(data)))
        pending[kind].discard(at)

    def _hold(self, kind: str, sent: dict, size: int) -> None:
        self.rows_sent[kind] += len(sent["window_map"]["rows"])
        self.bytes_sent += size
        for stated in sent.get("parts", ()):
            at = stated["variant"], stated["step_id"]
            own = {"parts": [stated], "rows": [row for row in sent["rows"] if _within(row, "rows", at)], "window_map": {
                name: [item for item in items if _within(item, name, at)]
                for name, items in sent["window_map"].items() if name not in {"variants", "regroup_refused"}
            }}
            since, held = stated.get("since"), self.parts[kind].get(at)
            assert since is None or held is not None and held[0] == since
            self.parts[kind][at] = stated["part"], completed_part(held[1] if held is not None else {}, own)

    def drawn(self) -> dict:
        """What it holds of the last revision it read, step by step in the plan's order."""
        assert all(set(self.order) <= set(parts) for parts in self.parts.values())
        return {"headers": self.headers, "steps": [
            (kind, at, {name: items for name, items in (
                {"rows": part["rows"]} | {f"map.{name}": items for name, items in part["window_map"].items()}
            ).items() if items}) for kind, parts in self.parts.items() for at in self.order for _, part in (parts[at],)
        ]}
