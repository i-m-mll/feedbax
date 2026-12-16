"""Inspect the declared project Store or transfer a local receipt packet."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from feedbax.bin.project_commands import CommandBackend, CommandOutput
    from feedbax.persistence.collection import Applied
    from feedbax.persistence.retirement import Planned, RetirementRecord, Selection
    from feedbax.contracts.project_io import TextProject
    from feedbax.contracts.store_closure import StoreClosureRef
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider


_PACKET_REF = "packets/export"
_REQUEST_KINDS = {
    "train": "Train", "evaluate": "Evaluate", "analyze": "Analyze", "synthesize": "Synthesize", "render": "figure",
    "report": "Report",
}


def _export_selection(
    store: ImmutableArtifactBlobProvider, args: argparse.Namespace
) -> StoreClosureRef:
    from feedbax.contracts.effective_success import read_committed_success
    from feedbax.contracts.request_refs import NamedMember, ProductRef
    from feedbax.contracts.store_closure import ReceiptRoot, StoreClosureRef
    from feedbax.persistence.committed import CommittedResults

    if args.member is not None and args.product is None:
        raise ValueError("--member requires --product")
    with store._exclusive_lock(create=False):
        committed = CommittedResults(store)
        if (ref := committed.attempt_ref(args.attempt)) is None:
            from feedbax.persistence.retirement import no_committed_receipt

            raise ValueError(no_committed_receipt(store, args.attempt))
        receipt = read_committed_success(committed, ref, store.get_object)
        if receipt.attempt != args.attempt:
            raise ValueError(f"Receipt differs from the committed attempt {args.attempt!r}")

    product = None
    if args.product is not None:
        product = ProductRef(
            request_id=receipt.request.id,
            role=args.product,
            select=NamedMember(member=args.member) if args.member is not None else None,
        )
    return StoreClosureRef(
        roots=(ReceiptRoot(receipt=ref, product=product),),
        include_ancestry=args.include_ancestry,
    )


def _transfer_packet(text: TextProject, args: argparse.Namespace, cwd: Path, output: CommandOutput) -> int:
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.persistence.store_sync import import_packet, sync_store

    store = ImmutableArtifactBlobProvider(text.store_path)
    packet = ImmutableArtifactBlobProvider(Path(os.path.abspath(cwd / args.packet_dir)))
    packet_path = packet.root.resolve()
    if packet_path.is_relative_to(store.root) or store.root.is_relative_to(packet_path):
        raise ValueError("Packet directory and project Store must be separate")

    if args.store_command == "export":
        destination, ref = packet, _PACKET_REF
        result = sync_store(store, destination, _export_selection(store, args), destination_ref=ref)
    else:
        destination, ref = store, f"packets/{args.name}"
        result = import_packet(packet, destination, packet_ref=_PACKET_REF, name=args.name)
    print(
        json.dumps(
            {
                "store": str(destination.root),
                "ref": ref,
                "cloned": result.cloned,
                "reused": result.reused,
                "closure": result.closure.model_dump(mode="json"),
            },
            indent=2,
        ),
        file=output.stdout,
    )
    return 0


def _time(value: str | None) -> float | None:
    from datetime import datetime

    if value is None:
        return None
    moment = datetime.fromisoformat(value)
    return (moment if moment.utcoffset() is not None else moment.astimezone()).timestamp()


def _selectors(args: argparse.Namespace) -> tuple[str, ...]:
    selectors = [f"--attempt {attempt}" for attempt in args.attempt]
    selectors.extend(f"--request {request}" for request in args.request)
    if args.host_db is not None:
        window = "".join(f" --{name} {value}" for name in ("since", "until") if (value := getattr(args, name)))
        selectors.append(f"--host-db {args.host_db}{window}")
    return tuple(selectors)


def _size(count: int) -> str:
    return f"{count / 1e9:.2f} GB" if count >= 1e8 else f"{count / 1e6:.2f} MB" if count >= 1e5 else f"{count} bytes"


_TRASH = (
    "A removal stays in the trash for the project's Keep Removed period; `feedbax store gc --apply` of a plan "
    "made after that deletes it, and `feedbax store gc --empty` deletes everything the trash holds at once."
)


def _show_plan(planned: Planned, output: CommandOutput, keep_removed) -> None:
    from feedbax.contracts.refusal import Place, RetirementRefused
    from feedbax.persistence.retirement import plan_listing

    plan = planned.plan
    if output.json:
        print(json.dumps({
            **plan_listing(planned.store, plan, plan.shared),
            "refusals": [{"subject": item.subject, "detail": item.detail} for item in planned.refusals],
        }, indent=2), file=output.stdout)
        return
    items = plan.attempts
    output.write(f"Plan {plan.id}")
    output.write(
        f"Moves what it removes to the trash, which frees nothing yet. {_TRASH}" if keep_removed.days
        else "Deletes what it removes now."
    )
    if (aside := plan.set_aside) is not None:
        output.write(
            f"Removes the {len(aside.requests)} results the conversion set aside: {len(plan.objects)} objects "
            f"({_size(sum(ref.size_bytes for ref in plan.objects))}), {len(aside.files)} files, {len(aside.refs)} refs, "
            f"{len(aside.manifest_rows)} manifest rows; keeps {len(plan.shared)} shared objects "
            f"({_size(sum(ref.size_bytes for ref in plan.shared))})"
        )
        kinds = Counter(_REQUEST_KINDS.get(kind := request.partition(":")[0], kind) for request in aside.requests)
        for kind, count in sorted(kinds.items()):
            output.write(f"{count}\t{kind}")
        for refusal in planned.refusals:
            output.refused(RetirementRefused(detail=refusal.detail, at=Place(path=refusal.subject)))
        return
    if (releases := planned.selection.releases) is not None:
        removed = {ref.sha256 for ref in plan.objects}
        output.write(
            f"Releases kept outputs of {len(plan.releases)} results: removes {len(plan.objects)} objects "
            f"({_size(sum(ref.size_bytes for ref in plan.objects))}); keeps {len(plan.shared)} shared objects "
            f"({_size(sum(ref.size_bytes for ref in plan.shared))})"
        )
        for release in plan.releases:
            size = sum(ref.size_bytes for ref in release.output if ref.sha256 in removed)
            outputs = ",".join(sorted(releases[release.request].outputs))
            output.write(f"{release.request}\t{release.label or '-'}\t{outputs}\t{_size(size)}")
        for refusal in planned.refusals:
            output.refused(RetirementRefused(detail=refusal.detail, at=Place(path=refusal.subject)))
        return
    output.write(
        f"Removes {len(plan.objects)} objects ({_size(sum(ref.size_bytes for ref in plan.objects))}), "
        f"{sum(len(item.files) for item in items)} files, "
        f"{sum(len(item.refs) for item in items)} refs, "
        f"{sum(len(item.manifest_rows) for item in items)} manifest rows"
    )
    output.write(
        f"Keeps {len(plan.shared)} shared objects ({_size(sum(ref.size_bytes for ref in plan.shared))})"
    )
    for item in items:
        if item.wrote_nothing:
            detail = "wrote nothing"
        else:
            restored = sum(entry.after is not None for entry in item.refs)
            detail = (
                f"{len(item.refs)} refs{f' ({restored} restored)' if restored else ''}, "
                f"{len(item.files)} files"
                + (", receipt scanned for references" if item.scanned else "")
            )
        output.write(f"{item.attempt}\t{item.request or '-'}\t{detail}")
    for refusal in planned.refusals:
        output.refused(RetirementRefused(detail=refusal.detail, at=Place(path=refusal.subject)))


def _retire(text: TextProject, args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> int:
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.persistence.receipt_summaries import ReceiptSummaries
    from feedbax.application.stored_regions import StoredRegionRegistries
    from feedbax.persistence.liveness import keep_removed
    from feedbax.persistence.retirement import (
        plan_release, plan_retirement, plan_set_aside, removal_roots, select_attempts,
    )

    if (args.since or args.until) and args.host_db is None:
        raise ValueError("--since and --until select jobs of --host-db")
    selectors = sum(map(bool, (args.attempt or args.request or args.host_db, args.not_kept is not None, args.set_aside)))
    if selectors > 1:
        raise ValueError("Select by --attempt, --request or --host-db, by --not-kept, or by --set-aside, not by several")
    if not selectors:
        raise ValueError(
            "Name the attempts to retire with --attempt, --request or --host-db, or use --not-kept or --set-aside"
        )
    if args.apply is not None and not args.reason:
        raise ValueError("--apply requires --reason")
    from feedbax import phases

    store = ImmutableArtifactBlobProvider(text.store_path)
    host = backend.state.job_service.host
    registries = backend.state.bootstrap_state.bundle
    summaries = ReceiptSummaries.studio()
    roots = removal_roots(store, text.project, StoredRegionRegistries(registries), host, summaries)
    if roots.finished is not None:
        output.write(f"Finished the interrupted retirement of {len(roots.finished.plan.attempts)} attempts")
    if args.set_aside:
        return _decide(
            plan_set_aside(
                store, documents=roots.documents, refusals=roots.refusals, bindings=roots.bindings, summaries=summaries,
            ),
            args, output, keep_removed(text.configuration.settings),
        )
    if args.not_kept is not None:
        released = _not_kept(args, output, backend)
        if isinstance(released, int):
            return released
        phases.mark("marked results", results=len(released.releases or {}))
        return _decide(
            plan_release(
                store, released, documents=roots.documents, refusals=roots.refusals, bindings=roots.bindings,
                summaries=summaries,
            ),
            args, output, keep_removed(text.configuration.settings),
        )
    host_jobs = ()
    if args.host_db is not None:
        from feedbax.host.store import jobs_written_to_store

        store_id = store.read_store_id()
        if store_id is None:
            raise ValueError(f"{store.root} is not a Store")
        host_jobs = tuple(
            (job.id, job.request, job.state) for job in jobs_written_to_store(
                backend.cwd / args.host_db, store_id, since=_time(args.since), until=_time(args.until),
            )
        )
    selection = select_attempts(
        store, attempts=args.attempt, requests=args.request, host_jobs=host_jobs, selectors=_selectors(args),
        summaries=summaries,
    )
    phases.mark("selection", attempts=len(selection.attempts))
    planned = plan_retirement(
        store, selection, documents=roots.documents, refusals=roots.refusals, bindings=roots.bindings,
        labels=_labels(host, text.root.name, set(selection.requests.values())), summaries=summaries,
    )
    return _decide(planned, args, output, keep_removed(text.configuration.settings))


def _labels(host, project: str, requests: set[str]) -> dict[str, str]:
    """The step and node of each job of ``requests`` the Host knows, by job; none when the Host does not answer."""
    from feedbax.contracts.refusal import Refused

    try:
        snapshot = host.jobs_snapshot(project=project, start_host=False, reading=sorted(requests))
    except Refused:
        return {}
    return {job["id"]: label for job in snapshot["jobs"] if (label := job["data"].get("label"))}


def _collect(text: TextProject, args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> int:
    """Print the collection plan of the project's Store, apply the plan ``--apply`` names, or empty the trash;
    refused when the Host cannot say which jobs may still run."""
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.persistence.liveness import Days
    from feedbax.persistence.retirement import RetirementRefused

    collection = backend.state.store_collection
    if args.empty:
        if args.apply is not None:
            raise ValueError("--empty empties the trash; it applies no plan")
        emptied = collection.empty(text)
        output.write(f"Emptied {len(emptied)} removals ({_size(sum(item.size for item in emptied))}) from the trash")
        return 0
    keep = None if args.keep is None else Days.read(args.keep if args.keep == "none" else int(args.keep))
    if args.apply is not None:
        try:
            applied = collection.apply(text, args.apply, keep)
        except RetirementRefused as refused:
            raise ValueError(f"Nothing was removed, and plan {args.apply} can still be applied: {refused}") from None
        _show_applied(ImmutableArtifactBlobProvider(text.store_path), args.apply, applied, output)
        return 0
    _show_collection(collection.plan(text, keep), output)
    return 0


def _show_applied(store: ImmutableArtifactBlobProvider, plan: str, applied: Applied, output: CommandOutput) -> None:
    """What the apply of ``plan`` removed, each thing on its list it left and why, what the list did not name, and
    whether the plan can still be applied."""
    unlisted = applied.unlisted
    if output.json:
        print(json.dumps({
            **({"record": None} if applied.record is None else _record_json(store, applied.record, applied.record.id)),
            "emptied": [{"record": item.record, "bytes": item.size} for item in applied.emptied],
            "left": [
                {"kind": item.kind, "name": item.name, "why": item.why, **({"request": item.request} if item.request else {})}
                for item in applied.left
            ],
            "unlisted": asdict(unlisted),
            "usable_until": None if applied.usable_until is None else applied.usable_until.isoformat(),
        }, indent=2), file=output.stdout)
        return
    if applied.record is not None:
        _show_record(store, applied.record, output)
    elif not applied.emptied:
        output.write("Removed nothing")
    if applied.emptied:
        output.write(
            f"Emptied {len(applied.emptied)} removals ({_size(sum(item.size for item in applied.emptied))}) "
            "from the trash"
        )
    for item in applied.left:
        output.write(f"left\t{item.kind}\t{f'{item.request}\t' if item.request else ''}{item.name}\t{item.why}")
    newer = ", ".join(f"{count} {name}" for count, name in (
        (unlisted.results, "past results"), (unlisted.objects, "unreferenced objects"),
        (unlisted.leftovers, "leftovers"), (unlisted.removals, "earlier removals"),
    ) if count)
    if newer:
        output.write(f"Leaves {newer} that became removable after the plan was made; a new plan lists them")
    output.write(
        f"Plan {plan} is used up" if applied.usable_until is None
        else f"Plan {plan} can still be applied until {applied.usable_until.isoformat(timespec='minutes')}"
    )


def _show_collection(plan, output: CommandOutput) -> None:
    if output.json:
        print(json.dumps(_plan_json(plan), indent=2), file=output.stdout)
        return
    output.write(f"Plan {plan.id}")
    what = (
        f"{len(plan.due)} past results, {len(plan.unreferenced)} unreferenced objects, {len(plan.leftovers)} leftovers"
    )
    if plan.keep_removed.days:
        output.write(
            f"Moves {_size(plan.removes)} to the trash, which frees nothing yet: {what}. "
            f"Keeps past results {plan.keep.days} days."
        )
        output.write(
            f"Frees {_size(plan.freed)} now, by deleting the {len(plan.emptied)} earlier removals the trash has held "
            f"{plan.keep_removed.days} days. {_TRASH}"
        )
    else:
        output.write(f"Deletes {_size(plan.removes)} now: {what}. Keeps past results {plan.keep.days} days.")
    for item in plan.due:
        output.write(f"due\t{item.request or item.attempt}\t{item.why} since {item.since.date()}\t{_size(item.size)}")
    for item in plan.waiting:
        if item.held_by:
            when = f"held by {_jobs(item.held_by)}"
        elif item.read_by_waiting:
            when = "read by a result not yet due"
        else:
            when = f"due {item.due_at.date() if item.due_at else '-'}"
        output.write(f"waiting\t{item.request or item.attempt}\t{item.why} since {item.since.date()}\t{when}\t{_size(item.size)}")
    for item in plan.trains:
        held = f"\theld by {_jobs(item.held_by)}" if item.held_by else ""
        output.write(f"Train\t{item.request}\t{item.why} since {item.since.date()}{held}\t{_size(item.size)}")
    for entry in plan.train_entries:
        output.write(f"Train attempt\t{entry.request}\t{entry.attempt}\t{_size(entry.size)}")
    for removal in plan.emptied:
        output.write(f"empties\t{removal.record[:16]}\t{_size(removal.size)}")
    if plan.young:
        output.write(
            f"Leaves {len(plan.young)} unreferenced objects ({_size(sum(ref.size_bytes for ref in plan.young))}) "
            "written in the last day"
        )
    for gap in plan.gaps:
        blocks = {"removal": "blocks removing past results and unreferenced objects",
                  "unreferenced": "blocks removing unreferenced objects", "unstated": "blocks finding unstated results",
                  "nothing": "blocks nothing"}[gap.blocks]
        output.write(f"gap\t{gap.subject}\t{gap.detail}\t{blocks}")


def _jobs(jobs) -> str:
    return ", ".join(f"job {job.label or job.job} ({job.state})" for job in jobs)


def _plan_json(plan) -> dict:
    def past(item) -> dict:
        return {
            "attempt": item.attempt, "request": item.request, "why": item.why, "since": item.since.isoformat(),
            "due_at": None if item.due_at is None else item.due_at.isoformat(), "bytes": item.size,
            **({"read_by_waiting": True} if item.read_by_waiting else {}),
            **({"held_by": [
                {"job": job.job, "state": job.state, **({"label": job.label} if job.label else {})} for job in item.held_by
            ]} if item.held_by else {}),
        }

    return {
        "plan": plan.id, "at": plan.at.isoformat(), "keep": plan.keep.json(),
        "removes": plan.removes, "freed": plan.freed,
        "due": [past(item) for item in plan.due], "waiting": [past(item) for item in plan.waiting],
        "trains": [past(item) for item in plan.trains],
        "train_attempts": [{"attempt": entry.attempt, "request": entry.request, "bytes": entry.size} for entry in plan.train_entries],
        "unreferenced": [{"object": ref.sha256, "bytes": ref.size_bytes} for ref in plan.unreferenced],
        "young": {"objects": len(plan.young), "bytes": sum(ref.size_bytes for ref in plan.young)},
        "leftovers": [{"path": item.path, "bytes": item.size} for item in plan.leftovers],
        "keep_removed": plan.keep_removed.json(),
        "emptied": [
            {"record": item.record, "removed_at": None if item.removed_at is None else item.removed_at.isoformat(),
             "bytes": item.size}
            for item in plan.emptied
        ],
        "gaps": [{"subject": gap.subject, "detail": gap.detail, "blocks": gap.blocks} for gap in plan.gaps],
    }


def _decide(planned: Planned, args: argparse.Namespace, output: CommandOutput, keep_removed) -> int:
    """Show the plan, or apply it when ``--apply`` names it."""
    from feedbax.persistence.retirement import PlanChanged, RetirementRefused, apply_retirement

    store = planned.store
    if args.apply is None:
        _show_plan(planned, output, keep_removed)
        return 2 if planned.refusals else 0
    from feedbax.project_environment import source_digest
    from feedbax.validity.source import source_catalog

    try:
        record = apply_retirement(
            planned, args.apply, reason=args.reason, source=source_digest(source_catalog(None)),
            keep_removed=keep_removed,
        )
    except PlanChanged as changed:
        _show_plan(changed.planned, output, keep_removed)
        raise ValueError(f"The plan is now {changed.planned.plan.id}, not {args.apply}; nothing was removed") from None
    except RetirementRefused as refused:
        _show_plan(replace(planned, refusals=refused.refusals), output, keep_removed)
        return 2
    _show_record(store, record, output)
    return 0


def _not_kept(args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> Selection | int:
    """The current kept outputs that are now marked not kept, by the function `feedbax result list --marked-not-kept`
    lists them with, narrowed to ``--not-kept``'s address when it names one; 2 after refusing an address of a node or
    step marked kept."""
    from feedbax.contracts.refusal import Place, Refused, RetirementOfKept
    from feedbax.persistence.retirement import Selection
    from feedbax.web.services.result_keeping import KeptResults, marks_kept, released

    from .project_plan import _addressed, _targets

    plan, marked = backend.state.result_keeping.marked_not_kept(backend.open_project(args.project_dir))
    address = args.not_kept
    if address:
        targets = _targets(plan, [address], None, backend.state.project_folders.regions)
        marked = [item for item in marked if _addressed(item.key, targets, plan)]
        kept = [
            target for variant, found in (targets or {}).items() for target in found
            if target.card in plan.variant_projects[variant].steps
            and marks_kept(
                plan.variant_projects[variant], backend.state.project_folders.regions, target.card, target.element,
            )
        ]
        if kept and not marked:
            raise Refused(RetirementOfKept(address=address, at=Place(path=address)))
    return Selection(
        selectors=(f"--not-kept {address}".rstrip(),), attempts=(), releases=released(KeptResults(tuple(marked))),
    )


def _record_json(store: ImmutableArtifactBlobProvider, record: RetirementRecord, name: str) -> dict:
    from feedbax.persistence.retirement import plan_listing

    return {
        "record": name, "retired_at": record.retired_at.isoformat(), "reason": record.why,
        "source": record.source, "act": record.act, "selectors": list(record.selectors),
        **plan_listing(store, record.plan, record.shared),
    }


def _show_record(
    store: ImmutableArtifactBlobProvider, record: RetirementRecord, output: CommandOutput, name: str | None = None,
) -> None:
    plan = record.plan
    if output.json:
        print(json.dumps(_record_json(store, record, name or record.id), indent=2), file=output.stdout)
        return
    subjects = (
        f"{len(plan.set_aside.requests)} results set aside" if plan.set_aside is not None
        else f"{len(plan.releases)} releases" if plan.releases else f"{len(plan.attempts)} attempts"
    )
    objects = (*plan.objects, *plan.unreferenced)
    output.write(
        f"{record.retired_at.isoformat()}\t{subjects}\t{len(objects)} objects "
        f"({_size(sum(ref.size_bytes for ref in objects))})\t{record.why}"
        + (f"\t{name}" if name else "")
    )


def _retired(text: TextProject, args: argparse.Namespace, output: CommandOutput) -> int:
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.persistence.retirement import retirement_records

    store = ImmutableArtifactBlobProvider(text.store_path)
    records = retirement_records(store)
    if args.record is not None:
        found = [(name, record) for name, record in records if name.startswith(args.record)]
        if len(found) != 1:
            raise ValueError(f"{len(found)} retirements match {args.record!r}")
        name, record = found[0]
        _show_record(store, record, output, name)
        if not output.json:
            for item in record.plan.attempts:
                output.write(f"{item.attempt}\t{item.request or '-'}")
            for release in record.plan.releases:
                output.write(f"{release.attempt}\t{release.request}\t{release.label or '-'}\treleased")
            for request in record.plan.set_aside.requests if record.plan.set_aside is not None else ():
                output.write(f"{request}\tset aside")
        return 0
    for name, record in records:
        _show_record(store, record, output, name[:16])
    return 0


def _converted(text: TextProject, args: argparse.Namespace, output: CommandOutput) -> int:
    """What the Store's conversion of request ids restated and what it set aside, from the one record
    `read_conversion` reads."""
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.persistence.request_restatement import read_conversion

    record = read_conversion(ImmutableArtifactBlobProvider(text.store_path))
    if output.json:
        print(json.dumps({
            "converted": [{"old": old, "new": new} for old, new in sorted(record.ids.items())],
            "set_aside": [{"request": request, "reason": reason} for request, reason in sorted(record.left.items())],
        }, indent=2), file=output.stdout)
        return 0
    if not record.ids and not record.left:
        output.write("The Store has not been converted")
        return 0
    output.write("The Store has been converted")
    for title, requests in (("restated", record.ids), ("set aside", record.left)):
        kinds = Counter(_REQUEST_KINDS.get(kind := request.partition(":")[0], kind) for request in requests)
        output.write(f"{len(requests)} {title}" + "".join(f"\t{count} {kind}" for kind, count in sorted(kinds.items())))
    for reason, count in sorted(Counter(record.left.values()).items(), key=lambda item: (-item[1], item[0])):
        output.write(f"{count}\tset aside\t{reason}")
    return 0


def _restore(text: TextProject, args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> int:
    restored = backend.state.store_collection.restore(text, args.record)
    if output.json:
        print(json.dumps({
            "record": restored.record, "files": list(restored.files), "refs": list(restored.refs),
            "moved": list(restored.moved),
        }, indent=2), file=output.stdout)
        return 0
    output.write(f"Restored {len(restored.files)} files and {len(restored.refs)} refs of {restored.record[:16]}")
    for name in restored.moved:
        output.write(f"left\trefs/{name}\tchanged since the removal")
    return 0


def run(args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> int:
    from feedbax.contracts.project_io import locate_text_project
    from feedbax.contracts.refusal import Refused, StoreRefused
    from feedbax.web.families import family_refused

    from .project_commands import file_unavailable

    try:
        root, declaration = locate_text_project(backend.cwd / args.project_dir)
        text = backend.state.project_folders.read_native(root, declaration=declaration)
        if args.store_command in ("export", "import"):
            return _transfer_packet(text, args, backend.cwd, output)
        if args.store_command == "retire":
            return _retire(text, args, output, backend)
        if args.store_command == "retired":
            return _retired(text, args, output)
        if args.store_command == "converted":
            return _converted(text, args, output)
        if args.store_command == "restore":
            return _restore(text, args, output, backend)
        return _collect(text, args, output, backend)
    except ValueError as error:
        raise (family_refused(error) or Refused(StoreRefused(detail=str(error)))) from error
    except OSError as error:
        raise file_unavailable(error, args.project_dir) from error
