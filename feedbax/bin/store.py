"""Inspect the declared project Store or transfer a local receipt packet."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from feedbax.bin.project_commands import CommandBackend, CommandOutput
    from feedbax.persistence.retirement import Planned, RetirementRecord
    from feedbax.contracts.project_io import TextProject
    from feedbax.contracts.store_closure import StoreClosureRef
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider


_PACKET_REF = "packets/export"


def _export_selection(
    store: ImmutableArtifactBlobProvider, args: argparse.Namespace
) -> StoreClosureRef:
    from feedbax.contracts.effective_success import (
        INDEX_REF,
        decode_success_index,
        read_committed_success,
    )
    from feedbax.contracts.request_refs import NamedMember, ProductRef
    from feedbax.contracts.store_closure import ReceiptRoot, StoreClosureRef

    if args.member is not None and args.product is None:
        raise ValueError("--member requires --product")
    with store._exclusive_lock(create=False):
        index = decode_success_index(store.read_ref(INDEX_REF))
        if (ref := index.attempts.get(args.attempt)) is None:
            from feedbax.persistence.retirement import no_committed_receipt

            raise ValueError(no_committed_receipt(store, args.attempt))
        receipt = read_committed_success(index, ref, store.get_object)
        if receipt.attempt != args.attempt:
            raise ValueError(f"Receipt differs from the indexed attempt {args.attempt!r}")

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


def _show_plan(planned: Planned, output: CommandOutput) -> None:
    from feedbax.persistence.retirement import plan_listing

    plan = planned.plan
    if output.json:
        print(json.dumps({
            **plan_listing(planned.snapshot.store, plan, plan.shared),
            "refusals": [{"subject": item.subject, "detail": item.detail} for item in planned.refusals],
        }, indent=2), file=output.stdout)
        return
    items = plan.attempts
    output.write(f"Plan {plan.id}")
    output.write(
        f"Removes {len(plan.objects)} objects ({_size(sum(ref.size_bytes for ref in plan.objects))}), "
        f"{sum(len(item.files) for item in items)} files, "
        f"{sum(len(item.refs) for item in items)} refs, "
        f"{sum(len(item.retention) for item in items) + len(plan.import_roots)} retention records, "
        f"{sum(len(item.index) for item in items)} index entries, "
        f"{sum(len(item.manifest_rows) for item in items)} manifest rows"
    )
    output.write(
        f"Keeps {len(plan.shared)} shared objects ({_size(sum(ref.size_bytes for ref in plan.shared))})"
    )
    for item in items:
        if item.wrote_nothing:
            detail = "wrote nothing"
        else:
            restored = sum(entry.after is not None for entry in item.index)
            detail = (
                f"{len(item.index)} index entries{f' ({restored} restored)' if restored else ''}, "
                f"{len(item.refs)} refs, {len(item.files)} files, {len(item.retention)} retention records"
                + (", receipt scanned for references" if item.scanned else "")
            )
        output.write(f"{item.attempt}\t{item.request or '-'}\t{detail}")
    for refusal in planned.refusals:
        output.error("retirement_refused", refusal.detail, path=refusal.subject, address=refusal.subject)


def _retire(text: TextProject, args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> int:
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.persistence.retirement import (
        PlanChanged, RetirementRefused, apply_retirement, finish_retirement, plan_retirement, retired_attempts,
        select_attempts, unfinished_retirement,
    )
    from feedbax.project_retention import project_observations
    from feedbax.host.protocol import LIVE_STATES

    if (args.since or args.until) and args.host_db is None:
        raise ValueError("--since and --until select jobs of --host-db")
    if not (args.attempt or args.request or args.host_db):
        raise ValueError("Name the attempts to retire with --attempt, --request or --host-db")
    if args.apply is not None and not args.reason:
        raise ValueError("--apply requires --reason")
    store = ImmutableArtifactBlobProvider(text.store_path)
    host = backend.state.job_service.host
    if args.apply is not None and unfinished_retirement(store) is not None:
        observed = project_observations(text, host, retired=retired_attempts(store))
        finished = finish_retirement(store, observations=observed.roots)
        if finished is not None:
            output.write(f"Finished the interrupted retirement of {len(finished.plan.attempts)} attempts")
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
    )
    observed = project_observations(text, host, retired=retired_attempts(store) | set(selection.attempts))
    live = () if observed.snapshot is None else tuple(
        (job["id"], job["request"]) for job in observed.snapshot["jobs"] if job["state"] in LIVE_STATES
    )
    labels = {} if observed.snapshot is None else {
        job["id"]: label for job in observed.snapshot["jobs"] if (label := job["data"].get("label"))
    }
    planned = plan_retirement(
        store, selection, observations=observed.roots, observation_errors=observed.errors, live_jobs=live,
        labels=labels,
    )
    if args.apply is None:
        _show_plan(planned, output)
        return 2 if planned.refusals else 0
    from feedbax.project_environment import source_digest
    from feedbax.validity.source import source_catalog

    try:
        record = apply_retirement(
            planned, args.apply, reason=args.reason, source=source_digest(source_catalog(None)),
        )
    except PlanChanged as changed:
        _show_plan(changed.planned, output)
        raise ValueError(f"The plan is now {changed.planned.plan.id}, not {args.apply}; nothing was removed") from None
    except RetirementRefused as refused:
        _show_plan(replace(planned, refusals=refused.refusals), output)
        return 2
    _show_record(store, record, output)
    return 0


def _show_record(
    store: ImmutableArtifactBlobProvider, record: RetirementRecord, output: CommandOutput, name: str | None = None,
) -> None:
    from feedbax.persistence.retirement import plan_listing

    plan = record.plan
    if output.json:
        print(json.dumps({
            "record": name, "retired_at": record.retired_at.isoformat(), "reason": record.reason,
            "source": record.source, "selectors": list(record.selectors),
            **plan_listing(store, plan, record.shared),
        }, indent=2), file=output.stdout)
        return
    output.write(
        f"{record.retired_at.isoformat()}\t{len(plan.attempts)} attempts\t{len(plan.objects)} objects "
        f"({_size(sum(ref.size_bytes for ref in plan.objects))})\t{record.reason}"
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
        return 0
    for name, record in records:
        _show_record(store, record, output, name[:16])
    return 0


def run(args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> int:
    from feedbax.contracts.project_io import find_text_project, read_text_project_snapshot
    from feedbax.host import HostError

    try:
        text = read_text_project_snapshot(find_text_project(backend.cwd / args.project_dir))
        if args.store_command in ("export", "import"):
            return _transfer_packet(text, args, backend.cwd, output)
        if args.store_command == "retire":
            return _retire(text, args, output, backend)
        if args.store_command == "retired":
            return _retired(text, args, output)

        from feedbax.project_retention import inspect_project_retention

        report = inspect_project_retention(text, backend.state.job_service.host)
    except (HostError, ValueError, OSError) as error:
        output.failure(error, path=args.project_dir)
        return 2
    print(json.dumps({"dry_run": True, **asdict(report)}, indent=2), file=output.stdout)
    return 2 if report.objects.gaps else 0
