"""A job worker started under a low limit on open files still reads an Analyze's every member."""

from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import socket
import subprocess
import sys

import numpy as np
import pytest

from feedbax.contracts.dataset import DATASET_MEDIA_TYPE
from feedbax.contracts.effective_success import Product
from feedbax.contracts.request_identity import encode_request
from feedbax.contracts.request_refs import InputMember, ProductRef
from feedbax.contracts.request_specs import AnalysisRequestSpec, RenderRequestSpec
from feedbax.contracts.table_document import TableDocument
from feedbax.dataset import Dataset, Variable
from feedbax.host import memory
from feedbax.host.io import TOKEN_ENV, encode, read_worker_result, receive, write_json
from feedbax.host.launcher import command
from feedbax.host.light_jobs import LightDelivery, LightOperation
from feedbax.host.protocol import LIGHT_ENTRYPOINT, MAX_RPC_BYTES
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import publish_dataset
from feedbax.persistence.effective_success import SuccessView, store_request
from tests.support.hang import HANG_SECONDS

_SOFT_LIMIT = 64
_MEMBERS = 80
_REPOSITORY = Path(__file__).resolve().parents[1]


def _table_over_members(tmp_path: Path) -> tuple[Path, Path]:
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    members, origins = [], {}
    for index in range(_MEMBERS):
        saved = publish_dataset(store, Dataset.from_arrays(
            {"response": Variable(np.full(2, float(index)), ("sample",))}, schema_id="fixture.response.v1",
        ))
        producer = store_request(store, encode_request(AnalysisRequestSpec(analysis_type=f"fixture.{index}"), {}))
        published = SuccessView(store).publish(producer, attempt=f"source-{index}", products={"data": (Product(
            name="data", content=saved.content.model_copy(update={"media_type": DATASET_MEDIA_TYPE}),
            descriptor={"descriptor_sha256": saved.descriptor_sha256},
        ),)})
        origins[producer.id] = published.ref.model_dump(mode="json")
        members.append(InputMember(key=f"m{index}", reference=ProductRef(request_id=producer.id, role="data")))
    table = TableDocument.model_validate({"dataset": "data", "rows": ["member", "sample"], "columns": [{"value": "response"}]})
    delivery = LightDelivery(
        project_id="fixture", manifest_root=store.root,
        operations=(LightOperation(
            request=store_request(store, encode_request(RenderRequestSpec(document=table), {"data": tuple(members)})), produces={"table": True},
        ),),
    )
    payload, bindings = tmp_path / "delivery.json", tmp_path / "bindings.json"
    payload.write_text(delivery.model_dump_json())
    bindings.write_text(json.dumps({"kind": "light", "model": None, "origins": origins}))
    return payload, bindings


def _low_limit() -> None:
    resource.setrlimit(resource.RLIMIT_NOFILE, (_SOFT_LIMIT, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))


@pytest.mark.real_process("The worker process must start under the low limit its launcher inherited, as under launchd.")
def test_an_analyze_over_more_members_than_the_inherited_open_file_limit_succeeds(tmp_path):
    """The test stands in for the Host, which grants the job's memory claim."""
    payload, bindings = _table_over_members(tmp_path)
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({"warm_entrypoint": LIGHT_ENTRYPOINT, "preload": ["tests.support.uncached_datasets"]}))
    startup = tmp_path / "startup.log"
    startup.touch()
    job = tmp_path / "job"
    job.mkdir()
    write_json(job / memory.GRANT_FILE, {"claim": 1, "bytes": 2**40})
    paths = {name: str(job / name) for name in ("event_log", "log", "frame", "stop_file", "scratch")}
    control, peer = socket.socketpair()
    report, reported = os.pipe()
    with control, peer:
        worker = subprocess.Popen(
            command(sys.executable, "worker", str(peer.fileno()), str(reported), str(profile)),
            cwd=_REPOSITORY, env=dict(os.environ, **{TOKEN_ENV: "token"}), preexec_fn=_low_limit,
            pass_fds=(peer.fileno(), reported), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        os.close(reported)
        assert receive(control, MAX_RPC_BYTES)["kind"] == "ready"
        control.sendall(encode({
            "job_id": "attempt", "argv": ["python"], "startup_log": str(startup),
            "requests": {json.loads(payload.read_text())["operations"][0]["request"]["id"]: {"custody": "kept", "attempt": "attempt"}},
            "paths": paths | {"input": str(payload), "bound_inputs": str(bindings)},
            "bound_inputs_sha256": sha256(bindings.read_bytes()).hexdigest(),
        }))
        with os.fdopen(report, "rb") as reports:
            reports.readline()
            status = json.loads(reports.readline())["status"]
        control.shutdown(socket.SHUT_RDWR)
        assert worker.wait(timeout=HANG_SECONDS) == 0
    result = read_worker_result(Path(paths["event_log"]))
    assert (status, result["outcome"]) == (0, "succeeded"), result
