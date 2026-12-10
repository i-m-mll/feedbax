from multiprocessing import get_context
from pathlib import Path
import threading

import pytest

from feedbax.contracts.request_identity import encode_request
from feedbax.persistence import store_check
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView, store_request
from feedbax.persistence.store_sync import collect_success
from scripts.proofs.effective_binding_witness import document_product, report_request
from tests.support.hang import HANG_SECONDS


def _published(store: ImmutableArtifactBlobProvider, name: str):
    request = store_request(store, encode_request(report_request(name), {}))
    product = document_product(store, "report", f'{{"kind":"report","id":"{name}"}}'.encode())
    return request, SuccessView(store).publish(request, attempt=name, products={"report": (product,)})


def _collect(source_root: Path, destination_root: Path, name: str) -> None:
    source = ImmutableArtifactBlobProvider(source_root)
    request, published = _published(source, name)
    collect_success(source, ImmutableArtifactBlobProvider(destination_root), published.ref, attempt=name, request_id=request.id)


@pytest.mark.real_process(
    "Two other processes collect into the Store while this one checks it, so the Store lock is taken across processes."
)
def test_writers_land_while_a_check_hashes(tmp_path, monkeypatch):
    destination = ImmutableArtifactBlobProvider(tmp_path / "destination")
    _published(destination, "resident")
    hashing, release = threading.Event(), threading.Event()
    verify = store_check._verify_bytes

    def held(*args):
        hashing.set()
        assert release.wait(HANG_SECONDS)
        return verify(*args)

    monkeypatch.setattr(store_check, "_verify_bytes", held)
    result = []
    check = threading.Thread(target=lambda: result.append(store_check.check_store(destination)))
    check.start()
    writers = []
    try:
        assert hashing.wait(HANG_SECONDS)
        writers = [
            get_context("spawn").Process(target=_collect, args=(tmp_path / name, destination.root, name))
            for name in ("first", "second")
        ]
        for writer in writers:
            writer.start()
        for writer in writers:
            writer.join(HANG_SECONDS)
        assert [writer.exitcode for writer in writers] == [0, 0]
        assert check.is_alive()
    finally:
        release.set()
        check.join(HANG_SECONDS)
        for writer in writers:
            if writer.is_alive():
                writer.kill()
                writer.join(HANG_SECONDS)

    assert result[0].findings == ()
    view = SuccessView(destination)
    assert all(view.attempt_ref(name) is not None for name in ("resident", "first", "second"))
