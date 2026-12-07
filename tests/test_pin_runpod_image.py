import httpx
import pytest

from feedbax.desktop import venue_release
from scripts.pin_runpod_image import PIN_FILE, resolve, write_pin

INDEX = "sha256:" + "1" * 64
AMD64 = "sha256:" + "2" * 64
CONFIG = "sha256:" + "3" * 64


def _registry(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if request.url.host == "auth.docker.io":
        return httpx.Response(200, json={"token": "anonymous"})
    assert request.headers["Authorization"] == "Bearer anonymous"
    if path == "/v2/runpod/pytorch/manifests/1.1.0-cu1290":
        return httpx.Response(200, headers={"Docker-Content-Digest": INDEX}, json={"manifests": [
            {"digest": "sha256:" + "4" * 64, "platform": {"architecture": "unknown", "os": "unknown"}},
            {"digest": AMD64, "platform": {"architecture": "amd64", "os": "linux"}},
        ]})
    if path == f"/v2/runpod/pytorch/manifests/{AMD64}":
        return httpx.Response(200, json={"config": {"digest": CONFIG}})
    if path == f"/v2/runpod/pytorch/blobs/{CONFIG}":
        return httpx.Response(200, json={"config": {"Env": ["PATH=/usr/bin", "CUDA_VERSION=12.9.1"]}})
    raise AssertionError(path)


def test_a_tag_pins_its_index_digest_and_the_cuda_version_of_its_linux_image():
    with httpx.Client(transport=httpx.MockTransport(_registry)) as client:
        pin = resolve("runpod/pytorch:1.1.0-cu1290", client)
    assert (pin.image, pin.cuda_version) == (f"runpod/pytorch@{INDEX}", "12.9")
    source = PIN_FILE.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="--min-driver"):
        write_pin(source, pin, None)
    namespace: dict[str, object] = {}
    exec(compile(write_pin(source, pin, 575), str(PIN_FILE), "exec"), namespace)
    platform = namespace["RUNPOD_PLATFORM"]
    assert platform == venue_release.RUNPOD_PLATFORM.model_copy(update={
        "image": pin.image, "cuda_version": "12.9", "min_driver_major": 575,
    })
    with pytest.raises(ValueError, match="official RunPod image"):
        resolve("library/ubuntu:24.04", httpx.Client(transport=httpx.MockTransport(_registry)))
