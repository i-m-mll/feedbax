import httpx
import pytest

from feedbax.desktop import venue_release
from scripts.pin_runpod_image import PIN_FILE, resolve, write_pin

INDEX = "sha256:" + "1" * 64
AMD64 = "sha256:" + "2" * 64


def _registry(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if request.url.host == "auth.docker.io":
        return httpx.Response(200, json={"token": "anonymous"})
    assert request.headers["Authorization"] == "Bearer anonymous"
    platforms = {
        "/v2/runpod/pytorch/manifests/1.1.0-cu1290": ("amd64", "linux"),
        "/v2/runpod/pytorch/manifests/arm-only": ("arm64", "linux"),
    }
    if path in platforms:
        architecture, system = platforms[path]
        return httpx.Response(200, headers={"Docker-Content-Digest": INDEX}, json={"manifests": [
            {"digest": "sha256:" + "4" * 64, "platform": {"architecture": "unknown", "os": "unknown"}},
            {"digest": AMD64, "platform": {"architecture": architecture, "os": system}},
        ]})
    raise AssertionError(path)


def test_a_tag_pins_its_index_digest_and_leaves_the_platform_minimums_to_the_runtime():
    with httpx.Client(transport=httpx.MockTransport(_registry)) as client:
        pin = resolve("runpod/pytorch:1.1.0-cu1290", client)
        with pytest.raises(ValueError, match="linux/amd64"):
            resolve("runpod/pytorch:arm-only", client)
        with pytest.raises(ValueError, match="official RunPod image"):
            resolve("library/ubuntu:24.04", client)
    assert pin.image == f"runpod/pytorch@{INDEX}"
    namespace: dict[str, object] = {}
    exec(compile(write_pin(PIN_FILE.read_text(encoding="utf-8"), pin), str(PIN_FILE), "exec"), namespace)
    assert namespace["RUNPOD_IMAGE_TAG"] == pin.tag
    assert namespace["RUNPOD_PLATFORM"] == venue_release.RUNPOD_PLATFORM.model_copy(update={"image": pin.image})
