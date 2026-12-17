"""Builders shared by the tests of project history replay."""



URL = "/api/projects/study"


DECLARATION = ("declaration", "declaration")


def _files(snapshot):
    return {
        DECLARATION: {"address": {"kind": "declaration", "id": "declaration"},
                      "revision": snapshot["declaration"]["revision"]},
        **{(file["address"]["kind"], file["address"]["id"]): file for file in snapshot["file_revisions"]},
    }


def read_file_bytes(client, url, *files):
    response = client.post(f"{url}/op/readProjectFiles", json={"files": files})
    assert response.status_code == 200, response.text
    assert response.headers["Cache-Control"] == "no-store"
    return response.json()["files"]


def replay_body(client, current, desired, *addresses, url=URL):
    current_files, desired_files = _files(current), _files(desired)
    requested = [desired_files[key] for key in addresses if key in desired_files]
    revisions = read_file_bytes(client, url, *requested) if requested else []
    targets = {(file["address"]["kind"], file["address"]["id"]): file["data"] for file in revisions}
    return {
        "revision": current["revision"],
        "files": [
            {
                "address": {"kind": kind, "id": name},
                "before": current_files.get((kind, name), {}).get("revision"),
                "after": targets.get((kind, name)),
            }
            for kind, name in addresses
        ],
    }
