import os

from feedbax.host import cache


def test_a_write_past_the_cap_removes_the_least_recently_used_entries_a_writer_does_not_hold(tmp_path):
    folder = tmp_path / "cache"
    kind = cache.Kind(cap=1400, depth=2)

    def entry(name: str, used: int, file: str = "data") -> None:
        (folder / "project" / name).mkdir(parents=True)
        (folder / "project" / name / file).write_bytes(b"x" * 400)
        os.utime(folder / "project" / name, (used, used))

    entry("writing", 1, f"data.{os.getpid()}.0a.tmp")
    entry("read", 2)
    entry("unread", 3)
    entry("later", 4)
    cache.touch(folder / "project" / "read")

    (folder / "project" / "new").mkdir()
    cache.Cache(folder, kind).write(folder / "project" / "new" / "data", b"x" * 400)

    left = {path.name for path in (folder / "project").iterdir()}
    assert {"writing", "read", "new"} <= left
    assert "unread" not in left
    assert cache.size(folder) <= kind.cap
