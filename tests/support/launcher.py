"""Launcher stand-ins for an application served without Studio's development launcher."""

from pathlib import Path

from feedbax.web.launcher import Chosen, Done, Opened, OpenedFolders, Refused


class OpenedInPlace:
    """A launcher that opened ``folders`` and shows no folder dialog."""

    def __init__(self, *folders: Path) -> None:
        self.opened = set(folders)

    def folders(self) -> OpenedFolders:
        return OpenedFolders(folders=sorted(self.opened), dialog=False)

    def choose(self) -> Chosen | Refused:
        return Refused(reason="No folder dialog.")

    def add(self, folder: Path, *, listed: bool) -> Opened | Refused:
        if listed:
            self.opened.add(folder)
        return Opened(location=f"http://testserver/?project={folder.name}")

    def remove(self, folder: Path) -> Done:
        self.opened.discard(folder)
        return Done()
