"""The directories of a Studio home, which the process names in its environment.

`feedbax.desktop.release.AppPaths.configure_studio` binds them; only the installed service binds the owner's home.
Nothing here falls back to a default home.
"""

import os
from pathlib import Path


WEB_DATA_VARIABLE = "FEEDBAX_WEB_DATA"
TRAJECTORIES_VARIABLE = "FEEDBAX_TRAJECTORIES_DIR"
HOST_ROOT_VARIABLE = "FEEDBAX_HOST_ROOT"
HOME_VARIABLE = "FEEDBAX_HOME"
"""The Studio home a command addresses when it is given no ``--home``; only ``addressed_home`` reads it."""
CACHE_VARIABLE = "FEEDBAX_CACHE"
"""Studio's cache folder: what Studio keeps for later processes that only the same code reads, and whose deletion
changes nothing but time (compile work in ``compiled``, receipt summaries in ``receipts``). A process that names none
keeps none."""
KEPT_PROJECT_IDS_VARIABLE = "FEEDBAX_KEPT_PROJECT_IDS"
"""The home's file of project ids kept for a folder's path and inode; a process that names none derives every id."""


def home_directory(variable: str) -> Path:
    """The directory `variable` names, refusing a process that named no Studio home."""
    value = os.environ.get(variable)
    if not value:
        raise RuntimeError(
            f"{variable} is not set: this process has no Studio home. Bind one with "
            "AppPaths.resolve(instance_root=...).configure_studio(), or set the variable."
        )
    return Path(value).expanduser()


def studio_data_root() -> Path:
    return home_directory(WEB_DATA_VARIABLE)
