from pathlib import Path

from feedbax.home import TRAJECTORIES_VARIABLE, home_directory


def trajectories_dir() -> Path:
    return home_directory(TRAJECTORIES_VARIABLE)
