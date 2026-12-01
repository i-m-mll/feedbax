"""Refuse to run tests on any Python version but the one Studio bundles, which `.python-version` names."""

from pathlib import Path
import platform
import sys


def require_bundled_python() -> None:
    bundled = (Path(__file__).resolve().parents[1] / ".python-version").read_text().strip()
    running = platform.python_version()
    if running != bundled:
        sys.exit(
            f"Tests need Python {bundled}, which Studio bundles, not {running}: "
            "run `env -u UV_PYTHON uv sync --locked --dev --all-extras`."
        )


if __name__ == "__main__":
    require_bundled_python()
