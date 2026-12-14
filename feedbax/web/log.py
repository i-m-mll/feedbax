"""The log format of Studio's servers: the Service and every backend."""

from __future__ import annotations


def log_config() -> dict:
    """uvicorn's logging, with each line stamped with its time and process."""
    from uvicorn.config import LOGGING_CONFIG

    formatters = {
        name: formatter | {"fmt": "%(asctime)s %(process)d " + formatter["fmt"]}
        for name, formatter in LOGGING_CONFIG["formatters"].items()
    }
    # Feedbax's own loggers write their warnings and errors to the same log; the package's NullHandler would otherwise
    # drop them.
    loggers = LOGGING_CONFIG["loggers"] | {"feedbax": {"handlers": ["default"], "level": "WARNING", "propagate": False}}
    return LOGGING_CONFIG | {"formatters": formatters, "loggers": loggers}
