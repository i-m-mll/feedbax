"""Progress that an operation's own code reports: `track` wraps a Python loop, and `step` reports from inside a
compiled loop's body."""

from typing import Any

from feedbax.host.progress import stepped, track

REPORTS = 20
"""About how many times one loop reports."""


def step(index: Any, total: int) -> None:
    """Report, from the body of a `scan` or `fori_loop` of `total` iterations, that iteration `index` is done.

    It reports every `total // REPORTS` iterations and at the last, through one host callback with no results. The
    index is not batched under a `vmap`, so a mapped loop reports once per iteration for the whole call.
    """
    import jax

    every = max(total // REPORTS, 1)
    done = index + 1
    jax.lax.cond(
        (done % every == 0) | (done == total), lambda: jax.debug.callback(stepped, done), lambda: None,
    )


__all__ = ["step", "track"]
