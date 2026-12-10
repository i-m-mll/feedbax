"""Preloaded by a job worker, makes Analyze hold every dataset input open as it holds one too large to cache."""

from feedbax.host import light_worker

light_worker._MAX_CACHED_DATASET_BYTES = 0
