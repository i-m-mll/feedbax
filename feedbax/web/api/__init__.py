"""The backend's routes, and its table of operations."""

from feedbax.web.api import components, help, projects
from feedbax.web.operations import Operations

BACKEND = Operations(components.operations, help.operations, projects.operations)
"""Every operation of a project's backend."""
