"""Standard-library host for durable local jobs."""

from feedbax.host.client import HostClient, owned_host, require_matching_host
from feedbax.host.protocol import Edge, EventPage, HostDefect, Job, Launch
from feedbax.host.records import Admission, AdmissionItem

__all__ = [
    "Admission",
    "AdmissionItem",
    "Edge",
    "EventPage",
    "HostClient",
    "HostDefect",
    "Job",
    "Launch",
    "owned_host",
    "require_matching_host",
]
