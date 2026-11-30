"""Feedbax's help catalogue against the declarations it describes."""

from feedbax.application.composition import load_application
from feedbax.help import catalogue_status


def test_every_feedbax_help_entry_names_a_loaded_declaration_port_or_parameter():
    _, stale = catalogue_status(load_application().bundle)["feedbax"]
    assert stale == []
