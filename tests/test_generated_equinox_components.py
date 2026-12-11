import ast

from scripts.generate_eqx_components import OUTPUT, generate_all_components


def test_equinox_wrappers_are_what_the_generator_writes() -> None:
    """A hand edit to the wrappers, or a generator change not regenerated, would be lost or shipped unseen.

    The comparison is of syntax trees, since the generator's output is formatted afterwards.
    """
    written = ast.dump(ast.parse(OUTPUT.read_text(encoding="utf-8")))
    generated = ast.dump(ast.parse(generate_all_components()))
    assert written == generated, "run `uv run scripts/generate_eqx_components.py`"
