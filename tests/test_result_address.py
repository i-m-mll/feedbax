from feedbax.contracts.result_address import ElementHolders, ResultAddress, ResultTarget


def _holders(**held: set[str]) -> ElementHolders:
    return ElementHolders(tuple(held), lambda card: frozenset(held[card]))


def _resolve(holders: ElementHolders, text: str, steps: tuple[str, ...]):
    return holders.resolve(ResultAddress.parse(text), steps)


def test_a_step_named_like_its_own_element_is_selected_by_the_bare_name_and_the_element_through_the_step():
    """Caught: a bare name refused as naming a card and an element when the card holds the element itself."""
    holders = _holders(velocity={"velocity", "peak"})
    assert _resolve(holders, "velocity", ("velocity",)) == ResultTarget("velocity")
    assert _resolve(holders, "velocity/velocity", ("velocity",)) == ResultTarget("velocity", "velocity")


def test_a_bare_name_is_the_step_while_another_card_holds_an_element_of_that_name():
    """Caught: a step refused, or the other card's element chosen, when the bare name is given."""
    holders = _holders(velocity={"peak"}, other={"velocity"})
    assert _resolve(holders, "velocity", ("velocity", "other")) == ResultTarget("velocity")
    assert _resolve(holders, "other/velocity", ("velocity", "other")) == ResultTarget("other", "velocity")


def test_an_interior_element_is_reached_by_its_composite_or_through_a_step_of_the_same_name():
    """Caught: ``first/summarize`` read as card ``first``, so an element inside a composite had no address; or a step
    named ``first`` losing its own element to the composite."""
    holders = _holders(velocity={"first", "profile"})
    interior = ResultTarget("velocity", "first/summarize")
    assert _resolve(holders, "first/summarize", ("velocity",)) == interior
    assert _resolve(holders, "velocity/first/summarize", ("velocity",)) == interior
    holders = _holders(velocity={"first"}, first={"summarize"})
    assert _resolve(holders, "first/summarize", ("velocity", "first")) == ResultTarget("first", "summarize")
    assert _resolve(holders, "velocity/first/summarize", ("velocity", "first")) == interior


def test_a_qualifier_that_names_no_step_and_no_held_key_is_an_old_card_name():
    """Caught: a renamed card's address, ``old/element``, read as an element path headed by ``old`` and refused."""
    holders = _holders(summary={"profile"})
    assert _resolve(holders, "analyze/profile", ("summary",)) == ResultTarget("summary", "profile")
