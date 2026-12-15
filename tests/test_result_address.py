from feedbax.contracts.result_address import AddressProblem, ElementHolders, ResultAddress, ResultTarget


def _holders(**held: set[str]) -> ElementHolders:
    return ElementHolders(tuple(held), lambda card: frozenset(held[card]))


def _resolve(holders: ElementHolders, text: str, steps: tuple[str, ...]):
    return holders.resolve(ResultAddress.parse(text), steps)


def test_a_step_named_like_its_own_element_is_selected_by_the_bare_name_and_the_element_through_the_step():
    """Caught: a bare name refused as naming a card and an element when the card holds the element itself."""
    holders = _holders(velocity={"velocity", "peak"})
    assert _resolve(holders, "velocity", ("velocity",)) == ResultTarget("velocity")
    assert _resolve(holders, "velocity/velocity", ("velocity",)) == ResultTarget("velocity", "velocity")


def test_a_bare_name_is_refused_while_another_card_holds_an_element_of_that_name():
    """Caught: a bare name chosen as the step when another card's element also has that name."""
    holders = _holders(velocity={"peak"}, other={"velocity"})
    assert isinstance(_resolve(holders, "velocity", ("velocity", "other")), AddressProblem)
    assert _resolve(holders, "other/velocity", ("velocity", "other")) == ResultTarget("other", "velocity")
