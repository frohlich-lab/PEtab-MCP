"""The pattern overlap matcher and the rule influence read off it (:mod:`petab_mcp.overlap`)."""

from __future__ import annotations

import pysb
import pytest

from petab_mcp.overlap import actions, carry, drives, glue, molecules, partners, reaches, tokens

_U_P = ["u", "p"]
M = pysb.Monomer("M", ["S1", "S5", "loc", "k"], {"S1": _U_P, "S5": _U_P,
                                                 "loc": ["cytoplasm", "nucleus"]}, _export=False)
K = pysb.Monomer("K", ["m", "x"], _export=False)
X = pysb.Monomer("X", ["k", "S1"], {"S1": _U_P}, _export=False)
A = pysb.Monomer("A", [], _export=False)
k = pysb.Parameter("k", 1.0, _export=False)


def _cp(pattern) -> list:
    return molecules(pysb.as_complex_pattern(pattern))


def _way(name: str, rule) -> object:
    return actions(pysb.Rule(name, rule, k, _export=False))[0]


@pytest.mark.parametrize(
    "a, b, anchor, glued",
    [
        (M(S1="p"), M(), (0, 0), {0: 0}),  # neither holds the other's sites; one molecule both
        (M(S1="u"), M(S1=("p", pysb.WILD)), (0, 0), None),
        (M(S1="p"), M(S1=("p", pysb.WILD)), (0, 0), {0: 0}),  # a state alone is free
        (X(k=1) % K(x=1), K(x=pysb.ANY), (1, 0), {1: 0}),
        (K(x=None), K(x=pysb.ANY), (0, 0), None),
        # Bonds both state join their partners: X's state refutes the glueing at K.
        (K(x=1) % X(k=1, S1="p"), X(k=1, S1="u") % K(x=1), (0, 1), None),
        (K(x=1) % X(k=1, S1="p"), X(k=1) % K(x=1), (0, 1), {0: 1, 1: 0}),
        (M(loc="nucleus", S5="p"), M(loc="cytoplasm"), (0, 0), None),
    ],
)
def test_glue_identifies_molecules_one_complex_could_match_as_both(a, b, anchor, glued):
    assert glue(_cp(a), _cp(b), *anchor) == glued


def test_a_dissociation_undoes_its_binding_whatever_else_the_binding_reads():
    bind = _way("bind", K(x=None) + X(k=None, S1=("p", pysb.WILD)) >> K(x=1) % X(k=1, S1=(
        "p", pysb.WILD)))
    apart = _way("apart", K(x=1) % X(k=1) >> K(x=None) + X(k=None))
    assert apart.undoes(bind) and not bind.undoes(bind)


def test_a_way_drives_another_only_through_a_site_the_other_reads_and_leaves():
    kinase = _way("kinase", K() + M(S1="u") >> K() + M(S1="p"))
    phosphatase = _way("phosphatase", A() + M(S1="p") >> A() + M(S1="u"))
    reader = _way("reader", M(S1=("p", pysb.WILD)) + X(S1="u") >> M(S1=("p", pysb.WILD)) + X(
        S1="p"))
    made = [t for t in tokens(kinase) if t.sign == 1]
    taken = [t for t in tokens(phosphatase) if t.sign == -1]
    assert any(drives(t, reader) for t in made)
    assert any(drives(t, reader) for t in taken)  # it takes away what the reader takes
    assert not any(drives(t, phosphatase) for t in made)  # it puts back, entered by its own site


def test_a_way_taking_a_token_unread_carries_its_marks_to_a_later_reader():
    prime = _way("prime", A() + M(S5="u", loc="cytoplasm") >> A() + M(S5="p", loc="cytoplasm"))
    move = _way("move", M(loc="cytoplasm") >> M(loc="nucleus"))
    reader = _way("reader", K() + M(S5=("p", pysb.WILD), loc="nucleus", S1="u") >> K() + M(
        S5=("p", pysb.WILD), loc="nucleus", S1="p"))
    made = [t for t in tokens(prime) if t.sign == 1]
    assert not any(drives(t, reader) for t in made)  # made in the cytoplasm
    assert not any(drives(t, move) for t in made)
    moved = [c for t in made for c in carry(t, move)]
    assert moved and all(dict(c.complex[0][2])["loc"][0] == "nucleus" for c in moved)
    assert any(drives(t, reader) for t in moved)


def test_a_molecule_made_new_reaches_but_drives_no_way_taking_it_away_again():
    made = [t for t in tokens(_way("make", A() >> A() + M(S1="u"))) if t.sign == 1]
    degraded = _way("degrade", M() >> None)
    phosphorylated = _way("degrade_p", M(S1="p") >> None)
    assert any(reaches(t, degraded) for t in made) and not any(drives(t, degraded) for t in made)
    assert not any(reaches(t, phosphorylated) for t in made)  # made unphosphorylated
    assert any(drives(t, _way("kinase", K() + M(S1="u") >> K() + M(S1="p"))) for t in made)


def test_partners_are_the_bonds_the_patterns_state():
    model = pysb.Model(_export=False)
    for component in (K, X, k):
        model.add_component(component)
    # Named after each other where no rule bonds them, as where a seed holds the complex.
    assert partners(model) == {("K", "x"): {("X", "k")}, ("X", "k"): {("K", "x")}}
    Y = pysb.Monomer("Y", ["b"], _export=False)
    model.add_component(Y)
    model.add_component(pysb.Rule("bind", K(x=None) + Y(b=None) >> K(x=1) % Y(b=1), k,
                                  _export=False))
    assert partners(model) == {("K", "x"): {("Y", "b")}, ("Y", "b"): {("K", "x")},
                               ("X", "k"): {("K", "x")}}


def test_a_complex_given_back_changed_is_not_undone():
    """`E + S -> ES`, then `ES -> E + S{pS1}`: the second is a step on, not the first's way back."""
    S, ES = X, A
    bind = _way("bind", K(x=None) + S(k=None) >> ES())
    back = _way("back", ES() >> K(m=None, x=None) + S(k=None, S1="u"))
    on = _way("on", ES() >> K(m=None, x=None) + S(k=None, S1="p"))
    assert back.undoes(bind) and not on.undoes(bind)
    made = [t for t in tokens(bind) if t.sign == 1]
    assert any(drives(t, on) for t in made) and not any(drives(t, back) for t in made)


def test_a_way_leaves_no_less_of_what_drives_it():
    degrade = _way("degrade", M() >> None)
    assert tokens(degrade) and not tokens(degrade, frozenset({(0, 0)}))


def test_a_molecule_taken_away_drives_a_way_taking_it_otherwise_not_one_taking_it_alike():
    taken = [t for t in tokens(_way("degrade", M() >> None)) if t.sign == -1]
    assert any(drives(t, _way("convert", M() >> A())) for t in taken)  # competing for M
    assert not any(drives(t, _way("degrade_too", M() >> None)) for t in taken)
