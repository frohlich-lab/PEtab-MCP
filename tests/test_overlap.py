"""The pattern matcher (:mod:`petab_mcp.overlap`)."""

from __future__ import annotations

import pysb
import pytest

from petab_mcp.overlap import glue, holds, molecules, partners

_U_P = ["u", "p"]
M = pysb.Monomer("M", ["S1", "S5", "loc", "k"], {"S1": _U_P, "S5": _U_P,
                                                 "loc": ["cytoplasm", "nucleus"]}, _export=False)
K = pysb.Monomer("K", ["m", "x"], _export=False)
X = pysb.Monomer("X", ["k", "S1"], {"S1": _U_P}, _export=False)
D = pysb.Monomer("D", ["d", "S1"], {"S1": _U_P}, _export=False)
k = pysb.Parameter("k", 1.0, _export=False)


def _cp(pattern) -> list:
    return molecules(pysb.as_complex_pattern(pattern))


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


@pytest.mark.parametrize("species, pattern, times", [
    (M(S1="p", S5="u", loc="nucleus", k=None), M(S1=("p", pysb.WILD)), 1),
    (M(S1="p", S5="u", loc="nucleus", k=None), M(S1="p", S5=("p", pysb.WILD)), 0),
    (D(d=1, S1="p") % D(d=1, S1="p"), D(S1=("p", pysb.WILD)), 2),  # a dimer acts as each
    (D(d=1, S1="p") % D(d=1, S1="u"), D(S1=("p", pysb.WILD)), 1),
    (D(d=1, S1="p") % D(d=1, S1="u"), D(d=1) % D(d=1), 2),
    (D(d=None, S1="p"), D(d=pysb.ANY), 0),
])
def test_a_species_holds_a_pattern_once_for_each_molecule_that_may_be_it(species, pattern, times):
    assert holds(_cp(species), _cp(pattern)) == times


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
