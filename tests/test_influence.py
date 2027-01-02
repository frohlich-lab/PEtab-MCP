"""What :mod:`petab_mcp.influence` works its networks out with; what these say of chains of rows
is tested in ``test_chains.py``."""

from __future__ import annotations

from itertools import combinations, product
from math import lcm

import numpy as np
import pytest
import sympy

from petab_mcp import influence as I


def _nets(sizes=((0, 3), (1, 3), (2, 5), (3, 5), (4, 6)), each: int = 12):
    """Small nets of whole numbers, about half of them zero, some a line of another over."""
    rng = np.random.default_rng(1)
    for (lines, columns), _ in product(sizes, range(each)):
        net = rng.integers(-2, 3, (lines, columns)) * (rng.random((lines, columns)) < 0.6)
        yield np.vstack([net, net[:1] * 2]).astype(float)


def _by_hand(net: np.ndarray) -> set[tuple[int, ...]]:
    """The ways to add up columns of ``net`` to nothing that no fewer columns do: of each set of
    them that only one combination of does, that one, where none of it is negative."""
    out = set()
    for n in range(1, net.shape[1] + 1):
        for on in combinations(range(net.shape[1]), n):
            null = sympy.Matrix(net[:, on].astype(int)).nullspace()
            if len(null) == 1 and all(v * null[0][0] > 0 for v in null[0]):
                way = np.zeros(net.shape[1], int)
                way[[*on]] = [int(abs(v)) for v in null[0] * lcm(*(int(v.q) for v in null[0]))]
                out.add(tuple(map(int, way // np.gcd.reduce(way))))
    return out


def test_what_is_kept_is_all_of_the_least_ways():
    for net in _nets():
        ways = I._kept(net)
        assert not (net @ ways.T).any() and (ways >= 0).all() and ways.any(1).all()
        assert not any((a[b > 0] > 0).all() for a, b in product(ways, ways) if a is not b
                       and (a != b).any())
        assert len(ways) == len({*map(tuple, ways.tolist())})
        assert {*map(tuple, ways.tolist())} == _by_hand(net)


def test_any_way_is_a_sum_of_the_least():
    """Taking the most there is of one after the other leaves nothing."""
    for net in _nets(((2, 5), (3, 5)), 6):
        ways = I._kept(net)
        for x in product(range(3), repeat=net.shape[1]):
            if (net @ x).any():
                continue
            left = [sympy.Integer(v) for v in x]
            while any(left):
                way = next(w for w in ways if all(v > 0 for v, n in zip(left, w) if n))
                most = min(v / int(n) for v, n in zip(left, way) if n)
                left = [v - most * int(n) for v, n in zip(left, way)]


def test_what_is_kept_does_not_go_by_order_or_scale():
    rng = np.random.default_rng(2)
    for net in _nets():
        ways = I._kept(net)
        lines, columns = rng.permutation(len(net)), rng.permutation(net.shape[1])
        assert (I._kept(net[lines]) == ways).all()
        assert (I._kept(net / 3) == ways).all()
        assert {*map(tuple, I._kept(net[:, columns]).tolist())} == {
            *map(tuple, ways[:, columns].tolist())}


def _exchanges(n: int) -> np.ndarray:
    """What ``A0 + B0 -> A1 + B1``, ``A1 + B1 -> A2 + B2``, ... change: what each hands on may stay
    with either, so there are ``2 ** (n + 1)`` amounts they keep, and one mode, if closed."""
    net = np.zeros((n, 2 * n + 2))
    for i in range(n):
        net[i, 2 * i:2 * i + 4] = -1, -1, 1, 1
    return net


def test_too_many_ways_are_not_followed():
    assert len(I._kept(_exchanges(5))) == 2 ** 6
    assert I._kept(_exchanges(5), 50) is None
    assert I._kept(_exchanges(40)) is None
    # What flows in and out at its ends keeps none of the 2 ** 40 between, whatever comes first.
    inner = _exchanges(40)[:, 2:-2]
    assert len(I._kept(inner)) == len(I._kept(inner[np.r_[1:39, 0, 39]])) == 0
    closed = np.vstack([net := _exchanges(40), -net.sum(0)])
    assert (I._kept(closed.T) == 1).all()


@pytest.mark.parametrize("shape", [(0, 0), (3, 0), (0, 2), (2, 2)])
def test_of_nothing_every_column_is_kept(shape):
    assert sorted(map(tuple, I._kept(np.zeros(shape)))) == sorted(map(tuple, np.eye(shape[1])))


def test_the_least_sets_are_all_found_and_nothing_known_is_asked():
    rng = np.random.default_rng(3)
    for _ in range(40):
        family = {frozenset(np.nonzero(row)[0].tolist()) for row in rng.random((4, 7)) < 0.4}
        asked: list[tuple[frozenset[int], frozenset[int] | None]] = []

        def able(some):
            assert not any(some <= of if by is None else by <= some for of, by in asked)
            asked.append((some, next((x for x in family if x <= some), None)))
            return asked[-1][1]

        found = I._least(range(7), able)
        assert sorted(map(sorted, found)) == sorted(
            sorted(x) for x in family if not any(y < x for y in family))
