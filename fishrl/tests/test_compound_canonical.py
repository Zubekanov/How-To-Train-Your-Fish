"""Compound decisions whose result is a set offer exactly one sequence of picks per
distinct result: every result is reachable, none twice, and no build dead-ends.
Checked by enumerating every path of small cases against a stub engine."""
from __future__ import annotations

import collections
import copy
import itertools
import types

import numpy as np
import pytest

import fishrl.spaces.compound as C
from fishrl.spaces import action_space as A


@pytest.fixture
def calls(monkeypatch):
    seen: dict = {}

    class Engine:
        def __getattr__(self, name):
            def f(g, player, *args, **kw):
                seen["args"] = args
                return True
            return f
    monkeypatch.setattr(C, "E", Engine())
    return seen


def _builder(ptype, items, keys, count=0, attackers=None, akeys=None):
    b = C.CompoundBuilder.__new__(C.CompoundBuilder)
    b.player, b.ptype, b.allow_shuffle, b.count = "p1", ptype, False, count
    b.items, b.keys = list(items), list(keys)
    b.seq = C._grouped(b.keys, len(b.items))
    b.pos = {i: p for p, i in enumerate(b.seq)}
    b.rank = C._ranks(b.keys, b.seq)
    if attackers is not None:
        b.attackers, b.attacker_keys = list(attackers), list(akeys)
        b.aseq = C._grouped(b.attacker_keys, len(b.attackers))
        b.apos = {j: p for p, j in enumerate(b.aseq)}
    b.top, b.bottom, b.order, b.pile2, b.attacking = [], [], [], [], []
    b.assigned, b.used_blockers, b.blocks, b.sel_attacker = set(), set(), {}, None
    return b


def _outcomes(b, canon, calls, depth=0) -> collections.Counter:
    """Paths per finished outcome; a mask with no legal action counts under None."""
    out: collections.Counter = collections.Counter()
    legal = np.flatnonzero(b.mask())
    if len(legal) == 0:
        out[None] += 1
        return out
    assert depth < 40
    for a in legal:
        nb = copy.deepcopy(b)
        g = types.SimpleNamespace(pending=types.SimpleNamespace(context={}))
        if nb.feed(g, int(a)):
            out[canon(calls["args"])] += 1
        else:
            out += _outcomes(nb, canon, calls, depth + 1)
    return out


def _check(b, canon, expected, calls):
    got = _outcomes(b, canon, calls)
    assert None not in got, "a build dead-ended"
    assert set(got) == expected
    assert {o: c for o, c in got.items() if c > 1} == {}


@pytest.mark.parametrize("keys,count", [("ABA", 1), ("ABA", 2), ("ABACB", 2), ("ABACB", 3),
                                        ("AABB", 2), ("BAABA", 4)])
def test_discard_builds_each_set_once(calls, keys, count):
    items = [f"c{i}" for i in range(len(keys))]
    k = dict(zip(items, keys))
    expected = {tuple(sorted(c)) for c in itertools.combinations(keys, count)}
    _check(_builder("discard", items, keys, count=count),
           lambda args: tuple(sorted(k[x] for x in args[0])), expected, calls)


@pytest.mark.parametrize("keys", ["DXD", "DDX", "DXDX", "XDDXD"])
def test_attackers_build_each_set_once(calls, keys):
    items = [f"a{i}" for i in range(len(keys))]
    k = dict(zip(items, keys))
    expected = {tuple(sorted(c)) for r in range(len(keys) + 1)
                for c in itertools.combinations(keys, r)}
    _check(_builder("declare_attackers", items, keys),
           lambda args: tuple(sorted(k[x] for x in args[0])), expected, calls)


@pytest.mark.parametrize("keys", ["ABACB", "AAABB", "ABCDE", "AAAAA", "AABBC", "BAAAB"])
def test_fof_split_builds_each_split_once(calls, keys):
    items = [f"f{i}" for i in range(len(keys))]
    k = dict(zip(items, keys))

    def canon(args):
        p1, p2 = args
        return tuple(sorted([tuple(sorted(k[x] for x in p1)), tuple(sorted(k[x] for x in p2))]))
    expected = set()
    for bits in range(2 ** len(keys)):
        piles = ([], [])
        for i, c in enumerate(keys):
            piles[bits >> i & 1].append(c)
        expected.add(tuple(sorted(tuple(sorted(p)) for p in piles)))
    _check(_builder("fof_split", items, keys), canon, expected, calls)


@pytest.mark.parametrize("akeys,bkeys", [("DD", "FF"), ("DD", "FG"), ("DXD", "FG"),
                                         ("DD", "FGF"), ("DD", "FFF"), ("DDD", "FGH"),
                                         ("DXD", "FFG"), ("DDD", "FFGG")])
def test_blockers_build_each_assignment_once(calls, akeys, bkeys):
    """A block is which attackers of each kind are blocked by which blockers, in the
    order the blockers were assigned to each attacker."""
    atks = [f"x{i}" for i in range(len(akeys))]
    blks = [f"b{i}" for i in range(len(bkeys))]
    ak, bk = dict(zip(atks, akeys)), dict(zip(blks, bkeys))

    def canon(args):
        return tuple(sorted((ak[a], tuple(bk[x] for x in bl))
                            for a, bl in args[0].items() if bl))
    expected = set()
    for assign in itertools.product([None, *range(len(atks))], repeat=len(blks)):
        groups = collections.defaultdict(list)
        for bi, ai in enumerate(assign):
            if ai is not None:
                groups[atks[ai]].append(blks[bi])
        for perms in itertools.product(*[list(itertools.permutations(v))
                                         for v in groups.values()]):
            expected.add(tuple(sorted((ak[a], tuple(bk[x] for x in p))
                                      for a, p in zip(groups, perms))))
    _check(_builder("declare_blockers", blks, bkeys, attackers=atks, akeys=akeys),
           canon, expected, calls)


def test_action_ids_stay_in_the_compound_blocks():
    b = _builder("discard", ["c0", "c1", "c2"], "ABA", count=2)
    assert [A.decode(int(a)) for a in np.flatnonzero(b.mask())] == [("PICK_A", 0)]
