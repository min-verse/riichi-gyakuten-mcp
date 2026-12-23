import random

import pytest
from mahjong.shanten import Shanten

from hand import (Future, INDICATOR_FOR, discards, distance, draws, example, name, next_tile,
                  parse, plan, routes, show)
from server import plan_hand

ANY = ((),) * 4
S4 = dict(scores=[33000, 25000, 22000, 20000], me=1, rival=0, dealer=3)
HAND = "123m779p1z2z3z368s7z"


def deal(rng, n):
    c = [0] * 34
    for t in rng.sample([t for t in range(34) for _ in range(4)], n):
        c[t] += 1
    return c


def test_distance_matches_independent_library():
    rng, lib = random.Random(7), Shanten()
    for i in range(600):
        c = deal(rng, 13 + i % 2)
        assert distance(c, [4] * 34, ANY) - 1 == lib.calculate_shanten_for_regular_hand(c), show(c)
        assert distance(c, [4] * 34, "pairs") - 1 == lib.calculate_shanten_for_chiitoitsu_hand(c)
        assert distance(c, [4] * 34, "orphans") - 1 == lib.calculate_shanten_for_kokushi_hand(c)


def test_draws_match_independent_library():
    rng, lib = random.Random(8), Shanten()
    for _ in range(60):
        c = deal(rng, 13)
        now, want = lib.calculate_shanten_for_regular_hand(c), {}
        for t in range(34):
            if c[t] < 4:
                c[t] += 1
                if lib.calculate_shanten_for_regular_hand(c) < now:
                    want[t] = 5 - c[t]
                c[t] -= 1
        assert draws(c, [4] * 34, ANY) == want


def test_every_route_is_worth_what_it_guarantees():
    """The library must score each route's example at or above our promise."""
    rng, checked = random.Random(9), set()
    for _ in range(12):
        c = deal(rng, 13)
        d = rng.randrange(34)
        if c[INDICATOR_FOR[d]] == 4:
            continue
        avail = [4 - (t == INDICATOR_FOR[d]) for t in range(34)]
        for label, route, han, pinfu in routes([4, 5, 6, 1, 2], [d]):
            if distance(c, avail, route) > 13:
                continue
            ex = example(c, avail, route, [d], set(), [INDICATOR_FOR[d]], 1, 2, True,
                         pinfu=bool(pinfu))
            if ex is None or pinfu and "Pinfu" not in ex["yaku"]:
                continue            # nearest example had no two-sided wait
            worth = ex["worth_by_ron"]
            assert worth == "yakuman" or int(worth.split()[0]) >= han + 1, (label, ex)
            checked.add(label.split(" + ")[0])
    assert len(checked) > 40


def test_simulation_agrees_with_distance():
    c, avail = parse(HAND)[0], [4] * 34
    f = Future(c, avail, 9, samples=60)
    for label, route, *_ in routes([4, 5, 6, 1, 2], [])[:60]:
        hit = f.reached(route)
        for i in range(60):
            assert hit[i] == (distance([int(x) for x in f.s[i]], avail, route) == 0), label


def test_dora_and_indicator():
    assert [name(next_tile(t)) for t in (8, 30, 33)] == ["1m", "1z", "5z"]
    assert plan_hand(HAND, dora="2p", **S4) == plan_hand(HAND, dora_indicator="1p", **S4)


def test_cut_list_and_goal():
    r = plan_hand(HAND, dora="2p", **S4)
    assert r["seat_wind"] == "West" and r["first_to_let_go"][0]["tile"] == "1z"
    assert all(any(x["passes_rival"].values()) for x in r["routes"])


def test_obvious_tenpai_cut():
    r = plan_hand("234m567p23478s55p1z")         # 6s/9s wait after cutting East
    assert r["best_cuts"][0]["tile"] == "1z"
    top = r["fastest_finish_any_value"]["cuts"][0]
    assert (top["cut"], top["draws"], top["tiles_that_help"]) == ("1z", "6s 9s", 8)


def test_complete_hand():
    assert plan_hand("234m567p234678s55p")["already_complete"]


@pytest.mark.parametrize("bad", ["123m", "123m779p1z2z3z368s8z", "11111m22233344p", "hello"])
def test_bad_hands(bad):
    with pytest.raises(ValueError):
        plan_hand(bad)
