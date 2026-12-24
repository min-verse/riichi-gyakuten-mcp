import random

import pytest
from mahjong.shanten import Shanten

from hand import (Future, INDICATOR_FOR, discards, distance, draws, example, name, next_tile,
                  lock, open_han, parse, parse_melds, plan,
                  routes, score, show)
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


@pytest.mark.parametrize("text, melds, reds", [
    ("", [], set()),
    ("777z 234s", [("pon", 33), ("chi", 19)], set()),
    ("312m", [("chi", 0)], set()),                  # digit order doesn't matter
    ("406p", [("chi", 12)], {1}),                   # red five
    ("111m 222m 333m 444m", [("pon", 0), ("pon", 1), ("pon", 2), ("pon", 3)], set()),
])
def test_parse_melds(text, melds, reds):
    assert parse_melds(text) == (melds, reds)


@pytest.mark.parametrize("bad, why", [
    ("135m", "neither a pon"),
    ("123z", "neither a pon"),                      # honors can't run
    ("891m", "neither a pon"),                      # runs don't wrap
    ("77z", "can't read meld"),
    ("123m456p", "can't read meld"),
    ("123m 1234p", "has 4 tiles"),
    ("7777z", "kan"),
    ("111m 222m 333m 444m 555m", "at most 4"),
    ("000m", "one red five"),
    ("406p 055p", "one red five"),
])
def test_bad_melds(bad, why):
    with pytest.raises(ValueError, match=why):
        parse_melds(bad)


@pytest.mark.parametrize("hand, melds, why", [
    ("234m567p2348s", "", "tiles in hand"),                 # 10 tiles, nothing called
    ("234m567p23488s", "777z 234s", "tiles in hand"),       # 11 tiles, two melds
    ("777z567p2348s", "777z", "more than four"),
    ("0p23m567s2348s", "406p", "one red five"),
])
def test_melds_that_clash_with_the_hand(hand, melds, why):
    with pytest.raises(ValueError, match=why):
        plan_hand(hand, melds=melds)


def test_locked_distance_matches_independent_library():
    """The library reads a short hand as one whose other sets are already called."""
    rng, lib = random.Random(10), Shanten()
    for i in range(400):
        k = 1 + i % 3
        sets = [("pon", t) for t in rng.sample(range(34), k)] if i % 2 else \
               [("chi", rng.randrange(3) * 9 + rng.randrange(7)) for _ in range(k)]
        called = [0] * 34
        for kind, first in sets:
            for t in ((first,) * 3 if kind == "pon" else (first, first + 1, first + 2)):
                called[t] += 1
        if max(called) > 4:
            continue
        rest = [t for t in range(34) for _ in range(4 - called[t])]
        hand = [0] * 34
        for t in rng.sample(rest, 13 + i % 4 // 2 - 3 * k):
            hand[t] += 1
        have = [h + c for h, c in zip(hand, called)]
        got = distance(have, [4] * 34, lock(ANY, sets))
        assert got - 1 == lib.calculate_shanten_for_regular_hand(hand), (show(hand), sets)


@pytest.mark.parametrize("hand, melds", [
    ("234m567p2348s", "777z"), ("234m567p23489s", "777z"), ("567p23488s11z", "234m"),
    ("22345s1z9m", "123m 123m"), ("1z9m", "111p 222p 333p 444p"),
])
def test_called_tiles_are_never_cut(hand, melds):
    r = plan_hand(hand, melds=melds)
    concealed = parse(hand)[0]
    cuts = [c["tile"] for c in r.get("best_cuts", r.get("first_to_let_go"))]
    fastest = r["fastest_finish_any_value"].get("cuts", [])
    cuts += [c["cut"] for x in [{"cuts": fastest}, *r["routes"]] for c in x.get("cuts", [])]
    assert cuts and all(concealed[parse(t)[0].index(1)] for t in cuts), cuts


def test_melds_rule_out_routes():
    sets = parse_melds("777z")[0]
    have, avail = parse("234m567p2348s777z")[0], [4] * 34
    left = {label for label, route, *_ in routes([4, 5, 6, 1], [])
            if (r := lock(route, sets)) and distance(have, avail, r) < 99}
    assert "yakuhai Red" in left
    assert not left & {"tanyao", "pinfu", "chiitoitsu", "kokushi musou", "junchan"}


def test_example_finish_keeps_the_called_set():
    r = plan_hand("234m567p2348s", melds="777z")
    assert r["melds"] == ["777z"] and r["routes"]
    for route in r["routes"]:
        assert parse(route["example_finish"]["tiles"])[0][33] == 3, route


# South round, West seat, not the dealer. Expected values are from the build plan's table.
@pytest.mark.parametrize("hand, melds, tsumo, win, dora, expected", [
    ("234m567p234s88s777z", "", False, "4s", "", (1, 40)),
    ("234m567p234s88s777z", "777z", False, "4s", "", (1, 30)),
    ("234m567p234s666s88s", "567p", False, "4s", "", (1, 30)),
    ("234m567p234s666s88s", "567p", True, "4s", "", (1, 30)),
    ("234m234p234s678s55p", "", False, "8s", "", (4, 30)),
    ("234m234p234s678s55p", "234m", False, "8s", "", (2, 30)),
    ("123s456s99s111s444z", "", False, "6s", "", (3, 50)),
    ("123s456s99s111s444z", "444z", False, "6s", "", (2, 40)),
])
def test_scores(hand, melds, tsumo, win, dora, expected):
    indicators = [parse(dora)[0].index(1)] if dora else []
    got = score(parse(hand)[0], parse(win)[0].index(1), tsumo, set(), indicators, 1, 2,
                False, parse_melds(melds)[0])
    assert (got and (got["han"], got["fu"])) == expected, got


def test_dora_alone_cannot_win_open():
    have, sets = parse("123m222p77p678s999s")[0], parse_melds("678s")[0]
    concealed = parse("123m222p77p999s")[0]
    for win in (t for t in range(34) if concealed[t]):      # any tile I could ron on
        assert score(have, win, False, set(), [9], 1, 2, False, sets) is None, win


def test_every_open_route_is_worth_what_it_guarantees():
    rng, checked = random.Random(11), set()
    for i in range(40):
        kind, first = ("pon", rng.randrange(34)) if i % 2 else \
                      ("chi", rng.randrange(3) * 9 + rng.randrange(7))
        sets = [(kind, first)]
        have = [0] * 34
        for t in ((first,) * 3 if kind == "pon" else (first, first + 1, first + 2)):
            have[t] += 1
        for t in rng.sample([t for t in range(34) for _ in range(4 - have[t])], 10):
            have[t] += 1
        d = rng.randrange(34)
        if have[INDICATOR_FOR[d]] == 4:
            continue
        avail = [4 - (t == INDICATOR_FOR[d]) for t in range(34)]
        for label, route, han, pinfu in routes([4, 5, 6, 1, 2], [d]):
            han, route = open_han(label, han, pinfu), lock(route, sets)
            if han is None or route is None or distance(have, avail, route) > 13:
                continue
            ex = example(have, avail, route, [d], set(), [INDICATOR_FOR[d]], 1, 2, False,
                         sets, called=[3 * (t == first) if kind == "pon" else
                                       int(first <= t < first + 3) for t in range(34)])
            assert ex, label                        # every surviving route can win open
            worth = ex["worth_by_ron"]
            assert worth == "yakuman" or int(worth.split()[0]) >= han, (label, ex)
            checked.add(label.split(" + ")[0])
    assert len(checked) == 27            # every yaku that survives a call


@pytest.mark.parametrize("hand, dora", [("234m567p2348s", ""), ("123m222p7p678s9s", "2p"),
                                        ("123m456p789s9m1z", "1z")])
def test_open_hands_only_get_yaku_routes(hand, dora):
    r = plan_hand(hand, dora=dora, melds="999m" if hand != "123m456p789s9m1z" else "111p")
    text = str(r["routes"])
    assert not any(w in text for w in ("any hand", "pinfu", "iipeikou", "Riichi"))


def test_complete_shape_without_yaku_is_not_a_win():
    r = plan_hand("123m222p77p999s", dora="2p", melds="678s")      # dora only
    assert not r.get("already_complete")
    assert "7p" in [c["tile"] for c in r["best_cuts"]]
    assert plan_hand("234m567p23488s", melds="777z")["already_complete"]


@pytest.mark.parametrize("melds", ["", "555p"])
def test_all_four_fives_includes_the_red_one(melds):
    have, sets = parse("234m345555p23488s")[0], parse_melds(melds)[0]
    args = (have, 1, False)                                 # ron on 2m
    unmarked = score(*args, set(), [], 1, 2, not melds, sets)
    assert unmarked and unmarked == score(*args, {1}, [], 1, 2, not melds, sets)
    assert any("Aka Dora" in y for y in unmarked["yaku"])


@pytest.mark.parametrize("melds", ["", "555p"])
def test_four_fives_without_red_fives(melds):
    have, sets = parse("234m345555p23488s")[0], parse_melds(melds)[0]
    args = (have, 1, False, set(), [], 1, 2, not melds, sets)
    red, plain = score(*args), score(*args, red_fives=False)
    assert plain["han"] == red["han"] - 1 and plain["fu"] == red["fu"]
    assert not any("Aka" in y for y in plain["yaku"])


def test_red_fives_option_reaches_the_score():
    red, plain = (plan_hand("234m345555p23488s", red_fives=on)["score"] for on in (True, False))
    assert any("Aka" in y for y in red["yaku"]) and not any("Aka" in y for y in plain["yaku"])


@pytest.mark.parametrize("bad", [
    dict(hand="234m067p23478s55p1z"), dict(hand="234m567p2348s", melds="406p"),
    dict(hand="234m567p23478s55p1z", dora="0s"),
    dict(hand="234m567p23478s55p1z", dora_indicator="0s"),
    dict(hand="234m567p23478s55p1z", visible="0m"),
])
def test_zero_is_rejected_without_red_fives(bad):
    with pytest.raises(ValueError, match="write it as 5"):
        plan_hand(**bad, red_fives=False)


def test_red_fives_option_changes_nothing_else():
    """With no five in sight, turning red fives off only changes the note."""
    on, off = (plan_hand("123m789p1123s99s1z", red_fives=x) for x in (True, False))
    assert off.pop("assumes") == on.pop("assumes") + " No red fives."
    on.pop("routes"), off.pop("routes")     # example finishes may add a four-of-a-five
    assert on == off
