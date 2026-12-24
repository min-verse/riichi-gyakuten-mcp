import random

import pytest
from mahjong.shanten import Shanten

from hand import (Future, INDICATOR_FOR, discards, distance, draws, example, keiten_distance,
                  name, next_tile,
                  least_fu, examples, lock, open_han, parse, parse_melds, plan, possible_calls,
                  routes, score, show)
from server import plan_hand, should_call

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
            if distance(c, avail, route) > 13 or "sanankou" in label:   # tested by tsumo below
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
    ("7777z [0555s]", [("kan", 33), ("closed kan", 22)], {2}),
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
    ("[777z]", "closed kan"),
    ("[7777z", "closed kan"),
    ("[1234m]", "four of the same"),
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
            if None in (han, route) or "sanankou" in label or distance(have, avail, route) > 13:
                continue
            ex = example(have, avail, route, [d], set(), [INDICATOR_FOR[d]], 1, 2, False,
                         sets, called=[3 * (t == first) if kind == "pon" else
                                       int(first <= t < first + 3) for t in range(34)])
            assert ex, label                        # every surviving route can win open
            worth = ex["worth_by_ron"]
            assert worth == "yakuman" or int(worth.split()[0]) >= han, (label, ex)
            checked.add(label.split(" + ")[0])
    assert len(checked) == 38            # every yaku that survives a call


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


@pytest.mark.parametrize("melds", ["", "406p"])
def test_red_five_routes_are_worth_what_they_guarantee(melds):
    sets, reds = parse_melds(melds)[0], {0, 1}
    have, avail, checked = parse("067m406p2288s13z77z")[0], [4] * 34, 0
    called = [int(bool(melds) and t in (12, 13, 14)) for t in range(34)]
    for label, route, han, pinfu in routes([4, 5, 6, 1, 2], [], None, reds):
        if melds:
            han, route = open_han(label, han, pinfu), lock(route, sets)
        if "red" not in label or "sanankou" in label or None in (han, route) or \
                distance(have, avail, route) == 99:
            continue
        ex = example(have, avail, route, [], reds, [], 1, 2, not melds, sets,
                     pinfu=bool(pinfu), called=called)
        if pinfu and "Pinfu" not in ex["yaku"]:
            continue                        # nearest example had no two-sided wait
        kept = parse(ex["tiles"])[0]
        assert all(kept[s * 9 + 4] for s in reds if f"red 5{'mps'[s]}" in label), (label, ex)
        worth = ex["worth_by_ron"]
        assert worth == "yakuman" or int(worth.split()[0]) >= han + (not melds), (label, ex)
        checked += 1
    assert checked > 50


def test_held_red_five_can_be_what_passes_the_rival():
    # 3,500 behind: 2 han 30 fu (2,000) off the rival passes, 1 han 30 fu (1,000) doesn't
    s = dict(scores=[23500, 20000, 28000, 28500], me=1, rival=0, dealer=3, melds="777z")
    red, plain = plan_hand("234m067p2348s", **s), plan_hand("234m567p2348s", **s)
    top = next(r for r in red["routes"] if r["aim_for"] == "yakuhai Red + red 5p")
    assert top["guaranteed"] == "at least 2 han" and top["tiles_needed"] == 1
    assert top["passes_rival"]["ron_from_rival"]
    assert "yakuhai Red" not in [r["aim_for"] for r in plain["routes"]]


def test_seven_pairs_counts_dora_and_red_fives():
    """The library must score every seven pairs route at or above our promise."""
    rng, checked = random.Random(12), set()
    for _ in range(60):
        have, doras, reds = deal(rng, 13), rng.sample(range(34), 2), {0, 1}
        indicators = [INDICATOR_FOR[d] for d in doras]
        avail = [4 - indicators.count(t) for t in range(34)]
        if any(h > a for h, a in zip(have, avail)):
            continue
        f = Future(have, avail, 12, samples=20)
        for label, route, han, _ in routes([4, 5, 6, 1, 2], doras, None, reds):
            if not label.startswith("chiitoitsu"):
                continue
            for i, hit in enumerate(f.reached(route)):
                assert hit == (distance([int(x) for x in f.s[i]], avail, route) == 0), label
            ex = example(have, avail, route, doras, reds, indicators, 1, 2, True)
            worth = ex["worth_by_ron"]
            assert worth == "yakuman" or int(worth.split()[0]) >= han + 1, (label, ex)
            kept, away = parse(ex["tiles"])[0], distance(have, avail, route)
            assert away == sum(max(0, k - h) for k, h in zip(kept, have)), (label, ex)
            checked.add((label.count("dora"), label.count("red")))
    assert {(0, 0), (1, 0), (2, 0), (0, 1), (0, 2), (2, 2)} <= checked


def test_seven_pairs_dora_can_be_what_passes_the_rival():
    # 7,000 behind: riichi + seven pairs + 2 dora is a mangan, which passes by any ron
    r = plan_hand("1133m225577p99s1z", dora="2p", scores=[32000, 25000, 22000, 21000],
                  me=1, rival=0, dealer=3)
    top = next(x for x in r["routes"] if x["aim_for"].startswith("chiitoitsu"))
    assert (top["aim_for"], top["guaranteed"]) == ("chiitoitsu + 2x 2p dora", "at least 5 han")
    assert top["tiles_needed"] == 1 and all(top["passes_rival"].values())


def all_cuts(r):
    found = [(c["tile"], c.get("keep")) for c in r["best_cuts"]]
    for x in [r["fastest_finish_any_value"], *r["routes"]]:
        found += [(c["cut"], c.get("keep")) for c in x["cuts"]]
    return found


def test_cut_the_plain_five_and_keep_the_red_one():
    r = plan_hand("234m2305p67789s11z")
    cuts = all_cuts(r)
    assert r["hand"] == "234m2305p67789s11z"
    assert ("5p", "0p") in cuts and not any(tile == "0p" for tile, _ in cuts)


def test_lone_red_five_is_the_last_thing_cut():
    # The five is as useless as the East and North, so without the red it could go
    hand = "234m{}p23478s999s14z"
    red, plain = plan_hand(hand.format(0)), plan_hand(hand.format(5))
    assert "5p" in [tile for tile, _ in all_cuts(plain)]
    assert "0p" not in [tile for tile, _ in all_cuts(red)]
    assert red["best_cuts"][0]["tile"] in ("1z", "4z")


@pytest.mark.parametrize("hand, melds", [("234m67p2388s5z", "444z"), ("19m28p37s1234z", "123m")])
def test_far_behind_still_gets_advice(hand, melds):
    r = plan_hand(hand, melds=melds, scores=[60000, 10000, 15000, 15000], me=1, rival=0, dealer=3)
    assert "none of these routes is guaranteed to pass" in r["note"]
    assert r["routes"] and r["first_to_let_go"] and r["best_draws"]
    assert not any(any(x["passes_rival"].values()) for x in r["routes"])


def test_no_note_when_a_route_passes():
    assert "note" not in plan_hand(HAND, dora="2p", **S4)


# From the build plan's table, like test_scores. A kan counts as three of the 14 tiles.
@pytest.mark.parametrize("melds, riichi, expected", [
    ("7777z", False, (1, 40)), ("[7777z]", True, (2, 70))])
def test_kan_scores(melds, riichi, expected):
    got = score(parse("234m567p234s88s777z")[0], parse("4s")[0].index(1), False, set(), [],
                1, 2, riichi, parse_melds(melds)[0])
    assert (got["han"], got["fu"]) == expected and got["tiles"] == "234m567p23488s7777z"


@pytest.mark.parametrize("melds, visible, allowed", [
    ("", "4444s", 0),                                       # someone else's kan
    ("4444s", "", 4), ("[4444s]", "", 4)])                  # mine: only the kan itself
def test_a_kan_tile_fits_no_other_shape(melds, visible, allowed):
    hand = "23m67p2356s99p" if melds else "123m67p2356s1z99p7z"
    r = plan_hand(hand, melds=melds, visible=visible)
    assert r["routes"]
    for x in r["routes"]:
        assert parse(x["example_finish"]["tiles"])[0][21] == allowed, x
        assert "4s" not in x["draws_that_help"], x
    assert "4s" not in [d["tile"] for d in r["best_draws"]]
    # 234s, 345s, 456s, and a pair or second set of 4s are impossible for every route
    sets = parse_melds(melds)[0]
    have = [h + 3 * (t == 21) * bool(melds) for t, h in enumerate(parse(hand)[0])]
    avail = [4 - (t == 21) * (1 if melds else 4) for t in range(34)]
    for label, route, *_ in routes([4, 5, 6, 1], []):
        if any(x in label for x in ("sanshoku 234", "sanshoku 345", "sanshoku 456",
                                    "ittsu (sou)", "(234 sou)", "(345 sou)", "(456 sou)")):
            route = lock(route, sets)
            assert route is None or distance(have, avail, route) == 99, label


def test_holding_a_tile_someone_kanned_is_an_error():
    with pytest.raises(ValueError, match="more than four 4s"):
        plan_hand("123m567p23456s88s", visible="4444s")


def test_closed_kan_keeps_the_hand_closed():
    r = plan_hand("234m567p2348s", melds="[7777z]")
    assert r["melds"] == ["[7777z]"] and r["assumes"].startswith("Closed hand, riichi declared")
    assert r["routes"][0]["aim_for"] == "yakuhai Red"
    assert r["routes"][0]["guaranteed"] == "at least 2 han"
    r = plan_hand("234m567p2348s", melds="7777z")
    assert r["melds"] == ["7777z"] and r["assumes"].startswith("Open hand")
    assert r["routes"][0]["guaranteed"] == "at least 1 han"


@pytest.mark.parametrize("riichi", [True, False])
def test_kan_routes_are_worth_what_they_guarantee(riichi):
    """Han and fu, by ron and tsumo, must reach our promise in the library."""
    rng, checked = random.Random(13), set()
    for i in range(24):
        kan, pon = rng.sample(range(34), 2)
        sets = [("closed kan" if riichi else "kan", kan)]
        if not riichi and i % 2 == 0:
            sets.append(("pon", pon))
        called = [3 * any(t == f for _, f in sets) for t in range(34)]
        gone = [t for t in range(34) if t != kan and t != (pon if len(sets) == 2 else -1)]
        have = list(called)
        for t in rng.sample([t for t in gone for _ in range(4)], 13 - sum(called)):
            have[t] += 1
        dora = kan if i % 3 else rng.choice(gone)
        ind = INDICATOR_FOR[dora]
        avail = [4 - (t == ind) - (t == kan) for t in range(34)]
        if any(h > a for h, a in zip(have, avail)):
            continue
        for label, route, han, pinfu in routes([4, 5, 6, 1, 2], [dora], None, (), [kan]):
            route = lock(route, sets)
            if not riichi:
                han = open_han(label, han, pinfu)
            if None in (han, route) or "sanankou" in label or \
                    distance(have, avail, route) == 99:
                continue
            assert not pinfu, label                         # a kan rules pinfu out
            ex = example(have, avail, route, [dora], set(), [ind], 1, 2, riichi, sets,
                         called=called)
            assert ex, label
            target = parse(ex["tiles"])[0]
            target[kan] -= 1
            for tsumo in (False, True):
                for win in (t for t in range(34) if target[t] > called[t]):
                    got = score(target, win, tsumo, set(), [ind], 1, 2, riichi, sets)
                    if not got["yakuman"]:
                        assert got["han"] >= han + riichi + (riichi and tsumo), (label, got)
                        assert got["fu"] >= least_fu(sets, not riichi, tsumo), (label, got)
            checked.add(label.split(" + ")[0])
            if "4x" in label:
                checked.add("4x")
    assert "4x" in checked and len(checked) > 15


def test_keiten_distance_matches_independent_library():
    """Tiles showing elsewhere stop draws, but never un-tenpai a finished shape."""
    rng, lib = random.Random(14), Shanten()
    for i in range(300):
        c = deal(rng, 13 + i % 2)
        shanten = lib.calculate_shanten(c)
        assert keiten_distance(c, [4] * 34, [ANY, "pairs", "orphans"]) - 1 == shanten, show(c)
        if shanten <= 0:
            assert keiten_distance(c, c, [ANY, "pairs", "orphans"]) - 1 <= 0, show(c)


@pytest.mark.parametrize("melds, visible, distance_from_tenpai", [
    ("", "1111s4444s", 0),          # both waits used up by others: still tenpai
    ("[1111s]", "4444s", 0),        # I kanned one of my waits, but the other counts
])
def test_dead_waits_are_still_tenpai(melds, visible, distance_from_tenpai):
    hand = "123456m11p23s" if melds else "123456789m11p23s"
    r = plan_hand(hand, melds=melds, visible=visible)
    assert r["ryuukyoku"]["tiles_from_tenpai"] == distance_from_tenpai
    assert r["fastest_finish_any_value"]["tiles_needed"] > 1


def test_waiting_only_on_my_own_kan_is_not_tenpai():
    sets = parse_melds("[3333m]")[0]
    have = parse("12456m789p11s333m")[0]                    # 12m can only want 3m
    shape, avail = lock(ANY, sets), [4 - (t == 2) for t in range(34)]
    assert keiten_distance(have, avail, [shape], kans=[2]) > 1


def test_no_yaku_possible_points_to_keiten():
    # Three unrelated runs rule out everything but yakuhai, and those honors are gone
    r = plan_hand("23m46s", melds="123m 456p 678s", visible="222z333z555z666z777z",
                  seat_wind="W")
    assert r["routes"] == [] and "aim for tenpai" in r["note"]
    assert r["ryuukyoku"]["tiles_from_tenpai"] == 1
    assert {"1m", "4m", "5s"} <= set(r["ryuukyoku"]["draws_that_help"].split())


def test_keiten_cut_keeps_the_shape():
    r = plan_hand("234m567p23478s55p1z")
    assert r["ryuukyoku"]["tiles_from_tenpai"] == 0
    assert {"cut": "1z"} in r["ryuukyoku"]["cuts"]


@pytest.mark.parametrize("hand, tile, from_left, expected", [
    ("77z", "7z", False, [("pon", "77z", "7z")]),
    ("777z", "7z", True, [("pon", "77z", "7z"), ("kan", "777z", "")]),      # honors never chi
    ("23s", "4s", False, []),                                               # chi only from left
    ("23s", "4s", True, [("chi", "23s", "14s")]),                           # kuikae: 1s too
    ("34s", "2s", True, [("chi", "34s", "25s")]),
    ("24s", "3s", True, [("chi", "24s", "3s")]),                            # a closed wait
    ("12s", "3s", True, [("chi", "12s", "3s")]),                            # no 0s to swap
    ("89m", "7m", True, [("chi", "89m", "7m")]),
    ("89m1p", "1p", True, []), ("9m12p", "1p", True, []),                   # runs stay in suit
])
def test_possible_calls_and_kuikae(hand, tile, from_left, expected):
    got = possible_calls(parse(hand)[0], parse(tile)[0].index(1), from_left)
    assert [(kind, show([mine.count(t) for t in range(34)]), show([t in forbid for t in range(34)]))
            for kind, mine, forbid in got] == expected


def test_suggested_cut_after_a_call_follows_kuikae():
    r = should_call("123499s567p77z12m", "4s", True)              # 1s and 4s are now forbidden
    chi = next(o for o in r["options"] if o["option"] == "chi 234s")
    assert chi["cut"] not in ("1s", "4s")


def test_a_call_puts_the_red_five_in_the_meld():
    r = should_call("234m055p2388s771z", "5p", False, draws_left=4)
    assert {"pon 055p", "kan 0555p"} == {o["option"] for o in r["options"][1:]}
    r = should_call("234m46p23488s771z", "0p", True, draws_left=4)
    assert "chi 406p" in [o["option"] for o in r["options"]]


@pytest.mark.parametrize("melds", ["", "444z", "[4444z]", "123m"])
def test_sanankou_is_worth_what_it_guarantees_by_tsumo(melds):
    sets = parse_melds(melds)[0]
    called, checked = [0] * 34, 0
    for _, first in sets:
        for t in (0, 1, 2) if melds == "123m" else (first,) * 3:
            called[t] += 1
    rng, riichi = random.Random(16), melds in ("", "[4444z]")
    pons = [first for kind, first in sets if kind == "pon"]
    for _ in range(12):
        have = list(called)
        for t in rng.sample([t for t in range(34) for _ in range(4 - called[t]) if t != 30],
                            13 - sum(called)):
            have[t] += 1
        avail = [4 - ("[" in melds and t == 30) for t in range(34)]
        for label, route, han, _ in routes([4, 5, 6, 1, 2], [], None, (), (), pons):
            route = lock(route, sets)
            if label != "sanankou" or distance(have, avail, route) == 99:
                continue
            for target in examples(have, avail, route, [], limit=2):
                for win in (t for t in range(34) if target[t] > called[t]):
                    got = score(target, win, True, set(), [], 1, 2, riichi, sets)
                    assert got["yakuman"] or got["han"] >= han + 2 * riichi, (label, got)
                    assert got["yakuman"] or any("Ankou" in y for y in got["yaku"]), got
                    checked += 1
    assert checked > 50


def test_closed_toitoi_counts_sanankou():
    """At least 4 han by ron, always a yakuman by tsumo, and only 2 han once open."""
    hand = parse("111m333p555s99s222z")[0]
    for win in (t for t in range(34) if hand[t]):
        ron, tsumo = (score(hand, win, by, set(), [], 1, 2, False) for by in (False, True))
        assert (ron["yakuman"] or ron["han"] >= 4) and tsumo["yakuman"]
    assert open_han("toitoi", 4, 0) == 2
    assert open_han("sanshoku doukou 2 + toitoi", 6, 0) == 4
    assert open_han("sanshoku 234", 2, 0) == 1


@pytest.mark.parametrize("melds, hand, label, worth", [
    ("1111m 3333p 7777s", "23m99p", "sankantsu", "at least 2 han"),
    ("1111m 3333p 5555s 7777s", "9p", "suukantsu", "yakuman"),
])
def test_kan_yaku(melds, hand, label, worth):
    r = plan_hand(hand, melds=melds)
    assert next(x for x in r["routes"] if x["aim_for"] == label)["guaranteed"] == worth


def test_furiten_blocks_ron_but_not_tsumo():
    # Waiting on 1s and 4s with 4s already discarded: 1s can't be ronned either
    s = dict(scores=[26000, 25000, 25000, 24000], me=3, rival=0, dealer=1)
    clean = plan_hand("123456789m11p23s", **s)
    r = plan_hand("123456789m11p23s", my_discards="4s", **s)
    assert "furiten" not in clean and "4s" in r["furiten"]
    for x in r["routes"]:
        if x["tiles_needed"] == 1:
            assert x["passes_rival"] == {"ron_from_anyone_else": False, "ron_from_rival": False,
                                         "tsumo": True}
    assert clean["routes"][0]["passes_rival"]["ron_from_rival"]


def test_furiten_cuts_are_marked():
    # Cutting 1z waits on 1s and 4s, and 4s is in my discards
    r = plan_hand("123456789m11p23s1z", my_discards="4s")
    assert next(c for c in r["best_cuts"] if c["tile"] == "1z").get("furiten")
    r = plan_hand("123456789m11p23s1z", my_discards="9p")
    assert not next(c for c in r["best_cuts"] if c["tile"] == "1z").get("furiten")


def test_furiten_stops_a_ron_on_another_players_discard():
    hand = dict(hand="234m567p2388s777z", discard="4s", from_left=False)
    assert should_call(**hand)["advice"] == "ron"
    r = should_call(**hand, my_discards="1s")
    assert r["advice"] == "skip" and "furiten" in r["why"] and "ron" not in r
