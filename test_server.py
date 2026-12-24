import asyncio
import json
import random

import pytest
from mcp import Client
from mahjong.hand_calculating.hand_config import HandConfig, OptionalRules
from mahjong.hand_calculating.scores import ScoresCalculator
from mahjong.constants import EAST, SOUTH

from points import Placement, at_draw, not_last, passing, place, rest_of_game, settle_draw
from server import comeback, hands, mcp, plan_hand, settle, should_call


@pytest.mark.parametrize("tsumo", [True, False])
@pytest.mark.parametrize("dealer", [0, 1])
@pytest.mark.parametrize("honba", [0, 2])
def test_points_match_independent_library(tsumo, dealer, honba):
    for label, han, base in hands(tsumo):
        fu = int(label.split()[2]) if "fu" in label else 30
        cfg = HandConfig(is_tsumo=tsumo, player_wind=EAST if dealer == 0 else SOUTH,
                         tsumi_number=honba, options=OptionalRules(kiriage=False))
        want = ScoresCalculator().calculate_scores(han, fu, cfg)["total"]
        got = settle([0] * 4, 0, dealer, honba, 0, base, None if tsumo else 2)[0]
        assert got == want, (label, got, want)


def test_known_case():
    # 8,000 behind, non-dealer, rival is not dealer: mangan ron off rival passes
    r = comeback([33000, 25000, 22000, 20000], me=1, rival=0, dealer=3)
    assert r["gap"] == 8000
    assert r["ron_from_anyone_else"][-1] == "haneman"   # 8000 only ties


def test_bad_input():
    with pytest.raises(ValueError):
        comeback([25000] * 3, 0, 1, 2)


def test_over_mcp():
    async def go():
        async with Client(mcp) as c:
            names = [t.name for t in (await c.list_tools()).tools]
            assert names == ["comeback", "plan_hand", "should_call"]
            r = await c.call_tool("comeback", dict(
                scores=[33000, 25000, 22000, 20000], me=1, rival=0, dealer=3))
            assert not r.is_error
            print(r.structured_content)
    asyncio.run(go())


def test_melds_over_mcp():
    async def go():
        async with Client(mcp) as c:
            tool = next(t for t in (await c.list_tools()).tools if t.name == "plan_hand")
            assert "melds:" in tool.description
            r = await c.call_tool("plan_hand", dict(hand="234m567p2348s", melds="777z"))
            assert not r.is_error
            plan = json.loads(r.content[0].text)
            assert plan["melds"] == ["777z"] and plan["assumes"].startswith("Open hand")
            assert plan["routes"][0]["aim_for"] == "yakuhai Red"
            assert plan["routes"][0]["guaranteed"] == "at least 1 han"
            closed = await c.call_tool("plan_hand", dict(hand="234m567p2348s777z"))
            assert json.loads(closed.content[0].text)["assumes"].startswith("Closed hand")
            bad = await c.call_tool("plan_hand", dict(hand="234m567p2348s", melds="135m"))
            assert bad.is_error and "neither a pon" in bad.content[0].text
    asyncio.run(go())


@pytest.mark.parametrize("tenpai, change", [
    ([], [0, 0, 0, 0]), ([2], [-1000, -1000, 3000, -1000]), ([0, 3], [1500, -1500, -1500, 1500]),
    ([0, 1, 2], [1000, 1000, 1000, -3000]), ([0, 1, 2, 3], [0, 0, 0, 0])])
def test_noten_payments(tenpai, change):
    assert settle_draw([25000] * 4, tenpai) == [25000 + c for c in change]


def by_count(r, i_am, rival_is):
    return next(x["by_tenpai_players"] for x in r["points"]
                if (x["i_am"], x["rival_is"]) == (i_am, rival_is))


def test_passing_at_a_draw():
    # 3,500 behind: the gap closes by 4,000 with one or three tenpai, but 3,000 with two
    r = at_draw([28500, 25000, 25000, 21500], me=1, rival=0, dealer=3, last_hand=True,
                reached=passing(1, 0))
    alone = by_count(r, "tenpai", "noten")
    assert {k: v["passes_rival"] for k, v in alone.items()} == {"1": True, "2": False, "3": True}
    assert alone["1"]["me"] == 3000 and alone["1"]["rival"] == -1000
    for i_am, rival_is in (("tenpai", "tenpai"), ("noten", "noten"), ("noten", "tenpai")):
        assert not any(v["passes_rival"] for v in by_count(r, i_am, rival_is).values())


def test_who_plays_on_after_a_draw():
    scores, goal = [30000, 25000, 25000, 20000], passing(3, 0)
    me_dealer = at_draw(scores, 3, 0, 3, True, goal)["what_happens_next"]
    assert "another hand" in me_dealer["if_i_am_tenpai"]
    assert "game ends" in me_dealer["if_i_am_noten"]
    more_hands = at_draw(scores, 3, 0, 3, False, goal)["what_happens_next"]
    assert "lose the deal" in more_hands["if_i_am_noten"]
    other = at_draw(scores, 3, 0, 1, True, goal)["what_happens_next"]["either_way"]
    assert "game ends" in other and "rival" not in other
    assert "rival" in at_draw(scores, 3, 0, 0, True, goal)["what_happens_next"]["either_way"]


def test_last_hand_needs_scores():
    with pytest.raises(ValueError, match="needs scores"):
        plan_hand("123m779p1z2z3z368s7z", last_hand=True)


def test_ryuukyoku_over_mcp():
    async def go():
        async with Client(mcp) as c:
            r = await c.call_tool("plan_hand", dict(
                hand="234m67p2388s5z", melds="444z", last_hand=True,
                scores=[33000, 25000, 22000, 20000], me=3, rival=2, dealer=3))
            draw = json.loads(r.content[0].text)["ryuukyoku"]
            assert draw["tiles_from_tenpai"] == 1 and "5p" in draw["draws_that_help"]
            assert "another hand" in draw["what_happens_next"]["if_i_am_tenpai"]
            assert len(draw["points"]) == 4
    asyncio.run(go())


def test_avoid_last_options_are_the_smallest_that_work():
    rng = random.Random(15)
    for _ in range(300):
        cuts = sorted(rng.sample(range(0, 1001), 3))
        scores = [100 * (b - a) for a, b in zip([0, *cuts], [*cuts, 1000])]
        me, dealer, honba = scores.index(min(scores)), rng.randrange(4), rng.randrange(3)
        r = comeback(scores, me, None, dealer, honba)["avoid_last"]
        assert r["in_last_now"]
        for loser in [None] + [p for p in range(4) if p != me]:
            got = r["tsumo" if loser is None else f"ron_from_player_{loser}"]
            for label, han, base in hands(loser is None):
                end = settle(scores, me, dealer, honba, 0, base, loser)
                works = sorted(end).index(end[me]) > 0      # someone is strictly below me
                if label in got:
                    assert works, (scores, label)
                elif works:                                 # then a smaller one was listed
                    assert any(b <= base for x, _, b in hands(loser is None) if x in got)


def test_avoid_last_can_come_from_dropping_someone():
    # 6,000 behind third: 3,200 off them makes 14,200 against 13,800. Off first it doesn't
    r = comeback([40000, 32000, 17000, 11000], me=3, rival=None, dealer=0)["avoid_last"]
    assert r["gap_to_third"] == 6000
    assert "3 han 25 fu" in r["ron_from_player_2"]
    assert "3 han 25 fu" not in r["ron_from_player_0"]


def test_safe_deal_in_is_the_limit():
    # 5,000 above last: 4,500 leaves 15,500 against 15,000. Paying last place counts
    # double, so 2,300 leaves 17,700 against 17,300, and the next size up is 2,600
    scores = [40000, 25000, 20000, 15000]
    r = comeback(scores, me=2, rival=None, dealer=0)["avoid_last"]
    assert (r["in_last_now"], r["lead_over_last"]) == (False, 5000)
    assert r["biggest_safe_deal_in"]["to_player_1"]["points"] == 4500
    assert r["biggest_safe_deal_in"]["to_player_3"]["points"] == 2300
    for p, safe in r["biggest_safe_deal_in"].items():
        w, worse = int(p[-1]), []
        for label, _, base in hands(False):
            end = settle(scores, w, 0, 0, 0, base, 2)
            if scores[2] - end[2] > safe["points"]:
                worse.append(end[2] > min(end))
        assert not any(worse)


def test_draw_goal_holds_whoever_else_is_tenpai():
    # Tied for last with player 1, so it matters which of the others is tenpai
    r = at_draw([40000, 20000, 20000, 20000], me=3, rival=2, dealer=0, last_hand=True,
                reached=not_last(3), goal="avoids_last")
    assert by_count(r, "tenpai", "noten")["1"]["avoids_last"]
    assert by_count(r, "tenpai", "tenpai")["2"]["avoids_last"]          # player 1 drops
    assert not by_count(r, "tenpai", "tenpai")["3"]["avoids_last"]      # player 1 may not


@pytest.mark.parametrize("call", [
    lambda: plan_hand("123m779p1z2z3z368s7z", avoid_last=True),
    lambda: comeback([25000] * 4, 0, 4, 1), lambda: comeback([25000] * 4, 0, 0, 1)])
def test_bad_goals(call):
    with pytest.raises(ValueError):
        call()


def test_note_when_last_place_is_out_of_reach():
    r = plan_hand("234m67p2388s5z", melds="444z", avoid_last=True, me=3, dealer=0,
                  scores=[40000, 30000, 28000, 2000])
    assert "leave last place" in r["note"] and "guaranteed to do it" in r["note"]


def test_plan_to_avoid_last_over_mcp():
    async def go():
        async with Client(mcp) as c:
            r = await c.call_tool("plan_hand", dict(
                hand="234m567p2348s", melds="777z", avoid_last=True, last_hand=True,
                scores=[45000, 30000, 13400, 11600], me=3, dealer=0))
            plan = json.loads(r.content[0].text)
            assert plan["rival"] == 2
            top = plan["routes"][0]     # 1,800 behind third: 1,000 off them is enough
            assert top["aim_for"] == "yakuhai Red" and "passes_rival" not in top
            assert top["avoids_last"] == {"ron_from_anyone_else": False,
                                          "ron_from_rival": True, "tsumo": False}
            assert "note" not in plan
            assert "avoids_last" in str(plan["ryuukyoku"]["points"])
            r = await c.call_tool("comeback", dict(
                scores=[45000, 30000, 13400, 11600], me=3, rival=None, dealer=0))
            assert json.loads(r.content[0].text)["avoid_last"]["gap_to_third"] == 1800
    asyncio.run(go())


CHEAP_PON = dict(hand="234m567p2388s77z1p", discard="7z", from_left=False)


def test_far_behind_skips_a_cheap_call():
    r = should_call(**CHEAP_PON, scores=[45000, 25000, 20000, 10000], me=3, rival=0, dealer=0)
    assert r["advice"] == "skip" and "cheaper" in r["why"]


def test_dealer_far_behind_calls_to_keep_the_deal():
    r = should_call(**CHEAP_PON, scores=[45000, 25000, 20000, 10000], me=3, rival=0, dealer=3)
    assert r["advice"] == "pon 777z" and "ryuukyoku" in r["why"]


def test_call_when_any_win_will_do_and_time_is_short():
    r = should_call(**CHEAP_PON, avoid_last=True, me=3, dealer=0, draws_left=3,
                    scores=[40000, 30000, 15400, 14600])
    pon = next(o for o in r["options"] if o["option"] == "pon 777z")
    assert r["advice"] == "pon 777z" and pon["worth"] > r["options"][0]["worth"]


@pytest.mark.parametrize("scores, advice", [
    (None, "ron"),
    ([25500, 25000, 25000, 24500], "ron"),                      # 1,300 beats a 1,000 gap
    ([26000, 25000, 25000, 24000], "ron if the rival discarded it"),
    ([33000, 25000, 22000, 20000], "ron only if this is not the last hand")])
def test_ron_is_checked_against_the_goal(scores, advice):
    r = should_call("234m567p2388s777z", "4s", False, scores=scores, me=3, rival=0, dealer=1)
    assert r["advice"] == advice and "Yakuhai (chun)" in r["ron"]["yaku"]


def test_should_call_over_mcp():
    async def go():
        async with Client(mcp) as c:
            r = await c.call_tool("should_call", CHEAP_PON | {"draws_left": 4})
            r = json.loads(r.content[0].text)
            assert [o["option"] for o in r["options"]] == ["skip", "pon 777z"]
            bad = await c.call_tool("should_call", CHEAP_PON | {"discard": "77z"})
            assert bad.is_error and "one tile" in bad.content[0].text
    asyncio.run(go())


@pytest.mark.parametrize("dealer, loser, expected", [
    (0, None, [0, 48000, -48000, 0]), (0, 3, [0, 48000, -24000, -24000]),
    (0, 2, [0, 48000, -48000, 0])])
def test_pao_payments(dealer, loser, expected):
    """I'm player 1 here, and 48,000 is a dealer yakuman; so rotate the dealer to me."""
    got = settle([0] * 4, 1, 1, 0, 0, 8000, loser, pao=2)
    assert got == expected and sum(got) == 0
    child = settle([0] * 4, 1, dealer, 2, 0, 8000, loser, pao=2)
    assert child[1] == 32600 and sum(child) == 0
    assert child[2] == (-16600 if loser == 3 else -32600)       # the pao player owes the honba


def test_pao_can_be_what_passes_the_rival():
    # 45,000 behind: a normal tsumo closes 40,000, but the rival paying it all closes 64,000
    s = dict(scores=[60000, 15000, 15000, 10000], me=1, rival=0, dealer=3)
    assert comeback(**s)["tsumo"] == ["not possible with a single yakuman"]
    r = comeback(**s, pao=0)["yakuman_with_pao"]
    assert r == {"tsumo": True, "ron_from_player_0": True, "ron_from_player_2": True,
                 "ron_from_player_3": True}
    hand = dict(hand="23m8p8p", melds="555z 666z 777z", **s)
    top = lambda **kw: next(x for x in plan_hand(**hand, **kw)["routes"]
                            if x["aim_for"] == "daisangen")["passes_rival"]
    assert not top()["tsumo"] and top(pao=0)["tsumo"] and not top(pao=2)["tsumo"]


@pytest.mark.parametrize("bad", [dict(pao=1), dict(pao=4)])
def test_bad_pao(bad):
    with pytest.raises(ValueError, match="another player"):
        comeback([25000] * 4, 1, 0, 3, **bad)


@pytest.mark.parametrize("scores, extra, then", [
    ([28500, 25000, 25000, 21500], True, "extra round"),
    ([28500, 25000, 25000, 21500], False, "game ends"),
    ([33500, 25000, 25000, 16500], True, "game ends")])
def test_extra_round_when_nobody_has_30000(scores, extra, then):
    r = at_draw(scores, me=1, rival=0, dealer=0, last_hand=True, reached=passing(1, 0),
                extra_round=extra)
    assert by_count(r, "noten", "noten")["0"]["then"] == then           # the dealer is noten
    assert by_count(r, "noten", "tenpai")["1"]["then"] == "another hand"
    assert ("30,000" in r["what_happens_next"]["either_way"]) == extra


def test_draw_outcome_can_depend_on_who_is_tenpai():
    r = at_draw([33000, 25000, 25000, 17000], me=1, rival=0, dealer=3, last_hand=True,
                reached=passing(1, 0))
    assert by_count(r, "tenpai", "noten")["2"]["then"] == "another hand or game ends"


UMA = [30, 10, -10, -30]


def test_results_of_a_game_add_up_to_zero():
    # 41,000 is 11 over 30,000, plus 30 uma and 20 oka; the others follow the same way
    scores = [41000, 28000, 19000, 12000]
    got = [Placement(scores, p, 0, 0, UMA, 20, 0).unchanged for p in range(4)]
    assert [g["average_result"] for g in got] == [61, 8, -21, -48]
    assert [g["average_place"] for g in got] == [1, 2, 3, 4]
    no_oka = [Placement(scores, p, 0, 0, UMA, 0, 0).unchanged["average_result"] for p in range(4)]
    assert no_oka == [46, 13, -16, -43]


def test_ties_count_as_the_lower_place():
    assert [place([30000, 30000, 20000, 20000], p) for p in range(4)] == [2, 2, 4, 4]


@pytest.mark.parametrize("dealer, deals", [(0, 1), (3, 4)])
def test_simulated_deals_only_move_points_around(dealer, deals):
    future = rest_of_game(dealer, deals)
    assert not future.sum(1).any() and not (future % 100).any()
    assert abs(future.mean(0)).max() < 600                  # nobody is favored by much
    assert not rest_of_game(dealer, 0).any()


def test_a_lead_is_safer_with_fewer_deals_left():
    places = [Placement([40000, 25000, 20000, 15000], 0, 1, 0, UMA, 20, n).unchanged[
        "average_place"] for n in (0, 1, 3, 7)]
    assert places == sorted(places) and places[0] == 1 and places[-1] < 2.5


def test_dealer_only_stops_in_the_last_hand_when_first():
    p = Placement([30000, 28000, 22000, 20000], 0, 0, 0, UMA, 20, 0)
    assert p.after_win([40000, 25000, 18000, 17000])["chance_of_each_place_percent"][0] == 100
    assert p.after_win([29000, 31000, 21000, 19000])["chance_of_each_place_percent"][0] > 0


def test_smallest_hands_for_each_place():
    s = dict(scores=[42000, 30000, 17000, 11000], me=3, rival=None, dealer=0)
    r = comeback(**s, uma=UMA, rounds_left=0)
    got = r["placement"]["smallest_hands_for_each_place"]
    for how, loser in (("tsumo", None), ("ron_from_player_2", 2)):
        assert list(got[how]) == ["place_3", "place_2", "place_1"]
        assert got[how]["place_3"] == r["avoid_last"][how]          # the same question
        for label, han, base in hands(loser is None):
            end = settle(s["scores"], 3, 0, 0, 0, base, loser)
            if label in got[how]["place_2"]:
                assert place(end, 3) <= 2


def test_uma_ranks_by_final_result():
    # In the last hand, 200 behind second and far from first and last: any win takes second
    s = dict(hand="234m567p2388s77z4s", me=2, rival=0, dealer=3, last_hand=True,
             scores=[50000, 20200, 20000, 9800])
    plan = plan_hand(**s, uma=UMA)
    assert plan["placement"]["if_scores_stay_the_same"]["average_place"] == 3
    for route in plan["routes"]:
        assert route["if_i_win"]["tsumo"]["average_place"] <= 2
        assert route["if_i_win"]["tsumo"]["average_result"] > -20
    assert "note" not in plan and "placement" not in plan_hand(**s)


@pytest.mark.parametrize("bad, why", [
    (dict(uma=[30, 10, -10]), "4 numbers"), (dict(uma=[30, 10, -10, -20]), "add up to 0"),
    (dict(uma=[-30, -10, 10, 30]), "first to fourth"), (dict(oka=-1), "oka"),
    (dict(rounds_left=None), "needs rounds_left"), (dict(rounds_left=-1), "needs rounds_left"),
    (dict(scores=None), "needs scores"), (dict(avoid_last=True), "not both"),
    (dict(last_hand=True), "must be 0")])
def test_bad_uma(bad, why):
    args = dict(hand="123m779p1z2z3z368s7z", scores=[33000, 25000, 22000, 20000], me=1, rival=0,
                dealer=3, uma=UMA, rounds_left=2)
    with pytest.raises(ValueError, match=why):
        plan_hand(**args | bad)


def test_uma_over_mcp():
    async def go():
        async with Client(mcp) as c:
            r = await c.call_tool("plan_hand", dict(
                hand="234m567p2348s", melds="777z", uma=UMA, rounds_left=1,
                scores=[45000, 30000, 13400, 11600], me=3, rival=2, dealer=0))
            assert not r.is_error
            plan = json.loads(r.content[0].text)
            now = plan["placement"]["if_scores_stay_the_same"]["average_result"]
            assert plan["routes"][0]["if_i_win"]["ron_from_rival"]["average_result"] > now
            assert "equally strong" in plan["placement"]["assumes"]
    asyncio.run(go())
