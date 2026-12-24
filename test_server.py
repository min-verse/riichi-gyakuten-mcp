import asyncio
import json

import pytest
from mcp import Client
from mahjong.hand_calculating.hand_config import HandConfig, OptionalRules
from mahjong.hand_calculating.scores import ScoresCalculator
from mahjong.constants import EAST, SOUTH

from points import at_draw, settle_draw
from server import comeback, hands, mcp, plan_hand, settle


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
            assert [t.name for t in (await c.list_tools()).tools] == ["comeback", "plan_hand"]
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
    r = at_draw([28500, 25000, 25000, 21500], me=1, rival=0, dealer=3, last_hand=True)
    alone = by_count(r, "tenpai", "noten")
    assert {k: v["passes_rival"] for k, v in alone.items()} == {"1": True, "2": False, "3": True}
    assert alone["1"] == {"me": 3000, "rival": -1000, "passes_rival": True}
    for i_am, rival_is in (("tenpai", "tenpai"), ("noten", "noten"), ("noten", "tenpai")):
        assert not any(v["passes_rival"] for v in by_count(r, i_am, rival_is).values())


def test_who_plays_on_after_a_draw():
    scores = [30000, 25000, 25000, 20000]
    me_dealer = at_draw(scores, 3, 0, 3, True)["what_happens_next"]
    assert "another hand" in me_dealer["if_i_am_tenpai"]
    assert "game ends" in me_dealer["if_i_am_noten"]
    assert "lose the deal" in at_draw(scores, 3, 0, 3, False)["what_happens_next"]["if_i_am_noten"]
    other = at_draw(scores, 3, 0, 1, True)["what_happens_next"]["either_way"]
    assert "game ends" in other and "rival" not in other
    assert "rival" in at_draw(scores, 3, 0, 0, True)["what_happens_next"]["either_way"]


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
