import asyncio
import json

import pytest
from mcp import Client
from mahjong.hand_calculating.hand_config import HandConfig, OptionalRules
from mahjong.hand_calculating.scores import ScoresCalculator
from mahjong.constants import EAST, SOUTH

from server import comeback, hands, mcp, settle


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
