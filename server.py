"""Riichi Gyakuten: a comeback coach for riichi mahjong, as an MCP server.

comeback:  how big a hand do I need to pass a rival, or to avoid last place?
plan_hand: which hand should I build from these tiles to get there?
should_call: someone discarded a tile I could take; should I?

Rules assumed: 4 players, no kiriage mangan, and 13+ han counts as a yakuman.
"Pass" means strictly more points, because rulesets break ties differently.
"""
from functools import lru_cache, wraps

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from hand import compare_calls, plan
from points import (Placement, at_draw, avoiding_last, base_points, hands, not_last, options,  # noqa: F401
                    passing, settle)                    # (tests use hands)

mcp = MCPServer("riichi-gyakuten")


def tool(fn):
    """Register fn as a tool whose ValueError messages reach the model.

    MCP hides other exceptions, so the advice on fixing bad input would be lost.
    """
    @wraps(fn)
    def run(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ValueError as e:
            raise ToolError(str(e)) from e
    mcp.tool()(run)
    return fn


def check_pao(pao, me, scores):
    if pao is not None and (scores is None or pao == me or pao not in range(4)):
        raise ValueError("pao is another player's position, 0-3, and needs scores")


def placement(scores, me, dealer, honba, uma, oka, rounds_left):
    """Check the uma settings. Returns what they make a finish worth."""
    if scores is None:
        raise ValueError("uma needs scores, me, and dealer")
    if len(uma) != 4 or sum(uma) or sorted(uma, reverse=True) != list(uma):
        raise ValueError("uma is 4 numbers from first to fourth that add up to 0, in "
                         "thousands, like [30, 10, -10, -30]")
    if oka < 0:
        raise ValueError("oka cannot be negative; use 0 if there is none")
    if rounds_left is None or rounds_left not in range(12):
        raise ValueError("uma needs rounds_left, the deals after this one: 0 in the last "
                         "hand, 1 in South 3, 7 in East 1")
    return Placement(scores, me, dealer, honba, uma, oka, rounds_left)


def aim(scores, me, rival, dealer, honba, riichi_sticks, round_wind, seat_wind, avoid_last,
        pao=None):
    """Check the table state. Returns what plan() needs, and which rival is meant."""
    if avoid_last and scores is None:
        raise ValueError("avoid_last needs scores, me, and dealer")
    check_pao(pao, me, scores)
    judge, goal = None, "avoids_last" if avoid_last else "passes_rival"
    seat = "ESWN".find(seat_wind.upper() or "S")
    if scores is not None:
        if avoid_last and len(scores) == 4 and me in range(4):
            rival = min((p for p in range(4) if p != me), key=lambda p: scores[p])
        if len(scores) != 4 or me == rival or any(
                p not in range(4) for p in (me, rival, dealer)):
            raise ValueError("need 4 scores, positions 0-3, and me != rival")
        if honba < 0 or riichi_sticks < 0:
            raise ValueError("honba and riichi_sticks cannot be negative")
        seat = (me - dealer) % 4
        reached = not_last(me) if avoid_last else passing(me, rival)
        losers = {"tsumo": [None], "ron_from_rival": [rival],
                  "ron_from_anyone_else": [p for p in range(4) if p not in (me, rival)]}

        def judge(base, how, paid_by_pao=False):
            return all(reached(settle(scores, me, dealer, honba, riichi_sticks, base, loser,
                                      pao if paid_by_pao else None))
                       for loser in losers[how])
    rnd = "ESWN".find(round_wind.upper() or "?")
    if seat < 0 or rnd < 0:
        raise ValueError("winds are E, S, W or N")
    return dict(judge=judge, goal=goal, rnd=rnd, seat=seat,
                can_riichi=scores is None or scores[me] >= 1000), rival


@tool
def comeback(scores: list[int], me: int, rival: int | None, dealer: int,
             honba: int = 0, riichi_sticks: int = 0, pao: int | None = None,
             uma: list[int] | None = None, oka: int = 20,
             rounds_left: int | None = None) -> dict:
    """Find the smallest hands that move me past a rival, or out of last place.

    Use for riichi mahjong questions like "what do I need to take first?" and "what
    do I need to avoid fourth?". Never work the points out yourself; report what
    this returns.

    "avoid_last" is always included. If I'm last, it has the smallest hands that get
    me out. If not, it has the biggest hand I can deal into and still not be last.

    scores: four current scores. me, rival, dealer: positions 0-3 in that list.
    rival: null if the question is only about avoiding last place.
    pao: the player who fed me the call completing three dragon or four wind sets, if
      any. They pay for that yakuman, and "yakuman_with_pao" says if it is enough.
    uma: placement bonuses from first to fourth, in thousands, like [30, 10, -10, -30].
      Adds "placement": my average place and result if the scores stay as they are, and
      the smallest hands that lift me to each higher place straight away. Needs
      rounds_left. Ask the user for their uma instead of guessing it.
    oka: the first place bonus in thousands: 20 if players start with 25,000 and are
      measured against 30,000, or 0 if there is none.
    rounds_left: deals after this one, not counting repeats: 0 in South 4, 7 in East 1.
    riichi_sticks: 1000-point sticks on the table, including mine if I declared.
    Scores must already have declared riichi sticks subtracted.
    """
    if len(scores) != 4:
        raise ValueError("scores needs exactly 4 numbers")
    if any(p not in range(4) for p in (me, dealer)) or me == rival or \
            rival is not None and rival not in range(4):
        raise ValueError("me, rival and dealer must be 0-3, and me != rival")
    if honba < 0 or riichi_sticks < 0:
        raise ValueError("honba and riichi_sticks cannot be negative")

    check_pao(pao, me, scores)
    args = (scores, me, dealer, honba, riichi_sticks)
    last = {"avoid_last": avoiding_last(*args)}
    if pao is not None:
        reached = not_last(me) if rival is None else passing(me, rival)
        last["yakuman_with_pao"] = {
            f"ron_from_player_{p}": reached(settle(*args, base_points(13, 30, True), p, pao))
            for p in range(4) if p != me} | {
            "tsumo": reached(settle(*args, base_points(13, 30, True), None, pao))}
    if uma is not None:
        worth = placement(scores, me, dealer, honba, uma, oka, rounds_left)
        last["placement"] = {
            "if_scores_stay_the_same": worth.unchanged,
            "smallest_hands_for_each_place": {
                "tsumo": worth.smallest_hands(riichi_sticks, None)} | {
                f"ron_from_player_{p}": worth.smallest_hands(riichi_sticks, p)
                for p in range(4) if p != me},
            "assumes": worth.assumes()}
    if rival is None:
        return last
    other = next(p for p in range(4) if p not in (me, rival))
    return {
        "gap": scores[rival] - scores[me],
        "tsumo": options(*args, None, passing(me, rival)),
        "ron_from_rival": options(*args, rival, passing(me, rival)),
        "ron_from_anyone_else": options(*args, other, passing(me, rival)),
    } | last


@tool
def plan_hand(hand: str, dora: str = "", dora_indicator: str = "",
              round_wind: str = "S", seat_wind: str = "",
              scores: list[int] | None = None, me: int = 0, rival: int = 1,
              dealer: int = 0, honba: int = 0, riichi_sticks: int = 0,
              visible: str = "", draws_left: int = 12,
              melds: str | None = None, red_fives: bool = True,
              last_hand: bool = False, avoid_last: bool = False, my_discards: str = "",
              pao: int | None = None, extra_round: bool = True,
              uma: list[int] | None = None, oka: int = 20,
              rounds_left: int | None = None) -> dict:
    """Plan a riichi hand: which yaku to aim for, what to draw, what to cut.

    Pass scores to recommend hands big enough to move me past the rival. If none is
    within reach, a note says so and the routes are the best hands that fall short.
    Report what this returns; never work out points, waits or tile counts yourself.

    Also returns "ryuukyoku": how far I am from tenpai with any shape (keiten) and,
    with scores, what an exhaustive draw pays and whether that passes the rival.

    hand: the tiles still in my hand, like "123m779p1z2z3z368s7z": 13 (before
      drawing) or 14 (after), and 3 fewer for each set in melds.
      m/p/s = suits, 1z-7z = East South West North White Green Red, 0 = red five.
    dora: the bonus tile itself ("dora is 2p"). dora_indicator: the flipped tile
      (indicator 1p means dora 2p). Give one or the other. If the user just says
      "dora 2p", use dora. After a kan there are more; list them all, like "2p7s".
    round_wind: E or S. seat_wind: E/S/W/N, only needed without scores.
    scores: four scores in turn order; me, rival, dealer are positions 0-3 in it.
    melds: my pon, chi, and kan, space-separated, like "777z 234s". An open kan is
      "7777z"; a closed kan goes in brackets, "[7777z]", and keeps the hand closed.
      Leave it out if I have none. These tiles are locked and do not go in hand.
      An open hand can't riichi, so every route returned has another yaku.
    visible: tiles seen in other players' discards and calls. If someone else has a
      kan, list all four ("4444s"), so no route uses that tile. My hand, my melds,
      my_discards, and the indicator are already counted.
    draws_left: my remaining draws this round (0-18).
    red_fives: whether the game has one red five per suit (aka-ari). Set it to
      false only if the user says there are none (aka-nashi), and write 5, not 0.
      In suggested cuts, 0p is the red five and 5p a plain one; "keep" names a red
      five to hold on to.
    last_hand: true in the final hand of the game (all last, usually South 4).
      Needs scores.
    avoid_last: true if the aim is not finishing fourth, rather than passing one
      rival. Needs scores. rival is then ignored: "rival" in the result is the lowest
      other player, and each route says avoids_last instead of passes_rival.
    my_discards: every tile I have discarded, to check furiten. A cut marked furiten
      leaves me tenpai but unable to ron.
    pao: the player who fed me the call completing three dragon or four wind sets, if
      any. They pay for that yakuman. Needs scores.
    extra_round: whether the game goes on past the last hand while nobody has 30,000.
    uma: placement bonuses from first to fourth, in thousands, like [30, 10, -10, -30].
      Ranks routes by how much a win improves my final result, instead of by passing one
      rival, and adds "if_i_win" to each: my average place and result after that win.
      Use it when the user wants the best overall finish. Needs scores and rounds_left,
      and can't be combined with avoid_last. Ask for their uma instead of guessing it.
    oka: the first place bonus in thousands: 20 if players start with 25,000 and are
      measured against 30,000, or 0 if there is none.
    rounds_left: deals after this one, not counting repeats: 0 in South 4, 7 in East 1.
      Only needed with uma, and may be left out if last_hand is true.
    """
    if last_hand and scores is None:
        raise ValueError("last_hand needs scores, me, rival, and dealer")
    ctx, rival = aim(scores, me, rival, dealer, honba, riichi_sticks, round_wind, seat_wind,
                     avoid_last, pao)
    worth = None
    if uma is not None:
        if avoid_last:
            raise ValueError("give uma or avoid_last, not both; uma already counts last place")
        if last_hand and rounds_left:
            raise ValueError("rounds_left must be 0 in the last hand")
        worth = placement(scores, me, dealer, honba, uma, oka, 0 if last_hand else rounds_left)
        spread = uma[0] - uma[3] + oka or 1

        @lru_cache(None)
        def value(base, how, paid_by_pao=False):
            """(gain over the scores staying the same, the outlook) for a win."""
            losers = {"tsumo": [None], "ron_from_rival": [rival], "ron_from_anyone_else": [
                p for p in range(4) if p not in (me, rival)]}[how]
            looks = [worth.after_win(settle(scores, me, dealer, honba, riichi_sticks, base, p,
                                            pao if paid_by_pao else None)) for p in losers]
            shown = {k: round(sum(x[k] for x in looks) / len(looks), 2)
                     for k in ("average_place", "average_result")}
            gain = shown["average_result"] - worth.unchanged["average_result"]
            return max(0, gain) / spread, shown
        ctx["value"] = value
    result = plan(hand, dora, dora_indicator, visible=visible, draws_left=draws_left,
                  melds=melds or "", red_fives=red_fives, my_discards=my_discards, **ctx)
    if scores is not None and "ryuukyoku" in result:
        reached = not_last(me) if avoid_last else passing(me, rival)
        result["ryuukyoku"] |= at_draw(scores, me, rival, dealer, last_hand, reached,
                                       ctx["goal"], extra_round)
    if avoid_last:
        result["rival"] = rival
    if worth:
        result["placement"] = {"if_scores_stay_the_same": worth.unchanged,
                               "assumes": worth.assumes()}
    return result


@tool
def should_call(hand: str, discard: str, from_left: bool, dora: str = "",
                dora_indicator: str = "", round_wind: str = "S", seat_wind: str = "",
                scores: list[int] | None = None, me: int = 0, rival: int = 1,
                dealer: int = 0, honba: int = 0, riichi_sticks: int = 0,
                visible: str = "", draws_left: int = 12, melds: str | None = None,
                red_fives: bool = True, avoid_last: bool = False,
                my_discards: str = "") -> dict:
    """Should I call pon, chi, or kan on a discard, or skip it?

    Use when another player has just discarded a tile I could take. Weighs each legal
    call against skipping, using the hand value the scores require, not just speed.
    Report the advice and why; never work out points, waits or tile counts yourself.

    hand: the tiles in my hand before the call: 13, and 3 fewer for each set in melds.
    discard: the one tile just discarded, like "7z". Don't repeat it in visible.
    from_left: true if the player before me in turn order (kamicha, on my left)
      discarded it. Only then can I chi.
    Everything else is as in plan_hand.
    """
    ctx, rival = aim(scores, me, rival, dealer, honba, riichi_sticks, round_wind, seat_wind,
                     avoid_last)
    keiten_helps = False
    if scores is not None:
        reached = not_last(me) if avoid_last else passing(me, rival)
        draw = at_draw(scores, me, rival, dealer, False, reached, ctx["goal"])["points"]
        keiten_helps = me == dealer or any(
            x[ctx["goal"]] for o in draw if o["i_am"] == "tenpai"
            for x in o["by_tenpai_players"].values())
    return compare_calls(hand, discard, from_left, melds or "", visible, draws_left,
                         keiten_helps=keiten_helps, dora=dora, indicator=dora_indicator,
                         red_fives=red_fives, my_discards=my_discards, **ctx)


if __name__ == "__main__":
    mcp.run()
