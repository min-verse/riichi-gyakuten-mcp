"""Riichi points: payments, final scores, and the smallest hand that passes a rival."""
from itertools import combinations
from math import ceil

LIMITS = [(5, 2000, "mangan"), (6, 3000, "haneman"), (8, 4000, "baiman"),
          (11, 6000, "sanbaiman"), (13, 8000, "yakuman")]


def up100(n: int) -> int:
    return ceil(n / 100) * 100


def hands(tsumo: bool):
    """Every (label, han, base points) that can really occur, by han then fu."""
    for han in range(1, 5):
        for fu in [20, 25, *range(30, 120, 10)]:
            if fu == 20 and not (tsumo and han >= 2):      # pinfu tsumo only
                continue
            if fu == 25 and han < (3 if tsumo else 2):     # seven pairs
                continue
            if fu == 110 and han == 1 and tsumo:           # needs a closed hand
                continue
            base = fu * 2 ** (han + 2)
            if base >= 2000:
                break
            yield f"{han} han {fu} fu", han, base
    for han, base, name in LIMITS:
        yield name, han, base


def settle(scores, me, dealer, honba, sticks, base, loser=None, pao=None):
    """Final scores after I win. loser=None means tsumo.

    pao: the player responsible for my yakuman, if any. They pay for all of a tsumo,
    or half of a ron off someone else, and the honba either way.
    """
    out = list(scores)
    if pao is not None and pao != loser:
        total = up100(base * (6 if me == dealer else 4))
        owed = [(pao, total)] if loser is None else [(pao, total // 2), (loser, total // 2)]
        for p, pay in owed:
            pay += 300 * honba * (p == pao)
            out[p] -= pay
            out[me] += pay
    elif loser is None:
        for p in range(4):
            if p != me:
                double = me == dealer or p == dealer
                pay = up100(base * (2 if double else 1)) + 100 * honba
                out[p] -= pay
                out[me] += pay
    else:
        pay = up100(base * (6 if me == dealer else 4)) + 300 * honba
        out[loser] -= pay
        out[me] += pay
    out[me] += 1000 * sticks
    return out


def settle_draw(scores, tenpai):
    """Scores after ryuukyoku, given the positions of the tenpai players."""
    if len(tenpai) in (0, 4):
        return list(scores)
    return [s + (3000 // len(tenpai) if p in tenpai else -3000 // (4 - len(tenpai)))
            for p, s in enumerate(scores)]


def passing(me, rival):
    """A goal: given final scores, am I strictly ahead of the rival?"""
    return lambda end: end[me] > end[rival]


def not_last(me):
    """A goal: is anyone strictly below me? A tie for last still counts as last."""
    return lambda end: end[me] > min(end)


def after_draw(end, dealer_tenpai, extra_round):
    """What follows ryuukyoku in the last hand."""
    if dealer_tenpai:
        return "another hand"
    return "extra round" if extra_round and max(end) < 30000 else "game ends"


def at_draw(scores, me, rival, dealer, last_hand, reached, goal="passes_rival",
            extra_round=True):
    """What ryuukyoku does to me and the rival, and whether play goes on.

    The dealer keeps the deal when tenpai, with or without a yaku. The goal counts
    as reached only if it is whichever of the other players are tenpai.
    extra_round: the game goes on past the last hand while nobody has 30,000.
    """
    others = [p for p in range(4) if p not in (me, rival)]
    outcomes = []
    for i_am in ("tenpai", "noten"):
        for rival_is in ("noten", "tenpai"):
            by_count = {}
            for k in range(3):
                us = [me] * (i_am == "tenpai") + [rival] * (rival_is == "tenpai")
                tenpai = [[*us, *some] for some in combinations(others, k)]
                ends = [settle_draw(scores, who) for who in tenpai]
                by_count[str(len(us) + k)] = {"me": ends[0][me] - scores[me],
                                              "rival": ends[0][rival] - scores[rival],
                                              goal: all(map(reached, ends))}
                if last_hand:
                    then = {after_draw(end, dealer in who, extra_round)
                            for end, who in zip(ends, tenpai)}
                    by_count[str(len(us) + k)]["then"] = " or ".join(sorted(then))
            outcomes.append({"i_am": i_am, "rival_is": rival_is, "by_tenpai_players": by_count})
    ends_text = "the game ends" + (", unless nobody has 30,000 points. Then there is an extra "
                                   "round." if extra_round else ".")
    if me == dealer:
        after = {"if_i_am_tenpai": "I stay dealer and play another hand.",
                 "if_i_am_noten": "If I am noten, " + ends_text if last_hand else
                 "I lose the deal."}
    else:
        who = "rival (the dealer)" if rival == dealer else "dealer"
        after = {"either_way": f"If the {who} is tenpai, there is another hand with the same "
                 "dealer. If not, " + (ends_text if last_hand else "the deal moves on.")}
    return {"what_happens_next": after, "points": outcomes}


def options(scores, me, dealer, honba, sticks, loser, reached):
    """Smallest fu for each han that reaches the goal, up to the first limit hand."""
    found, seen = [], set()
    for label, han, base in hands(tsumo=loser is None):
        if han in seen:
            continue
        end = settle(scores, me, dealer, honba, sticks, base, loser)
        if reached(end):
            seen.add(han)
            found.append(label)
            if han >= 5:
                break
    return found or ["not possible with a single yakuman"]


def safe_deal_in(scores, me, winner, dealer, honba, sticks, reached):
    """The biggest hand I can deal into and still reach the goal, or None."""
    safe = None
    for label, _, base in sorted(hands(tsumo=False), key=lambda h: h[2]):
        end = settle(scores, winner, dealer, honba, sticks, base, loser=me)
        if not reached(end):
            break
        safe = {"up_to": label, "points": scores[me] - end[me]}
    return safe


def avoiding_last(scores, me, dealer, honba, sticks):
    """What it takes to leave last place, or how much room I have above it."""
    reached, others = not_last(me), [p for p in range(4) if p != me]
    if reached(scores):
        return {"in_last_now": False,
                "lead_over_last": scores[me] - min(scores),
                "biggest_safe_deal_in": {
                    f"to_player_{p}": safe_deal_in(scores, me, p, dealer, honba, sticks, reached)
                    or "none" for p in others}}
    args = (scores, me, dealer, honba, sticks)
    return {"in_last_now": True,
            "gap_to_third": min(scores[p] for p in others) - scores[me],
            "tsumo": options(*args, None, reached)} | {
            f"ron_from_player_{p}": options(*args, p, reached) for p in others}


def base_points(han: int, fu: int, yakuman: bool = False) -> int:
    if yakuman:
        return 8000 * max(1, han // 13)
    for need, base, _ in reversed(LIMITS):
        if han >= need:
            return base
    return min(2000, fu * 2 ** (han + 2))
