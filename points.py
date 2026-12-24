"""Riichi points: payments, final scores, and the smallest hand that passes a rival."""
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


def settle(scores, me, dealer, honba, sticks, base, loser=None):
    """Final scores after I win. loser=None means tsumo."""
    out = list(scores)
    if loser is None:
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


def at_draw(scores, me, rival, dealer, last_hand):
    """What ryuukyoku does to me and the rival, and whether play goes on.

    The dealer keeps the deal when tenpai, with or without a yaku.
    """
    others = [p for p in range(4) if p not in (me, rival)]
    outcomes = []
    for i_am in ("tenpai", "noten"):
        for rival_is in ("noten", "tenpai"):
            by_count = {}
            for k in range(3):
                tenpai = others[:k] + [me] * (i_am == "tenpai") + [rival] * (rival_is == "tenpai")
                end = settle_draw(scores, tenpai)
                by_count[str(len(tenpai))] = {"me": end[me] - scores[me],
                                              "rival": end[rival] - scores[rival],
                                              "passes_rival": end[me] > end[rival]}
            outcomes.append({"i_am": i_am, "rival_is": rival_is, "by_tenpai_players": by_count})
    if me == dealer:
        after = {"if_i_am_tenpai": "I stay dealer and play another hand.",
                 "if_i_am_noten": "The game ends." if last_hand else "I lose the deal."}
    else:
        who = "rival (the dealer)" if rival == dealer else "dealer"
        after = {"either_way": f"If the {who} is tenpai, there is another hand with the same "
                 "dealer. If not, " + ("the game ends." if last_hand else "the deal moves on.")}
    return {"what_happens_next": after, "points": outcomes}


def options(scores, me, rival, dealer, honba, sticks, loser):
    """Smallest qualifying fu for each han, stopping at the first limit hand."""
    found, seen = [], set()
    for label, han, base in hands(tsumo=loser is None):
        if han in seen:
            continue
        end = settle(scores, me, dealer, honba, sticks, base, loser)
        if end[me] > end[rival]:
            seen.add(han)
            found.append(label)
            if han >= 5:
                break
    return found or ["not possible with a single yakuman"]


def base_points(han: int, fu: int, yakuman: bool = False) -> int:
    if yakuman:
        return 8000 * max(1, han // 13)
    for need, base, _ in reversed(LIMITS):
        if han >= need:
            return base
    return min(2000, fu * 2 ** (han + 2))
