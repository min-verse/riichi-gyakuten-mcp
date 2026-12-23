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
