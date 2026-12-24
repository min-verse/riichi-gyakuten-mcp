"""Plan a closed riichi hand by measuring its distance to finished hands.

A finished hand is 4 sets + a pair, so each suit can be tabulated on its own:
every way to hold 0-4 sets and maybe a pair (about 48,000 rows). A "route" is a
yaku written as filters on those tables. The route's distance is 14 minus the
most tiles any allowed finished hand shares with yours. This is exact.
"""
import re
from functools import lru_cache
from itertools import combinations_with_replacement, product

import numpy as np
from mahjong.constants import EAST
from mahjong.hand_calculating.hand import HandCalculator
from mahjong.hand_calculating.hand_config import HandConfig, OptionalRules
from mahjong.meld import Meld

from points import base_points

HONORS = ["East", "South", "West", "North", "White", "Green", "Red"]
HOWS = ("ron_from_anyone_else", "ron_from_rival", "tsumo")
ORPHANS = [0, 8, 9, 17, 18, 26, *range(27, 34)]


# ---------- tiles ----------
def name(t):
    return f"{t % 9 + 1}{'mpsz'[t // 9]}"


def show(counts):
    out = ""
    for s in range(4):
        nums = "".join(str(i + 1) * counts[s * 9 + i] for i in range(9 if s < 3 else 7))
        out += nums + "mpsz"[s] if nums else ""
    return out


def parse(text):
    """'123m0p1z' -> (34 counts, set of suits holding a red five)."""
    text = re.sub(r"[\s,]", "", text.lower())
    if not re.fullmatch(r"(\d+[mpsz])*", text):
        raise ValueError(f"can't read tiles {text!r}; write them like 123m779p1z")
    counts, reds = [0] * 34, set()
    for digits, suit in re.findall(r"(\d+)([mpsz])", text):
        s = "mpsz".index(suit)
        for d in map(int, digits):
            if s == 3 and d not in range(1, 8):
                raise ValueError("honor tiles are 1z to 7z")
            if d == 0:
                if s in reds:
                    raise ValueError("only one red five per suit is supported")
                reds.add(s)
                d = 5
            counts[s * 9 + d - 1] += 1
    return counts, reds


def parse_melds(text):
    """'777z 234s' -> ([("pon", 33), ("chi", 19)], suits holding a red five).

    Each meld is (kind, its lowest tile).
    """
    groups = [g for g in re.split(r"[\s,]+", text.lower()) if g]
    if len(groups) > 4:
        raise ValueError(f"that's {len(groups)} melds; a hand has at most 4")
    melds, reds = [], set()
    for g in groups:
        if not re.fullmatch(r"\d{3,4}[mpsz]", g):
            raise ValueError(f"can't read meld {g!r}; write each as 3 tiles of one suit, "
                             "separated by spaces, like 777z 234s")
        counts, red = parse(g)
        tiles = [t for t, c in enumerate(counts) for _ in range(c)]
        first, same = tiles[0], len(set(tiles)) == 1
        if len(tiles) == 4:
            if same:
                raise ValueError(f"{g!r} is a kan, which isn't supported yet")
            raise ValueError(f"{g!r} has 4 tiles; a pon or chi has 3")
        if same:
            kind = "pon"
        elif (first < 27 and first % 9 <= 6                 # honors can't run, nor can 89_
              and tiles == [first, first + 1, first + 2]):
            kind = "chi"
        else:
            raise ValueError(f"{g!r} is neither a pon (777z) nor a chi (234s)")
        if reds & red:
            raise ValueError("only one red five per suit is supported")
        reds |= red
        melds.append((kind, first))
    return melds, reds


def next_tile(t):
    if t < 27:
        return t // 9 * 9 + (t % 9 + 1) % 9
    return 27 + (t - 26) % 4 if t < 31 else 31 + (t - 30) % 3


INDICATOR_FOR = {next_tile(t): t for t in range(34)}


# ---------- tables of finished suits ----------
def build(size, runs):
    sets = [("r", i) for i in range(7)] if runs else []
    sets += [("t", i) for i in range(size)]
    rows, info = [], []
    for m in range(5):
        for combo in combinations_with_replacement(sets, m):
            c = [0] * size
            for kind, i in combo:
                for j in ((i, i + 1, i + 2) if kind == "r" else (i,) * 3):
                    c[j] += 1
            if max(c) > 4:
                continue
            for pair in range(-1, size):
                d = list(c)
                if pair >= 0:
                    d[pair] += 2
                    if d[pair] > 4:
                        continue
                rows.append(d)
                info.append((m * 2 + (pair >= 0), combo, pair))
    order = sorted(range(len(rows)), key=lambda i: info[i][0])
    return np.array([rows[i] for i in order], np.int8), [info[i] for i in order]


SUIT, HONOR = build(9, True), build(7, False)
STARTS = [np.searchsorted([i[0] for i in t[1]], range(10)) for t in (SUIT, HONOR)]
SPLITS = np.array([g for g in product(range(10), repeat=4)
                   if sum(x // 2 for x in g) == 4 and sum(x % 2 for x in g) == 1])


@lru_cache(None)
def rule(honor, cond):
    """Rows of a table that satisfy one condition."""
    counts, info = HONOR if honor else SUIT
    kind, *arg = cond
    if kind == "dora":                              # at least n of tile i
        return counts[:, arg[0]] >= arg[1]

    def ok(combo, pair):
        ends = [pair in (0, 8)] if pair >= 0 else []
        ends += [i in (0, 8) if k == "t" else i in (0, 6) for k, i in combo]
        return {
            "none": not combo and pair < 0,
            "simple": not honor and pair not in (0, 8) and not any(ends),
            "runs": all(k == "r" for k, _ in combo),
            "trips": all(k == "t" for k, _ in combo),
            "outside": honor or all(ends),
            "pair_not": pair not in arg[0] if kind == "pair_not" else True,
            "has": all(combo.count(x) >= arg[0].count(x) for x in arg[0])
            if kind == "has" else True,
            "pair_is": pair == arg[0] if kind == "pair_is" else True,
        }[kind]
    return np.array([ok(c, p) for _, c, p in info])


@lru_cache(None)
def mask(honor, conds):
    out = np.ones(len((HONOR if honor else SUIT)[0]), bool)
    for c in conds:
        out &= rule(honor, c)
    return out


@lru_cache(20000)
def overlap(honor, have, avail):
    t = (HONOR if honor else SUIT)[0]
    ov = np.minimum(t, np.array(have, np.int8)).sum(1).astype(np.int16)
    ov[(t > np.array(avail, np.int8)).any(1)] = -99     # needs tiles that are gone
    return ov


@lru_cache(200000)
def best(honor, have, avail, conds):
    ov = np.where(mask(honor, conds), overlap(honor, have, avail), -99)
    return np.maximum.reduceat(ov, STARTS[honor])


def cut(c):
    return tuple(c[:9]), tuple(c[9:18]), tuple(c[18:27]), tuple(c[27:])


def distance(have, avail, route):
    """Tiles still needed to finish this route (99 = impossible).

    A list of routes means whichever of them is closest.
    """
    if isinstance(route, list):
        return min((distance(have, avail, r) for r in route), default=99)
    if route == "pairs":
        got = sorted((min(h, 2) if a >= 2 else -99 for h, a in zip(have, avail)))[-7:]
        return min(99, 14 - sum(got))
    if route == "orphans":
        if any(avail[t] < 1 for t in ORPHANS) or all(avail[t] < 2 for t in ORPHANS):
            return 99
        return 14 - sum(have[t] > 0 for t in ORPHANS) - any(have[t] > 1 for t in ORPHANS)
    h, a = cut(have), cut(avail)
    total = sum(best(s == 3, h[s], a[s], route[s])[SPLITS[:, s]] for s in range(4))
    return min(99, 14 - int(total.max()))


def examples(have, avail, route, dora, limit=16):
    """Concrete finished hands at the route's best distance, most dora first."""
    if route == "pairs":
        ts = sorted((t for t in range(34) if avail[t] >= 2),
                    key=lambda t: (min(have[t], 2), dora.count(t), avail[t] - have[t]))[-7:]
        return [[2 * (t in ts) for t in range(34)]]
    if route == "orphans":
        p = max(ORPHANS, key=lambda t: (have[t] > 1, avail[t]))
        return [[(t in ORPHANS) + (t == p) for t in range(34)]]
    h, a = cut(have), cut(avail)
    tables = [best(s == 3, h[s], a[s], route[s]) for s in range(4)]
    total = sum(tables[s][SPLITS[:, s]] for s in range(4))
    out = []
    for split in SPLITS[total == total.max()]:
        parts = []
        for s, g in enumerate(split):
            honor = s == 3
            t, lo = (HONOR if honor else SUIT)[0], STARTS[honor]
            end = lo[g + 1] if g < 9 else len(t)
            ov = np.where(mask(honor, route[s]), overlap(honor, h[s], a[s]), -99)[lo[g]:end]
            rows = t[lo[g]:end][ov == tables[s][g]]
            w = sum((rows[:, d - s * 9].astype(int) for d in dora if d // 9 == s),
                    np.zeros(len(rows), int))
            parts.append(rows[np.argsort(-w, kind="stable")[:3]].tolist())
        out += [sum(p, []) for p in product(*parts)]
    out.sort(key=lambda c: -sum(c[d] for d in dora))
    return out[:limit]


# ---------- routes ----------
def routes(value_tiles, dora, double_wind=None):
    """(name, filters per suit, guaranteed han without riichi, is it pinfu)."""
    N, E = (("none",),), ()
    simple, runs, trips = (("simple",),), (("runs",),), (("trips",),)
    outside = (("outside",),)
    no_yakuhai_pair = runs + (("pair_not", tuple(value_tiles)),)
    suits = ("man", "pin", "sou")

    def has(*sets):
        return (("has", sets),)

    def only(s, conds, rest=E, honor=E):
        return tuple(conds if i == s else rest for i in range(3)) + (honor,)

    def han(v):
        return 2 if v == double_wind else 1

    r = [("any hand", (E,) * 4, 0, 0), ("tanyao", (simple,) * 3 + (N,), 1, 0),
         ("pinfu", (runs,) * 3 + (no_yakuhai_pair,), 1, 1),
         ("tanyao + pinfu", (simple + runs,) * 3 + (N,), 2, 1),
         ("toitoi", (trips,) * 4, 2, 0), ("chanta", (outside,) * 3 + (E,), 2, 0),
         ("junchan", (outside,) * 3 + (N,), 3, 0),
         ("daisangen", (E,) * 3 + (has(("t", 4), ("t", 5), ("t", 6)),), 13, 0),
         ("chiitoitsu", "pairs", 2, 0), ("kokushi musou", "orphans", 13, 0)]
    for d in (4, 5, 6):
        two = [("t", x) for x in (4, 5, 6) if x != d]
        r.append(("shousangen", (E,) * 3 + (has(*two) + (("pair_is", d),),), 4, 0))
    for v in value_tiles:
        hv, label = has(("t", v)), f"yakuhai {HONORS[v]}"
        r += [(label, (E,) * 3 + (hv,), han(v), 0),
              (f"toitoi + {label}", (trips,) * 3 + (hv,), 2 + han(v), 0)]
        r += [(f"honitsu ({suits[s]}) + {label}", only(s, E, N, hv), 3 + han(v), 0)
              for s in range(3)]
        r += [(f"{label} + {HONORS[w]}", (E,) * 3 + (has(("t", v), ("t", w)),),
               han(v) + han(w), 0) for w in value_tiles if w > v]
    full = has(("r", 0), ("r", 3), ("r", 6))
    for s, suit in enumerate(suits):
        r += [(f"honitsu ({suit})", only(s, E, N), 3, 0),
              (f"chinitsu ({suit})", only(s, E, N, N), 6, 0),
              (f"honitsu ({suit}) + toitoi", only(s, trips, N, trips), 5, 0),
              (f"ittsu ({suit})", only(s, full), 2, 0),
              (f"ittsu ({suit}) + pinfu", only(s, full + runs, runs, no_yakuhai_pair), 3, 1),
              (f"ittsu ({suit}) + honitsu", only(s, full, N), 5, 0)]
        for i in range(7):
            twice, at = has(("r", i), ("r", i)), f"{i+1}{i+2}{i+3} {suit}"
            r += [(f"iipeikou ({at})", only(s, twice), 1, 0),
                  (f"iipeikou ({at}) + pinfu", only(s, twice + runs, runs, no_yakuhai_pair), 2, 1)]
            if 0 < i < 6:
                r.append((f"iipeikou ({at}) + tanyao + pinfu",
                          only(s, twice + runs + simple, runs + simple, N), 3, 1))
    for i in range(7):
        run, at = has(("r", i)), f"sanshoku {i+1}{i+2}{i+3}"
        r += [(at, (run,) * 3 + (E,), 2, 0),
              (f"{at} + pinfu", (run + runs,) * 3 + (no_yakuhai_pair,), 3, 1)]
        if 0 < i < 6:
            r += [(f"{at} + tanyao", (run + simple,) * 3 + (N,), 3, 0),
                  (f"{at} + tanyao + pinfu", (run + runs + simple,) * 3 + (N,), 4, 1)]
        else:
            r.append((f"{at} + chanta", (run + outside,) * 3 + (E,), 4, 0))
    out = list(r)
    for label, route, h, pin in r:                  # same yaku, but holding dora
        for d in sorted(set(dora)):
            for n in (1, 2, 3):
                if isinstance(route, str):
                    break
                x = list(route)
                x[d // 9] = x[d // 9] + (("dora", d % 9, n),)
                out.append((f"{label} + {n}x {name(d)} dora", tuple(x), h + n * dora.count(d), pin))
    return out


def lock(route, called_sets):
    """The same route, but it must contain my called sets. None if it can't."""
    if not called_sets:
        return route
    if isinstance(route, str):                      # seven pairs and orphans need a closed hand
        return None
    out = list(route)
    for s in range(4):                              # one filter per suit, so twins count twice
        sets = tuple(("t" if kind == "pon" else "r", first % 9)
                     for kind, first in called_sets if first // 9 == s)
        if sets:
            out[s] += (("has", sets),)
    return tuple(out)


# Yaku that are worth 1 han less once a set is called.
CHEAPER_OPEN = ("honitsu", "chinitsu", "ittsu", "sanshoku", "chanta", "junchan")


def open_han(label, han, pinfu):
    """What a route guarantees after a call. None if it can no longer win.

    No pinfu or iipeikou, and dora alone ("any hand") is not a yaku. Seven pairs
    and orphans are already removed by lock().
    """
    if pinfu or "iipeikou" in label or label.startswith("any hand"):
        return None
    return han - sum(part.startswith(CHEAPER_OPEN) for part in label.split(" + "))


# ---------- scoring ----------
def score(target, win, tsumo, reds, indicators, rnd, seat, riichi, called_sets=(),
          red_fives=True):
    if red_fives:       # a suit has one red five, so holding all four fives means holding it
        reds = reds | {t // 9 for t in (4, 13, 22) if target[t] == 4}
    else:               # copy 0 is an ordinary five, so any suit may use it
        reds = {0, 1, 2}

    def tid(t, k):                                  # library ids; copy 0 of a five is red
        if t < 27 and t % 9 == 4:
            k = k if t // 9 in reds else k + 1
        return t * 4 + k
    ids = [tid(t, k) for t in range(34) for k in range(target[t])
           if not (t < 27 and t % 9 == 4 and t // 9 not in reds and k == 3)]
    if len(ids) != 14:
        return None
    melds, used = [], set()
    for kind, first in called_sets:
        tiles = []
        for t in ((first,) * 3 if kind == "pon" else (first, first + 1, first + 2)):
            tiles.append(min(i for i in ids if i // 4 == t and i not in used))
            used.add(tiles[-1])
        melds.append(Meld(Meld.PON if kind == "pon" else Meld.CHI, tiles=tiles, opened=True))
    # a concealed copy, and not the red one where possible
    win_id = max(i for i in ids if i // 4 == win and i not in used)
    cfg = HandConfig(is_tsumo=tsumo, is_riichi=riichi, player_wind=EAST + seat,
                     round_wind=EAST + rnd,
                     options=OptionalRules(has_open_tanyao=True, has_aka_dora=red_fives,
                                           kiriage=False,
                                           has_double_yakuman=False))
    res = HandCalculator().estimate_hand_value(
        ids, win_id, melds=melds, dora_indicators=[i * 4 + 1 for i in indicators], config=cfg)
    if res.error:
        return None
    yakuman = any(y.is_yakuman for y in res.yaku)
    return {"han": res.han, "fu": res.fu, "yakuman": yakuman,
            "base": base_points(res.han, res.fu, yakuman), "yaku": [str(y) for y in res.yaku]}


def example(have, avail, route, dora, *ctx, pinfu=False, called=(0,) * 34):
    """One nearest finished hand with its real score."""
    for target in examples(have, avail, route, dora):
        wins = [t for t in range(34) if target[t] > have[t]] or \
               [t for t in range(34) if target[t] > called[t]]
        got = [x for w in wins if (x := score(target, w, False, *ctx))]
        if got:
            pick = max if pinfu else min                # pinfu: show the two-sided wait
            return describe(target, pick(got, key=lambda x: (x["base"], x["han"])))
    return None


def describe(target, scored):
    return {"tiles": show(target), "yaku": scored["yaku"], "worth_by_ron":
            "yakuman" if scored["yakuman"] else f"{scored['han']} han {scored['fu']} fu"}


# ---------- simulation ----------
class Future:
    """Random future draws, used to compare routes and cuts on equal luck.

    A route counts as reached if the hand plus all the drawn tiles contains a
    finished hand. That's perfect foresight, so chances are a ceiling; they are
    for ranking choices, not predicting results.
    """
    def __init__(self, have, avail, n_draws, samples=20000):
        rng = np.random.default_rng(1)
        wall = np.repeat(np.arange(34), np.array(avail) - np.array(have))
        n_draws = min(n_draws, len(wall))
        picks = rng.random((samples, len(wall))).argpartition(n_draws - 1, 1)[:, :n_draws] \
            if n_draws else np.zeros((samples, 0), int)
        self.s = np.zeros((samples, 34), np.int8) + np.array(have, np.int8)
        np.add.at(self.s, (np.arange(samples)[:, None], wall[picks]), 1)
        self.fits, self.memo = {}, {}

    def suit(self, s, conds, tile, change):
        """[group, sample]: can this suit supply that many sets/pair?"""
        tile = tile if tile is not None and tile // 9 == s else None
        key = (s, tile, change if tile is not None else 0)
        if key + (conds,) in self.memo:
            return self.memo[key + (conds,)]
        t = (HONOR if s == 3 else SUIT)[0]
        if key not in self.fits:
            c = self.s[:, s * 9:s * 9 + 9].copy()
            if tile is not None:
                c[:, tile % 9] += change
            uniq, back = np.unique(c, axis=0, return_inverse=True)
            rows = np.flatnonzero((t <= c.max(0)).all(1))
            ok = np.ones((len(rows), len(uniq)), bool)
            for j in range(t.shape[1]):
                ok &= t[rows, j, None] <= uniq[None, :, j]
            keep = ok.any(1)
            self.fits[key] = rows[keep], ok[keep], back.ravel()
        rows, ok, back = self.fits[key]
        m = mask(s == 3, conds)[rows]
        rows, ok = rows[m], ok[m]
        group = np.searchsorted(STARTS[s == 3], rows, side="right") - 1
        out = np.zeros((10, len(self.s)), bool)
        for g in np.unique(group):
            out[g] = ok[group == g].any(0)[back]
        self.memo[key + (conds,)] = out
        return out

    def reached(self, route, tile=None, change=0):
        if isinstance(route, str):
            c = self.s.copy()
            if tile is not None:
                c[:, tile] += change
            if route == "pairs":
                return (c >= 2).sum(1) >= 7
            return (c[:, ORPHANS] > 0).all(1) & (c[:, ORPHANS] > 1).any(1)
        p = [self.suit(s, route[s], tile, change) for s in range(4)]
        out = np.zeros(len(self.s), bool)
        for a, b, c, d in SPLITS:
            if p[0][a].any() and p[1][b].any() and p[2][c].any() and p[3][d].any():
                out |= p[0][a] & p[1][b] & p[2][c] & p[3][d]
        return out


# ---------- advice ----------
def draws(have, avail, route):
    now, got = distance(have, avail, route), {}
    for t in range(34):
        if avail[t] > have[t]:
            have[t] += 1
            if distance(have, avail, route) < now:
                got[t] = avail[t] - have[t] + 1
            have[t] -= 1
    return got


def discards(have, avail, route, dora, called=(0,) * 34):
    """Cuts that keep the route closest, widest draw first. Called tiles stay."""
    opts = []
    for t in range(34):
        if have[t] > called[t]:
            have[t] -= 1
            opts.append((distance(have, avail, route), t))
            have[t] += 1
    low, out = min(opts)[0], []
    for d, t in opts:
        if d == low:
            have[t] -= 1
            a = list(avail)
            a[t] -= 1                               # the cut tile is gone
            got = draws(have, a, route)
            have[t] += 1
            out.append((t, got))
    out.sort(key=lambda x: (-sum(x[1].values()), dora.count(x[0]), x[0]))
    return out


# Rough share of wins by type, used only to weigh routes: a hand that passes by
# any win beats one that needs tsumo or a direct hit.
WIN_SHARE = {"ron_from_anyone_else": .4, "ron_from_rival": .2, "tsumo": .4}


def plan(hand, dora, indicator, rnd, seat, visible, judge=None, can_riichi=True,
         draws_left=12, top=5, melds="", red_fives=True):
    if not red_fives and "0" in hand + melds + dora + indicator + visible:
        raise ValueError("0 means a red five, but red_fives is off; write it as 5")
    have, reds = parse(hand)            # concealed tiles; called ones are added below
    n = sum(have)
    called_sets, called_reds = parse_melds(melds)
    locked = 3 * len(called_sets)
    if n + locked not in (13, 14):
        raise ValueError(f"that's {n} tiles in hand with {len(called_sets)} melds; give "
                         f"{13 - locked} (before drawing) or {14 - locked} (after)")
    if reds & called_reds:
        raise ValueError("only one red five per suit is supported")
    called = [0] * 34
    for kind, first in called_sets:
        for t in ((first,) * 3 if kind == "pon" else (first, first + 1, first + 2)):
            called[t] += 1
    if dora and indicator:
        raise ValueError("give dora or dora_indicator, not both")
    if not 0 <= draws_left <= 18:
        raise ValueError("draws_left must be 0-18")
    kinds = [t for t, c in enumerate(parse(dora or indicator)[0]) for _ in range(c)]
    indicators = [INDICATOR_FOR[t] for t in kinds] if dora else kinds
    doras = [next_tile(t) for t in indicators]
    seen = parse(visible)[0]
    avail = [4 - seen[t] - indicators.count(t) for t in range(34)]
    for t in range(34):
        if have[t] + called[t] > avail[t]:
            raise ValueError(f"more than four {name(t)} between hand, melds, visible "
                             "and indicator")
    base_note = {"hand": show(have), "dora": [name(t) for t in doras],
                 "seat_wind": HONORS[seat], "round_wind": HONORS[rnd]}
    if called_sets:
        base_note["melds"] = [show([3 * (t == first) if kind == "pon" else
                                    int(first <= t < first + 3) for t in range(34)])
                              for kind, first in called_sets]
    # From here on, have is the whole hand, so n is 13 or 14 again.
    have = [h + c for h, c in zip(have, called)]
    n += locked
    reds = reds | called_reds
    can_riichi = can_riichi and not called_sets
    ctx = (reds, indicators, rnd, seat, can_riichi, called_sets, red_fives)
    values = sorted({4, 5, 6, rnd, seat})
    double_wind = rnd if rnd == seat else None
    basics = [((),) * 4, "pairs", "orphans"]
    if called_sets:
        shape = lock(basics[0], called_sets)
        if distance(have, avail, shape) == 0:       # complete, but is there a yaku?
            won = [x for t in range(34) if have[t] > called[t]
                   if (x := score(have, t, False, *ctx))]
            if won:
                low = min(won, key=lambda x: (x["base"], x["han"]))
                return base_note | {"already_complete": True, "score": describe(have, low)}
        # "any four sets and a pair" can't win once open, so only count real yaku
        basics = [r for label, route, han, pinfu in routes(values, [], double_wind)
                  if open_han(label, han, pinfu) and (r := lock(route, called_sets))]
    near = min(distance(have, avail, r) for r in basics)
    if near == 99:
        return base_note | {"routes": [], "note": "No yaku is possible with these calls."}
    if near == 0 and not called_sets:
        return base_note | {"already_complete": True, "score": example(
            have, avail, next(r for r in basics if distance(have, avail, r) == 0),
            doras, *ctx)}

    future = Future(have, avail, draws_left)
    goals = []
    for label, route, yaku_han, pinfu in routes(values, doras, double_wind):
        route = lock(route, called_sets)
        if called_sets:
            yaku_han = open_han(label, yaku_han, pinfu)
        if route is None or yaku_han is None:
            continue
        han = yaku_han + can_riichi
        if not yaku_han and not can_riichi or label.startswith("any hand +") and not can_riichi:
            continue
        # least fu a closed hand of this kind can have
        if called_sets:
            ron_fu = tsumo_fu = 30
        else:
            ron_fu, tsumo_fu = (25, 25) if route == "pairs" else (30, 20) if pinfu else (40, 30)
        yakuman = yaku_han >= 13
        ron = base_points(han, ron_fu, yakuman)
        tsumo = base_points(han + (not called_sets), tsumo_fu, yakuman)  # closed tsumo: +1 han
        passes = {h: judge(tsumo if h == "tsumo" else ron, h) for h in HOWS} if judge else None
        weight = sum(WIN_SHARE[h] for h in HOWS if passes[h]) if judge else ron / 2000
        if not weight:
            continue
        if distance(have, avail, route) > near + 3:
            continue
        hit = future.reached(route)
        goals.append((hit.mean() * weight, weight, label, route, hit.mean(), passes, pinfu,
                      "yakuman" if yakuman else f"{han} han"))
    goals.sort(key=lambda g: -g[0])
    if not goals or not goals[0][0]:
        return base_note | {"routes": [], "note": "No route reached in the simulation. "
                            "Try more draws_left, or play for a smaller goal."}

    shortlist = [g for g in goals if g[0] > goals[0][0] / 50][:40]

    def index(future, tile=None, change=0):
        """Average best result over all good routes, on the same luck."""
        out = np.zeros(len(future.s))
        for g in shortlist:
            np.maximum(out, future.reached(g[3], tile, change) * g[1], out=out)
        return float(out.mean())

    now = index(future)
    cuts = sorted(((index(future, t, -1), -doras.count(t), t) for t in range(34) if have[t] > called[t]),
                  key=lambda x: (-x[0], -x[1], x[2]))
    out = base_note | {"best_cuts" if n == 14 else "first_to_let_go": [
        {"tile": name(t), "keeps_percent_of_chances": round(100 * v / now)}
        for v, _, t in cuts[:5]]}
    if n == 13:
        small = Future(have, avail, draws_left, samples=5000)   # rougher but much faster
        now = index(small) or 1
        adds = sorted(((index(small, t, 1), t) for t in range(34) if avail[t] > have[t]), reverse=True)
        out["best_draws"] = [{"tile": name(t), "left": avail[t] - have[t],
                              "times_better": round(v / now, 1)} for v, t in adds[:8]]
    # Plain speed, ignoring value: shows what chasing the bigger hand costs.
    speed = [r for r in basics if distance(have, avail, r) <= near + 1] if called_sets \
        else min(basics, key=lambda r: distance(have, avail, r))
    out["fastest_finish_any_value"] = {"tiles_needed": near} | (
        {"draws": " ".join(name(t) for t in draws(have, avail, speed))} if n == 13 else
        {"cuts": [{"cut": name(t), "tiles_that_help": sum(g.values()),
                   "draws": " ".join(name(k) for k in g)}
                  for t, g in discards(have, avail, speed, doras, called)[:3]]})
    out["routes"], shown = [], set()
    for _, _, label, route, chance, passes, pinfu, han in goals:
        if chance < .001 or len(shown) == top:
            break
        ex = example(have, avail, route, doras, *ctx, pinfu=bool(pinfu), called=called)
        if not ex or ex["tiles"] in shown:
            continue
        shown.add(ex["tiles"])
        got = draws(have, avail, route)
        item = {"aim_for": label, "guaranteed": f"at least {han}" if han != "yakuman" else han,
                "tiles_needed": distance(have, avail, route),
                "best_case_chance_percent": round(100 * float(chance), 1)}
        if judge:
            item["passes_rival"] = passes
        if n == 13:
            item["draws_that_help"] = " ".join(name(t) for t in got)
        else:
            item["cuts"] = [{"cut": name(t), "tiles_that_help": sum(g.values()),
                             "draws": " ".join(name(k) for k in g)}
                            for t, g in discards(have, avail, route, doras, called)[:3]]
        out["routes"].append(item | {"example_finish": ex})
    if called_sets:
        hand_type = "Open hand, so no riichi. Open tanyao (kuitan) counts"
        extra = ("Doesn't check kuikae, so a cut right after a call may not be allowed. "
                 if n == 14 else "")
    else:
        hand_type = "Closed hand, " + ("riichi declared" if can_riichi
                                       else "no riichi (under 1000 points)")
        hand_type += ", no ippatsu or ura dora"
        extra = "Pinfu needs a two-sided wait. "
    out["assumes"] = (f"{hand_type}, {draws_left} draws left. Chances assume "
                      "perfect foresight, so use them to compare, not predict; gaps under "
                      f"about 5 points are noise. {extra}Ignores danger from opponents."
                      + ("" if red_fives else " No red fives."))
    return out
