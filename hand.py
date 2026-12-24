"""Plan a closed riichi hand by measuring its distance to finished hands.

A finished hand is 4 sets + a pair, so each suit can be tabulated on its own:
every way to hold 0-4 sets and maybe a pair (about 48,000 rows). A "route" is a
yaku written as filters on those tables. The route's distance is 14 minus the
most tiles any allowed finished hand shares with yours. This is exact.
"""
import re
from functools import lru_cache, partial
from itertools import combinations, combinations_with_replacement, product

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


def show(counts, reds=()):
    out = ""
    for s in range(4):
        nums = "".join(str(i + 1) * counts[s * 9 + i] for i in range(9 if s < 3 else 7))
        if s in reds:
            nums = nums.replace("5", "0", 1)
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

    Each meld is (kind, its lowest tile). 7777z is an open kan, [7777z] a closed one.
    """
    groups = [g for g in re.split(r"[\s,]+", text.lower()) if g]
    if len(groups) > 4:
        raise ValueError(f"that's {len(groups)} melds; a hand has at most 4")
    melds, reds = [], set()
    for g in groups:
        if not re.fullmatch(r"\d{3,4}[mpsz]|\[\d{4}[mpsz]\]", g):
            raise ValueError(f"can't read meld {g!r}; write each as 3 tiles of one suit "
                             "(4 for a kan), separated by spaces, like 777z 234s. Only a "
                             "closed kan goes in brackets, like [7777z]")
        counts, red = parse(g.strip("[]"))
        tiles = [t for t, c in enumerate(counts) for _ in range(c)]
        first, same = tiles[0], len(set(tiles)) == 1
        if len(tiles) == 4:
            if not same:
                raise ValueError(f"{g!r} has 4 tiles; a pon or chi has 3, and a kan is "
                                 "four of the same")
            kind = "closed kan" if g[0] == "[" else "kan"
        elif same:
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


def set_tiles(kind, first):
    """The three tiles a meld fills a set with. A kan's fourth is extra."""
    return (first, first + 1, first + 2) if kind == "chi" else (first,) * 3


def kan_tiles(called_sets):
    return [first for kind, first in called_sets if "kan" in kind]


def show_meld(kind, first):
    text = show([(set_tiles(kind, first) + (first,) * ("kan" in kind)).count(t)
                 for t in range(34)])
    return f"[{text}]" if kind == "closed kan" else text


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

    def ends(combo, pair):
        return ([pair in (0, 8)] if pair >= 0 else []) + [
            i in (0, 8) if k == "t" else i in (0, 6) for k, i in combo]
    ok = {
        "none": lambda combo, pair: not combo and pair < 0,
        "simple": lambda combo, pair: not honor and not any(ends(combo, pair)),
        "runs": lambda combo, pair: all(k == "r" for k, _ in combo),
        "trips": lambda combo, pair: all(k == "t" for k, _ in combo),
        "outside": lambda combo, pair: honor or all(ends(combo, pair)),
        "pair_not": lambda combo, pair: pair not in arg[0],
        "has": lambda combo, pair: all(combo.count(x) >= arg[0].count(x) for x in arg[0]),
        "pair_is": lambda combo, pair: pair == arg[0],
        "triplets": lambda combo, pair: sum(k == "t" for k, _ in combo) >= arg[0],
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


def must_pair(route):
    """Tiles a seven pairs route has to include: 'pairs 4 13' -> [4, 13]."""
    return [int(t) for t in route.split()[1:]]


def distance(have, avail, route):
    """Tiles still needed to finish this route (99 = impossible).

    A list of routes means whichever of them is closest.
    """
    if isinstance(route, list):
        return min((distance(have, avail, r) for r in route), default=99)
    if route == "orphans":
        if any(avail[t] < 1 for t in ORPHANS) or all(avail[t] < 2 for t in ORPHANS):
            return 99
        return 14 - sum(have[t] > 0 for t in ORPHANS) - any(have[t] > 1 for t in ORPHANS)
    if isinstance(route, str):                      # seven pairs
        need = must_pair(route)
        got = [min(h, 2) if a >= 2 else -99 for h, a in zip(have, avail)]
        rest = sorted((got[t] for t in range(34) if t not in need), reverse=True)
        return min(99, 14 - sum(got[t] for t in need) - sum(rest[:7 - len(need)]))
    h, a = cut(have), cut(avail)
    total = sum(best(s == 3, h[s], a[s], route[s])[SPLITS[:, s]] for s in range(4))
    return min(99, 14 - int(total.max()))


def examples(have, avail, route, dora, limit=16):
    """Concrete finished hands at the route's best distance, most dora first."""
    if route == "orphans":
        p = max(ORPHANS, key=lambda t: (have[t] > 1, avail[t]))
        return [[(t in ORPHANS) + (t == p) for t in range(34)]]
    if isinstance(route, str):
        need = must_pair(route)
        ts = sorted((t for t in range(34) if avail[t] >= 2), key=lambda t: (
            t in need, min(have[t], 2), dora.count(t), avail[t] - have[t]))[-7:]
        return [[2 * (t in ts) for t in range(34)]]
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
def routes(value_tiles, dora, double_wind=None, reds=(), kans=(), open_triplets=()):
    """(name, filters per suit, guaranteed han without riichi, is it pinfu).

    Han are for a closed hand; open_han() adjusts them. Sanankou is the exception to
    "guaranteed": its 2 han are only sure by tsumo, and plan() treats it that way.
    kans and open_triplets (the called ones) are tiles I already hold as sets.
    """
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
         ("toitoi", (trips,) * 4, 4, 0), ("chanta", (outside,) * 3 + (E,), 2, 0),
         ("junchan", (outside,) * 3 + (N,), 3, 0),
         ("daisangen", (E,) * 3 + (has(("t", 4), ("t", 5), ("t", 6)),), 13, 0),
         ("chiitoitsu", "pairs", 2, 0), ("kokushi musou", "orphans", 13, 0)]
    for d in (4, 5, 6):
        two = [("t", x) for x in (4, 5, 6) if x != d]
        r.append(("shousangen", (E,) * 3 + (has(*two) + (("pair_is", d),),), 4, 0))
    for v in value_tiles:
        hv, label = has(("t", v)), f"yakuhai {HONORS[v]}"
        r += [(label, (E,) * 3 + (hv,), han(v), 0),
              (f"toitoi + {label}", (trips,) * 3 + (hv,), 4 + han(v), 0)]
        r += [(f"honitsu ({suits[s]}) + {label}", only(s, E, N, hv), 3 + han(v), 0)
              for s in range(3)]
        r += [(f"{label} + {HONORS[w]}", (E,) * 3 + (has(("t", v), ("t", w)),),
               han(v) + han(w), 0) for w in value_tiles if w > v]
    r.append(("daisuushii", (E,) * 3 + (has(*(("t", w) for w in range(4))),), 13, 0))
    for w in range(4):
        three = has(*(("t", x) for x in range(4) if x != w))
        r.append(("shousuushii", (E,) * 3 + (three + (("pair_is", w),),), 13, 0))
    for i in range(9):
        same = has(("t", i))
        r += [(f"sanshoku doukou {i+1}", (same,) * 3 + (E,), 2, 0),
              (f"sanshoku doukou {i+1} + toitoi", (same + trips,) * 3 + (trips,), 6, 0)]
    if len(kans) >= 3:
        r.append(("sankantsu", (E,) * 4, 2, 0) if len(kans) == 3 else
                 ("suukantsu", (E,) * 4, 13, 0))
    for split in product(range(4), repeat=4):       # three concealed triplets, in any suits
        if sum(split) == 3:
            need = [n + sum(t // 9 == s for t in open_triplets) for s, n in enumerate(split)]
            r.append(("sanankou", tuple((("triplets", n),) if n else E for n in need), 2, 0))
    full = has(("r", 0), ("r", 3), ("r", 6))
    for s, suit in enumerate(suits):
        r += [(f"honitsu ({suit})", only(s, E, N), 3, 0),
              (f"chinitsu ({suit})", only(s, E, N, N), 6, 0),
              (f"honitsu ({suit}) + toitoi", only(s, trips, N, trips), 7, 0),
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
                held = 4 if n == 3 and d in kans else n     # a kan holds a fourth
                out.append((f"{label} + {held}x {name(d)} dora", tuple(x),
                            h + held * dora.count(d), pin))
    for s in sorted(reds):                          # same again, but keeping a red five I hold
        for label, route, h, pin in list(out):
            if not isinstance(route, str):
                x = list(route)
                x[s] = x[s] + (("dora", 4, 1),)
                out.append((f"{label} + red 5{'mps'[s]}", tuple(x), h + 1, pin))
    # Seven pairs holds exactly two of a tile, so a dora pair is worth 2 per indicator.
    fives = {s * 9 + 4: f" + red 5{'mps'[s]}" for s in reds}
    bonus = sorted(set(dora) | set(fives))
    for n in range(1, min(len(bonus), 7) + 1):
        for ts in combinations(bonus, n):
            label = "chiitoitsu" + "".join(f" + 2x {name(t)} dora" for t in ts if t in dora)
            out.append((label + "".join(fives.get(t, "") for t in ts),
                        "pairs " + " ".join(map(str, ts)),
                        2 + sum(2 * dora.count(t) + (t in fives) for t in ts), 0))
    return out


def lock(route, called_sets):
    """The same route, but it must contain my called sets. None if it can't."""
    if not called_sets:
        return route
    if isinstance(route, str):                      # seven pairs and orphans need a closed hand
        return None
    out = list(route)
    for s in range(4):                              # one filter per suit, so twins count twice
        sets = tuple(("r" if kind == "chi" else "t", first % 9)
                     for kind, first in called_sets if first // 9 == s)
        if sets:
            out[s] += (("has", sets),)
    return tuple(out)


# Han lost once a set is called. A closed toitoi has four concealed triplets, so it
# always includes sanankou; an open one doesn't have to.
CHEAPER_OPEN = {"honitsu": 1, "chinitsu": 1, "ittsu": 1, "sanshoku": 1, "chanta": 1,
                "junchan": 1, "toitoi": 2}


def open_han(label, han, pinfu):
    """What a route guarantees after a call. None if it can no longer win.

    No pinfu or iipeikou, and dora alone ("any hand") is not a yaku. Seven pairs
    and orphans are already removed by lock().
    """
    if pinfu or "iipeikou" in label or label.startswith("any hand"):
        return None
    return han - sum(CHEAPER_OPEN.get(part.split()[0], 0) for part in label.split(" + ")
                     if "doukou" not in part)


def least_fu(called_sets, is_open, tsumo):
    """The least fu a hand holding these melds can score (not pinfu or seven pairs)."""
    fu = 0
    for kind, first in called_sets:
        ends = first >= 27 or first % 9 in (0, 8)
        fu += {"chi": 0, "pon": 2, "kan": 8, "closed kan": 16}[kind] * (2 if ends else 1)
    if tsumo:
        fu += 22
    else:                       # a closed ron adds 10, and is never a bare 30 unless pinfu
        fu = 20 + fu if is_open else 30 + max(fu, 2)
    return max(30, -(-fu // 10) * 10)


# ---------- scoring ----------
def score(target, win, tsumo, reds, indicators, rnd, seat, riichi, called_sets=(),
          red_fives=True):
    """Score 14 tiles, where a kan in called_sets counts as three of them."""
    kans = kan_tiles(called_sets)
    target = [c + (t in kans) for t, c in enumerate(target)]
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
    if len(ids) != 14 + len(kans):
        return None
    melds, used = [], set()
    for kind, first in called_sets:
        tiles = []
        for t in set_tiles(kind, first) + (first,) * ("kan" in kind):
            tiles.append(min(i for i in ids if i // 4 == t and i not in used))
            used.add(tiles[-1])
        melds.append(Meld({"pon": Meld.PON, "chi": Meld.CHI}.get(kind, Meld.KAN), tiles=tiles,
                          opened=kind != "closed kan"))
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
    return {"tiles": show(target), "han": res.han, "fu": res.fu, "yakuman": yakuman,
            "base": base_points(res.han, res.fu, yakuman), "yaku": [str(y) for y in res.yaku]}


def example(have, avail, route, dora, *ctx, pinfu=False, called=(0,) * 34):
    """One nearest finished hand with its real score."""
    for target in examples(have, avail, route, dora):
        wins = [t for t in range(34) if target[t] > have[t]] or \
               [t for t in range(34) if target[t] > called[t]]
        got = [x for w in wins if (x := score(target, w, False, *ctx))]
        if got:
            pick = max if pinfu else min                # pinfu: show the two-sided wait
            return describe(pick(got, key=lambda x: (x["base"], x["han"])))
    return None


def describe(scored):
    return {"tiles": scored["tiles"], "yaku": scored["yaku"], "worth_by_ron":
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

    def fit(self, s, tile, change):
        """Which table rows fit inside which distinct suit holdings, as packed bits."""
        c = self.s[:, s * 9:s * 9 + 9].copy()
        if tile is not None:
            c[:, tile % 9] += change
        t = (HONOR if s == 3 else SUIT)[0]
        _, first, back = np.unique(c @ 6 ** np.arange(c.shape[1]), return_index=True,
                                   return_inverse=True)
        uniq = c[first]
        rows = np.flatnonzero((t <= c.max(0)).all(1))
        ok = None
        for j in range(t.shape[1]):
            enough = np.packbits(uniq[None, :, j] >= np.arange(5)[:, None], axis=1)
            fits = enough[t[rows, j]]               # [row, holding]: enough of tile j?
            ok = fits if ok is None else ok & fits
        keep = ok.any(1)
        return rows[keep], ok[keep], back.ravel(), len(uniq)

    def suit(self, s, conds, tile, change):
        """For each group, which samples can supply it from this suit: packed bits or None."""
        tile = tile if tile is not None and tile // 9 == s else None
        key = (s, tile, change if tile is not None else 0)
        if key + (conds,) in self.memo:
            return self.memo[key + (conds,)]
        if key not in self.fits:
            self.fits[key] = self.fit(*key)
        rows, ok, back, n = self.fits[key]
        m = mask(s == 3, conds)[rows]
        rows, ok, out = rows[m], ok[m], []
        edges = [*np.searchsorted(rows, STARTS[s == 3]), len(rows)]     # rows are in group order
        for lo, hi in zip(edges, edges[1:]):
            out.append(np.packbits(np.unpackbits(np.bitwise_or.reduce(ok[lo:hi]), count=n)[back])
                       if hi > lo else None)
        self.memo[key + (conds,)] = out
        return out

    def reached(self, route, tile=None, change=0):
        if isinstance(route, str):
            c = self.s.copy()
            if tile is not None:
                c[:, tile] += change
            if route == "orphans":
                return (c[:, ORPHANS] > 0).all(1) & (c[:, ORPHANS] > 1).any(1)
            return ((c >= 2).sum(1) >= 7) & (c[:, must_pair(route)] >= 2).all(1)
        p = [self.suit(s, route[s], tile, change) for s in range(4)]
        some = [np.array([x is not None for x in q]) for q in p]
        out = np.zeros((len(self.s) + 7) // 8, np.uint8)
        for a, b, c, d in SPLITS[np.all([some[s][SPLITS[:, s]] for s in range(4)], 0)].tolist():
            out |= p[0][a] & p[1][b] & p[2][c] & p[3][d]
        return np.unpackbits(out, count=len(self.s)).view(bool)


# ---------- advice ----------
def keiten_distance(have, avail, route, kans=()):
    """Like distance(), but the last tile may be one that is all gone.

    A hand waiting on tiles that others have used up can't win, but it is still
    tenpai at ryuukyoku. So 1 or less means tenpai. Waiting on a tile I hold all
    four of, or kanned myself, doesn't count.
    """
    low = distance(have, avail, route)
    for t in range(34):
        if low > 1 and avail[t] < 4 - (t in kans):
            more = list(avail)
            more[t] += 1
            low = min(low, distance(have, more, route))
    return low


def draws(have, avail, route, distance=distance):
    now, got = distance(have, avail, route), {}
    for t in range(34):
        if avail[t] > have[t]:
            have[t] += 1
            if distance(have, avail, route) < now:
                got[t] = avail[t] - have[t] + 1
            have[t] -= 1
    return got


def waits(have, shapes, kans=()):
    """Tiles that finish the shape, even with no yaku or none left: what furiten checks."""
    full = [4 - (t in kans) for t in range(34)]
    return [t for t in range(34) if have[t] < full[t] and
            distance([h + (k == t) for k, h in enumerate(have)], full, shapes) == 0]


def discards(have, avail, route, dora, called=(0,) * 34, lone_reds=(), distance=distance):
    """Cuts that keep the route closest, widest draw first. Called tiles stay.

    A red five with no plain five beside it goes only if nothing else will do.
    """
    opts = []
    for t in range(34):
        if have[t] > called[t]:
            have[t] -= 1
            opts.append((distance(have, avail, route), t))
            have[t] += 1
    low, out = min(opts)[0], []
    best_cuts = [t for d, t in opts if d == low]
    for t in [t for t in best_cuts if t not in lone_reds] or best_cuts:
        have[t] -= 1
        a = list(avail)
        a[t] -= 1                                   # the cut tile is gone
        got = draws(have, a, route, distance)
        have[t] += 1
        out.append((t, got))
    out.sort(key=lambda x: (-sum(x[1].values()), dora.count(x[0]), x[0]))
    return out


# Rough share of wins by type, used only to weigh routes: a hand that passes by
# any win beats one that needs tsumo or a direct hit.
WIN_SHARE = {"ron_from_anyone_else": .4, "ron_from_rival": .2, "tsumo": .4}


def read_dora(dora, indicator):
    """The indicator tiles, given either the dora themselves or the indicators."""
    if dora and indicator:
        raise ValueError("give dora or dora_indicator, not both")
    kinds = [t for t, c in enumerate(parse(dora or indicator)[0]) for _ in range(c)]
    return [INDICATOR_FOR[t] for t in kinds] if dora else kinds


def plan(hand, dora, indicator, rnd, seat, visible, judge=None, can_riichi=True,
         draws_left=12, top=5, melds="", red_fives=True, goal="passes_rival",
         forbid=(), quick=False, my_discards="", value=None):
    """The advice behind plan_hand.

    forbid: tiles I may not cut this turn. quick: fewer samples and no best_draws,
    but adds "worth", the average result over all futures, to compare positions.
    value: how much a win is worth in placement, as (gain, what to show). With it,
    routes are ranked by that gain instead of by whether they reach the goal.
    """
    if not red_fives and "0" in hand + melds + dora + indicator + visible + my_discards:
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
        for t in set_tiles(kind, first):
            called[t] += 1
    kans = kan_tiles(called_sets)
    is_open = any(kind != "closed kan" for kind, _ in called_sets)
    if not 0 <= draws_left <= 18:
        raise ValueError("draws_left must be 0-18")
    indicators = read_dora(dora, indicator)
    doras = [next_tile(t) for t in indicators]
    mine = parse(my_discards)[0]
    seen = [a + b for a, b in zip(parse(visible)[0], mine)]
    # A kan's fourth tile fills no set, so for building hands it is gone too.
    avail = [4 - seen[t] - indicators.count(t) - kans.count(t) for t in range(34)]
    for t in range(34):
        if have[t] + called[t] > avail[t]:
            raise ValueError(f"more than four {name(t)} between hand, melds, visible, "
                             "my_discards, and indicator")
    # Cuts never cost a red five by accident: with a plain one beside it, cut that.
    held = {s * 9 + 4 for s in reds}
    lone_reds = {t for t in held if have[t] == 1}

    def cut_tile(key, t):
        red = f"0{name(t)[1]}"
        out = {key: red} if t in lone_reds else \
            {key: name(t)} | ({"keep": red} if t in held else {})
        return out | ({"furiten": True} if makes_furiten(t) else {})

    base_note = {"hand": show(have, reds), "dora": [name(t) for t in doras],
                 "seat_wind": HONORS[seat], "round_wind": HONORS[rnd]}
    if called_sets:
        base_note["melds"] = [show_meld(*m) for m in called_sets]
    # From here on, have is the whole hand, so n is 13 or 14 again.
    have = [h + c for h, c in zip(have, called)]
    n += locked
    reds = reds | called_reds
    if red_fives:
        reds = reds | {t // 9 for t in (4, 13, 22) if have[t] == 4 or t in kans}
    fixed = [have[t] if t in forbid else called[t] for t in range(34)]      # can't be cut
    can_riichi = can_riichi and not is_open
    ctx = (reds, indicators, rnd, seat, can_riichi, called_sets, red_fives)
    values = sorted({4, 5, 6, rnd, seat})
    double_wind = rnd if rnd == seat else None
    basics = [((),) * 4, "pairs", "orphans"]
    if called_sets and not is_open:
        basics = [lock(basics[0], called_sets)]
    if is_open:
        shape = lock(basics[0], called_sets)
        if distance(have, avail, shape) == 0:       # complete, but is there a yaku?
            won = [x for t in range(34) if have[t] > called[t]
                   if (x := score(have, t, False, *ctx))]
            if won:
                low = min(won, key=lambda x: (x["base"], x["han"]))
                return base_note | {"already_complete": True, "score": describe(low)}
        # "any four sets and a pair" can't win once open, so only count real yaku
        basics = [r for label, route, han, pinfu in routes(values, [], double_wind, kans=kans)
                  if open_han(label, han, pinfu) and label != "sanankou"
                  and (r := lock(route, called_sets))]
    near = min(distance(have, avail, r) for r in basics)
    # Tenpai at ryuukyoku needs only a shape, so any four sets and a pair will do.
    shapes = [r for r in (lock(x, called_sets) for x in (((),) * 4, "pairs", "orphans")) if r]
    to_tenpai = partial(keiten_distance, kans=kans)

    @lru_cache(None)
    def makes_furiten(t):
        """Would cutting t leave me tenpai on a tile I've discarded, t included?"""
        rest = [h - (k == t) for k, h in enumerate(have)]
        return any(mine[w] or w == t for w in waits(rest, shapes, kans))

    furiten = [w for w in waits(have, shapes, kans) if mine[w]] if n == 13 else []
    if furiten:
        base_note["furiten"] = ("I'm tenpai but have discarded " + " ".join(map(name, furiten))
                                + ", so I can't ron with this wait. Tsumo still wins.")
    away = max(0, to_tenpai(have, avail, shapes) - 1)
    keiten = {"ryuukyoku": {"tiles_from_tenpai": away} | (
        {"cuts": [cut_tile("cut", t) for t, _ in discards(
            have, avail, shapes, doras, fixed, lone_reds, to_tenpai)[:5]]} if n == 14 else
        {"draws_that_help": " ".join(name(t) for t in draws(have, avail, shapes, to_tenpai))}
        if away else {}) | {"note": "Any tenpai shape counts here, even with no yaku or a dead "
                            "wait, so calling for it is fine. Riichi would cost 1000."}}
    if near == 99:
        return base_note | keiten | {"routes": [], "note": "No yaku is possible with these "
                                     "calls, so aim for tenpai at ryuukyoku."}
    if near == 0 and not is_open:
        return base_note | {"already_complete": True, "score": example(
            have, avail, next(r for r in basics if distance(have, avail, r) == 0),
            doras, *ctx, called=called)}

    # Plain speed, ignoring value: shows what chasing the bigger hand costs.
    speed = [r for r in basics if distance(have, avail, r) <= near + 1] if is_open \
        else min(basics, key=lambda r: distance(have, avail, r))
    fastest = {"tiles_needed": near} | (
        {"draws": " ".join(name(t) for t in draws(have, avail, speed))} if n == 13 else
        {"cuts": [cut_tile("cut", t) | {"tiles_that_help": sum(g.values()),
                                        "draws": " ".join(name(k) for k in g)}
                  for t, g in discards(have, avail, speed, doras, fixed, lone_reds)[:3]]})

    future = Future(have, avail, draws_left, samples=5000 if quick else 20000)
    candidates = []
    for label, route, yaku_han, pinfu in routes(
            values, doras, double_wind, reds, kans,
            [first for kind, first in called_sets if kind in ("pon", "kan")]):
        route = lock(route, called_sets)
        if is_open:
            yaku_han = open_han(label, yaku_han, pinfu)
        if route is None or yaku_han is None:
            continue
        han = yaku_han + can_riichi
        if not yaku_han and not can_riichi or label.startswith("any hand +") and not can_riichi:
            continue
        if label.startswith("chiitoitsu"):
            ron_fu = tsumo_fu = 25
        elif pinfu:
            ron_fu, tsumo_fu = 30, 20
        else:
            ron_fu, tsumo_fu = (least_fu(called_sets, is_open, t) for t in (False, True))
        away_now = distance(have, avail, route)
        if away_now > near + 3:
            continue
        yakuman = yaku_han >= 13
        tsumo = base_points(han + (not is_open), tsumo_fu, yakuman)  # closed tsumo: +1 han
        if not is_open and "toitoi" in label:
            tsumo = base_points(13, tsumo_fu, True)             # always suuankou
        # A ron can finish one of the three triplets, and then it isn't sanankou.
        sanankou = label.startswith("sanankou")
        no_ron = sanankou and not can_riichi or bool(furiten) and away_now == 1
        ron = 0 if no_ron and sanankou else base_points(han - 2 * sanankou, ron_fu,
                                                        yakuman and not sanankou)
        paid_by_pao = label.startswith(("daisangen", "daisuushii"))
        passes = {h: (h == "tsumo" or not no_ron) and
                  judge(tsumo if h == "tsumo" else ron, h, paid_by_pao)
                  for h in HOWS} if judge else None
        wins = {h: value(tsumo if h == "tsumo" else ron, h, paid_by_pao)
                for h in HOWS if h == "tsumo" or not no_ron} if value else None
        candidates.append((ron, label, route, passes, pinfu, "yakuman" if yakuman else
                           f"{han} han" + " by tsumo" * sanankou, wins))

    def rank(must_pass):
        goals = []
        for ron, label, route, passes, pinfu, han, wins in candidates:
            if wins is not None:
                weight = sum(WIN_SHARE[h] * gain for h, (gain, _) in wins.items())
            else:
                weight = sum(WIN_SHARE[h] for h in HOWS if passes[h]) if must_pass \
                    else ron / 2000
            if weight:
                chance = future.reached(route).mean()
                goals.append((chance * weight, weight, label, route, chance, passes, pinfu, han,
                              wins))
        return sorted(goals, key=lambda g: -g[0])

    goals = rank(must_pass=bool(judge))
    falls_short = bool(judge) and not value and not any(g[4] >= .001 for g in goals)
    if falls_short:
        goals = rank(must_pass=False)
    if not goals or not goals[0][0]:
        return base_note | keiten | {"fastest_finish_any_value": fastest, "routes": [], "note":
                            "No route was reached in the simulation. Try more draws_left."}

    shortlist = [g for g in goals if g[0] > goals[0][0] / 50][:40]

    def index(future, tile=None, change=0):
        """Average best result over all good routes, on the same luck."""
        out = np.zeros(len(future.s))
        for g in shortlist:
            if change < 0 and tile in lone_reds and f"red {name(tile)}" in g[2]:
                continue                            # that red five is gone for good
            np.maximum(out, future.reached(g[3], tile, change) * g[1], out=out)
        return float(out.mean())

    now = index(future)
    # A lone red five must beat the other cuts by more than noise (5 points).
    cuts = sorted(((index(future, t, -1), -doras.count(t), t) for t in range(34)
                   if have[t] > fixed[t]),
                  key=lambda x: (-x[0] + .05 * now * (x[2] in lone_reds), -x[1], x[2]))
    out = base_note | {"best_cuts" if n == 14 else "first_to_let_go": [
        cut_tile("tile", t) | {"keeps_percent_of_chances": round(100 * v / now)}
        for v, _, t in cuts[:5]]}
    if quick:
        out["worth"] = 0 if falls_short else cuts[0][0] if n == 14 else now
    elif n == 13:
        small = Future(have, avail, draws_left, samples=5000)   # rougher but much faster
        now = index(small) or 1
        adds = sorted(((index(small, t, 1), t) for t in range(34) if avail[t] > have[t]),
                      reverse=True)
        out["best_draws"] = [{"tile": name(t), "left": avail[t] - have[t],
                              "times_better": round(v / now, 1)} for v, t in adds[:8]]
    out["fastest_finish_any_value"] = fastest
    if falls_short:
        aim, verb = (("pass the rival", "pass") if goal == "passes_rival" else
                     ("leave last place", "do it"))
        out["note"] = (f"No hand big enough to {aim} is within reach, so none of these routes "
                       f"is guaranteed to {verb}. They are the best hands from here.")
    out["routes"], shown = [], set()
    for _, _, label, route, chance, passes, pinfu, han, wins in goals:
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
            item[goal] = passes
        if wins:
            item["if_i_win"] = {h: shown_as for h, (_, shown_as) in wins.items()}
        if n == 13:
            item["draws_that_help"] = " ".join(name(t) for t in got)
        else:
            item["cuts"] = [cut_tile("cut", t) | {"tiles_that_help": sum(g.values()),
                                                  "draws": " ".join(name(k) for k in g)}
                            for t, g in discards(have, avail, route, doras, fixed,
                                                 lone_reds)[:3]]
        out["routes"].append(item | {"example_finish": ex})
    out |= keiten
    if is_open:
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


# ---------- calling ----------
def possible_calls(have, tile, from_left):
    """Every (name, my tiles used, tiles I may not cut next) for a discard."""
    calls = []
    if have[tile] >= 2:
        calls.append(("pon", [tile] * 2, {tile}))
    if have[tile] >= 3:
        calls.append(("kan", [tile] * 3, set()))
    for low in range(tile - 2, tile + 1) if from_left and tile < 27 else ():
        run = [low, low + 1, low + 2]
        if low < 0 or low // 9 != tile // 9 or low % 9 > 6:
            continue
        mine = [t for t in run if t != tile]
        if all(have[t] for t in mine):
            # Kuikae: not the called tile, nor the one completing the same run's other end
            other = {low: low + 3, low + 2: low - 1}.get(tile)
            swap = {other} if other is not None and other // 9 == low // 9 else set()
            calls.append(("chi", mine, {tile} | swap))
    return calls


def ron_advice(have, reds, x, called_sets, ctx, mine):
    """(advice, why, score) if the discard x wins, else None."""
    target = [h + (t == x) for t, h in enumerate(have)]
    for m in called_sets:
        for t in set_tiles(*m):
            target[t] += 1
    won = score(target, x, False, reds, read_dora(ctx["dora"], ctx["indicator"]), ctx["rnd"],
                ctx["seat"], False, called_sets, ctx["red_fives"])
    if not won:
        return None
    full = [t - (k == x) for k, t in enumerate(target)]
    shapes = [r for r in (lock(s, called_sets) for s in (((),) * 4, "pairs", "orphans")) if r]
    furiten = [w for w in waits(full, shapes, kan_tiles(called_sets)) if mine[w]]
    if furiten:
        return ("skip", "This tile completes the hand, but I've discarded "
                + " ".join(map(name, furiten)) + ", so I'm furiten and can't ron.", None)
    enough = {h: ctx["judge"](won["base"], h) for h in HOWS[:2]} if ctx["judge"] else {}
    shown = describe(won) | ({ctx["goal"]: enough} if enough else {})
    if all(enough.values()):
        return "ron", "This tile wins" + (", and it reaches the goal." if enough else "."), shown
    if any(enough.values()):
        return ("ron if the rival discarded it",
                "This tile wins, but it only reaches the goal off the rival.", shown)
    return ("ron only if this is not the last hand",
            "This tile wins but falls short of the goal. In the last hand that would settle my "
            "place, unless I am dealer.", shown)


def compare_calls(hand, tile, from_left, melds, visible, draws_left, can_riichi,
                  keiten_helps=False, my_discards="", **ctx):
    """Weigh skipping a discard against each way of calling it.

    keiten_helps: would being tenpai at ryuukyoku keep my deal or reach the goal?
    """
    have, reds = parse(hand)
    called_sets, called_reds = parse_melds(melds)
    held = 3 * len(called_sets)
    if sum(have) + held != 13:
        raise ValueError(f"that's {sum(have)} tiles; give the {13 - held} in hand before the call")
    counts, tile_red = parse(tile)
    if sum(counts) != 1:
        raise ValueError("discard must be one tile, like 7z")
    if reds & tile_red:
        raise ValueError("only one red five per suit is supported")
    x = counts.index(1)
    shared = dict(ctx, draws_left=draws_left, quick=True, top=1, my_discards=my_discards)

    def option(label, result):
        out = {"option": label, "worth": round(100 * float(result.get("worth", 0)), 1),
               "tiles_from_tenpai": result["ryuukyoku"]["tiles_from_tenpai"]}
        if "best_cuts" in result:
            out["cut"] = result["best_cuts"][0]["tile"]
        if result["routes"]:
            best = result["routes"][0]
            keep = ("aim_for", "guaranteed", "tiles_needed", ctx["goal"])
            out["best_route"] = {k: best[k] for k in keep if k in best}
        return out

    options = [option("skip", plan(hand, melds=melds, visible=visible + show(counts, tile_red),
                                   can_riichi=can_riichi, **shared))]
    for kind, mine, forbid in possible_calls(have, x, from_left):
        rest = [h - mine.count(t) for t, h in enumerate(have)]
        # A red five goes into the meld: its han is then safe, and the plain one is free.
        used = {t // 9 for t in mine if t in (4, 13, 22)} & reds
        meld = show([mine.count(t) + (t == x) for t in range(34)], used | tile_red)
        if not any(c for t, c in enumerate(rest) if t not in forbid):
            continue                                # nothing left that kuikae lets me cut
        if kind == "kan":                           # a kan draws a replacement tile
            shared_now = shared | {"draws_left": min(18, draws_left + 1)}
        else:
            shared_now = shared | {"forbid": forbid}
        result = plan(show(rest, reds - used), melds=f"{melds} {meld}", visible=visible,
                      can_riichi=can_riichi, **shared_now)
        options.append(option(f"{kind} {meld}", result))

    skip, calls = options[0], sorted(options[1:], key=lambda o: -o["worth"])
    ron = ron_advice(have, reds | tile_red | called_reds, x, called_sets, ctx,
                     parse(my_discards)[0])
    if ron:
        advice, why = ron[:2]
    elif not calls:
        advice, why = "skip", "This tile can't be called."
    elif calls[0]["worth"] > max(1.1 * skip["worth"], skip["worth"] + .5):
        advice, why = calls[0]["option"], "It is worth clearly more than skipping."
    elif skip["worth"] == calls[0]["worth"] == 0:
        near = min(calls, key=lambda o: o["tiles_from_tenpai"])
        if keiten_helps and near["tiles_from_tenpai"] < skip["tiles_from_tenpai"]:
            advice, why = near["option"], ("No win in reach is big enough, but this is closer to "
                                           "tenpai, which would help at ryuukyoku.")
        else:
            advice, why = "skip", ("No win in reach is big enough either way, and calling only "
                                   "makes the hand cheaper.")
    else:
        advice, why = "skip", "Calling is not clearly better, and skipping keeps more options."
    return {"advice": advice, "why": why} | ({"ron": ron[2]} if ron and ron[2] else {}) | {
        "options": [skip, *calls],
        "worth_means": ("best-case chance of a win that reaches the goal, as a percent"
                        if ctx["judge"] else "average points by ron, as a percent of a mangan")
        + "; for comparing options, not predicting",
        "assumes": "Cuts follow kuikae, and I have not declared riichi. Assumes nobody else wins "
                   "first, which favors skipping: lean toward calling late in the hand or when "
                   "someone looks close to winning. Ignores danger from opponents, "
                   "later calls, and the new dora from a kan."}
