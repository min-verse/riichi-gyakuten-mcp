# riichi-gyakuten

A comeback coach for riichi mahjong, as an MCP server. *Gyakuten* (逆転) means turning the game around.

The code does all of the math, and the model only explains the results. It has three tools:

- `comeback`: how big a hand do I need to pass a rival this round, or to get out of last place? If I'm not last, how big a hand can I deal into and stay out of it?
- `plan_hand`: given my tiles, the dora, and the scores, which yaku should I aim for, what should I draw, and what should I cut?
- `should_call`: someone discarded a tile I could take. Should I call pon, chi, or kan, or skip it?

## Install

You need [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer.

```bash
uv sync                  # install dependencies
uv run pytest -q         # run the tests
uv run mcp dev server.py # try the tools in a browser (also needs Node.js)
```

To use it from Claude Code, run this with the full path to your copy:

```bash
claude mcp add riichi-gyakuten -- uv --directory /path/to/riichi-gyakuten-mcp run server.py
```

## Example

> I'm West and 8,000 behind first place. The scores are 33,000, 25,000, 22,000, and 20,000, I'm second, and the fourth player is dealer. My starting hand is 123m779p1z2z3z368s7z and the dora is 2p. What should I aim for?

The model calls `plan_hand` with:

```json
{"hand": "123m779p1z2z3z368s7z", "dora": "2p",
 "scores": [33000, 25000, 22000, 20000], "me": 1, "rival": 0, "dealer": 3}
```

Real output, trimmed to the first three cuts, the first three draws, and the top route, without the `ryuukyoku` part (see below):

```json
{
  "hand": "123m779p368s1237z",
  "dora": ["2p"],
  "seat_wind": "West",
  "round_wind": "South",
  "first_to_let_go": [
    {"tile": "1z", "keeps_percent_of_chances": 82},
    {"tile": "2z", "keeps_percent_of_chances": 81},
    {"tile": "3z", "keeps_percent_of_chances": 81}
  ],
  "best_draws": [
    {"tile": "2p", "left": 4, "times_better": 5.8},
    {"tile": "8p", "left": 4, "times_better": 2.8},
    {"tile": "7z", "left": 3, "times_better": 2.8}
  ],
  "fastest_finish_any_value": {
    "tiles_needed": 5,
    "draws": "5p 6p 7p 8p 9p 1s 2s 3s 4s 5s 7s 1z 2z 3z 7z"
  },
  "routes": [
    {
      "aim_for": "chanta",
      "guaranteed": "at least 3 han",
      "tiles_needed": 6,
      "best_case_chance_percent": 0.9,
      "passes_rival": {"ron_from_anyone_else": false, "ron_from_rival": true, "tsumo": true},
      "draws_that_help": "8p 9p 1s 2s 7s 9s 1z 2z 3z 7z",
      "example_finish": {
        "tiles": "123m789p11122233z",
        "yaku": ["Riichi", "Yakuhai (round wind south)", "Chantai"],
        "worth_by_ron": "4 han 50 fu"
      }
    }
  ],
  "assumes": "Closed hand, riichi declared, no ippatsu or ura dora, 12 draws left. Chances assume perfect foresight, so use them to compare, not predict; gaps under about 5 points are noise. Pinfu needs a two-sided wait. Ignores danger from opponents."
}
```

In plain words: a chanta hand with riichi passes first place by tsumo or by ron off them, but not by ron off anyone else. It is a long shot from this starting hand.

### Being tenpai at a draw (keiten)

`plan_hand` also returns a `ryuukyoku` part: how many tiles you are from tenpai with any shape, what each split of the noten payments does to you and your rival, and whether there is another hand. Set `last_hand` to true in the final hand of the game.

### Avoiding last place

Fourth place is the most costly finish, so both tools can aim at it directly. `comeback` always returns an `avoid_last` part. In `plan_hand`, set `avoid_last` to true to look for hands that leave you ahead of at least one player, instead of passing a chosen rival.

### Uma and expected placement

Pass your `uma` and `rounds_left` (the deals after this one: 0 in South 4, 7 in East 1) to weigh every placement instead of one goal:

- `plan_hand` ranks routes by how much a win improves your final result, and shows your average place and result after each kind of win.
- `comeback` shows where you stand now, and the smallest hands that lift you to each higher place.

In the last hand, the placement after a win is exact, unless you win as dealer without taking first, which means another hand. Earlier in the game, the remaining deals are simulated with four equally strong players.

## Rules assumed

- Four players.
- Open tanyao (kuitan) is allowed.
- One red five per suit (aka-ari). For games without them (aka-nashi), set `red_fives` to false.
- The dealer keeps the deal when tenpai at an exhaustive draw, and tenpai with no yaku (keiten) counts.
- If nobody has 30,000 points after the last hand, there is an extra round. Set `extra_round` to false if you don't play this way.
- Players start with 25,000 points. The first place bonus (oka) is 20,000 points, so set `oka` to 0 if you play without one. There is no default uma.
- No kiriage mangan.
- 13 or more han counts as a yakuman.
- Passing a rival means strictly more points, because rulesets break ties differently. For the same reason, tying for last counts as last.

## Limits

- **Calling advice leans toward skipping.** `should_call` assumes nobody else wins first and that you make no later calls, so give speed more weight late in a hand.
- **How to write melds.** Pass the pon, chi, and kan you already have in `melds`, such as `"777z 234s"`. An open kan is `"7777z"`, and a closed kan goes in brackets, `"[7777z]"`. List another player's kan in `visible` as all four tiles, `"4444s"`, and no route will use that tile.
- **A few yaku are not suggested,** such as ryanpeikou, honroutou, and the rarest yakuman. Kan yaku only appear once you have the kans.
- **Sanankou is only counted by tsumo,** because a ron can finish one of its three triplets.
- **Kuikae is only checked by `should_call`.** `plan_hand` does not know which tile you just called, so its suggested cut right after a call may be illegal.
- **You have to say who is liable for pao.** Set `pao` to the player who fed the call that completed three dragon or four wind sets. They then pay the whole tsumo, or half of a ron off someone else, plus the honba. Rulesets differ on the honba.
- **Furiten needs your discards.** List them in `my_discards`. Temporary furiten, from passing on a winning tile, is not checked.
- **Chances are not predictions.** They assume perfect foresight, so use them only to compare choices. Small gaps are noise.
- **No defense.** It ignores danger from opponents.
- **Expected placement is rough.** The simulated deals use guesses at how often hands are won and how big they are. They ignore riichi sticks, extra rounds, negative scores, and how well each player plays.
- **Uma compares wins, not losses.** It weighs what a win would gain you, not the risk of dealing in on the way.
- **`should_call` does not use uma yet.** It aims to pass one rival or to avoid last place.
- **Ryuukyoku.** It does not estimate how likely you or anyone else is to be tenpai. It ignores leftover riichi sticks, nagashi mangan, and negative scores ending the game.
- **Riichi is assumed** when you pass no scores or have at least 1,000 points. Ippatsu and ura dora are never counted.
