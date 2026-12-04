[![Undervisited Radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/nonicon/undervisited-radar/rank.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/nonicon/undervisited-radar/reward.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar: Rank the Next Roblox Breakout

A standard-library-only Python program that reads one snapshot of Roblox game
records and writes a ranked shortlist of the undervisited games most likely to
pass 100,000 visits within the next 30 days.

## How it works

The forecaster is an ensemble of two models fitted on the twelve public
practice snapshots (whose 30-day outcomes are known):

- An outcome regression that predicts each game's log10 visits over the next
  30 days from its recent daily counts, growth slopes, favorites share and
  session length, turned into a breakout probability with a normal residual.
- A logistic classifier for the same breakout event.

The two models are combined by averaging their per-game rank positions. A
platform drift gate (median growth of the established games plus the
platform-wide daily-visit trend) detects weeks where nothing breaks out, in
which case the answer is the empty list. The list length adapts to the week
type: viral weeks can carry ten picks, normal weeks six, quiet weeks four.

## Usage

    python3 main.py <input.json> <output.json>

With no arguments it reads the first `*.in` file in `/input` and writes the
answer to `/output/<id>.out`. The answer is `{"ranked": [...]}` with at most
10 eligible game ids, the likeliest first, or an empty list when the week
looks like one where nothing breaks out.

The program is deterministic: identical input bytes always produce identical
output bytes. It uses only the Python standard library.
