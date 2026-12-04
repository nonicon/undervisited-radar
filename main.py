#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of Roblox game records from /input/<id>.in and writes a
ranked shortlist of at most 10 eligible game ids to /output/<id>.out.

The forecaster is an ensemble of two models fitted on the twelve public
practice snapshots (whose 30-day outcomes are known):

  * an outcome regression that predicts each game's log10 visits over the
    next 30 days from its recent daily counts, growth, favorites share and
    session length, turned into a breakout probability with a normal
    residual;
  * a logistic classifier for the same breakout event.

The two models are combined by averaging their per-game rank positions, with
the regression weighted 0.15. A platform drift gate (median growth of the
established games plus the platform-wide daily-visit trend) detects weeks
where nothing breaks out, in which case the answer is the empty list. The
list length adapts to the week type: viral weeks can carry ten picks, normal
weeks six, quiet weeks two.

Standard library only. Deterministic: identical input bytes always produce
identical output bytes.
"""

import json
import math
import os
import statistics
import sys

TARGET_VISITS = 100000
ELIGIBLE_BELOW = 25000

# Feature order used by both models.
FEATURES = [
    "log_lvl", "log_last3", "slope_ts", "slope_ols", "slope7", "log_need",
    "fav", "sess", "log_dsr", "spike", "last_spike", "accel", "proj_ratio",
    "flat_ratio", "hist", "cons", "ramp", "log_visits", "log_last1",
]

# Shared standardisation (both models were fitted on the same standardised
# features, so one mean / one scale serves both).
MU = [2.03453, 2.04649, 0.00920542, 0.0155467, 0.0192092, 4.97136,
      0.0524672, 13.8987, 1.55164, 0.301651, 0.0439969, 0.261272,
      -1.38396, -1.47309, 11.9316, 0.466865, 0.0789673, 3.50054,
      2.05313]
SD = [0.657557, 0.671468, 0.0786551, 0.0860222, 0.126176, 0.031042,
      0.029847, 7.74814, 0.686942, 0.363909, 0.277549, 0.744149,
      0.821595, 0.689863, 4.02776, 0.181322, 0.411661, 0.571093,
      0.68228]

# Outcome regression: predicts log10(visits over the next 30 days).
REG_W = [-0.0422316, -0.299262, -0.000796023, 0.0145377, -0.0208237, -0.00439706,
         0.0198619, 0.0180284, -0.0354084, -0.0459142, -0.0159538, 0.0430038,
         0.235586, 0.0288572, -0.0260198, 0.0368201, 0.0474256, 0.405443,
         0.264973]
REG_B = 4.1057
REG_SIGMA = 0.200005

# Logistic classifier for the breakout event.
LOG_W = [0.366797, -0.0942332, 0.373489, -0.0772813, -0.39943, 0.128636,
         0.413351, 0.264563, -0.171518, -0.484816, -0.0257552, 0.120198,
         0.645219, 0.327779, 0.273229, 0.236139, 0.857244, 0.103074,
         0.419316]
LOG_B = -5.3227

# Ensemble and week-type policy, tuned on the practice weeks
# (leave-one-week-out).
W_REG = 0.15              # regression weight in the rank average
GATE_SLOPE = -0.017       # platform median slope below this ...
GATE_PLAT_LOG = 0.06      # ... together with a weak platform trend: no breakouts
VIRAL_SLOPE = 0.015       # platform median slope above this: viral week
NORMAL_SLOPE = -0.006     # platform median slope above this: normal week
MAX_LEN_VIRAL = 10
MAX_LEN_NORMAL = 6
MAX_LEN_QUIET = 2


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def _clamp(value, lo, hi):
    return lo if value < lo else hi if value > hi else value


def _log_slope_ols(values):
    """Ordinary least-squares slope of log daily counts over non-zero days."""
    pts = [(i, math.log(max(v, 1))) for i, v in enumerate(values) if v > 0]
    if len(pts) < 3:
        return 0.0
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0.0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in pts) / den


def _log_slope_theil_sen(values):
    """Theil-Sen slope of log daily counts (median of pairwise slopes)."""
    pts = [(i, math.log(max(v, 1))) for i, v in enumerate(values) if v > 0]
    if len(pts) < 3:
        return 0.0
    slopes = []
    for a in range(len(pts)):
        for b in range(a + 1, len(pts)):
            dx = pts[b][0] - pts[a][0]
            if dx > 0:
                slopes.append((pts[b][1] - pts[a][1]) / dx)
    if not slopes:
        return 0.0
    slopes.sort()
    return slopes[len(slopes) // 2]


def game_features(game):
    """Per-game features, keyed by the FEATURES list."""
    daily = game.get("daily_visits") or []
    n = len(daily)
    nonzero = [v for v in daily if v > 0]
    hist = len(nonzero)

    # Robust recent level: median of the non-zero counts of the last 5 days.
    last5 = daily[-5:] if n else []
    recent_nonzero = [v for v in last5 if v > 0]
    level = statistics.median(recent_nonzero) if recent_nonzero else 0.0
    last3 = sum(daily[-3:]) / 3.0 if n >= 3 else (sum(daily) / n if n else 0.0)
    prev3 = sum(daily[-6:-3]) / 3.0 if n >= 6 else last3

    # One-day spike: the biggest day against the median of the other days.
    peak = max(daily) if daily else 0
    others = [v for v in daily if v != peak]
    other_med = statistics.median(others) if others else 0.0
    spike = math.log10(peak / max(other_med, 1.0)) if other_med > 0 else 0.0

    # Is the most recent day itself a spike against the previous six?
    prev6_med = statistics.median(daily[-7:-1]) if n >= 7 else 0.0
    if prev6_med > 0:
        last_spike = math.log10(max(daily[-1], 1) / max(prev6_med, 1.0))
    else:
        last_spike = 0.0
    last_spike = _clamp(last_spike, -1.0, 2.0)

    slope_ts = _clamp(_log_slope_theil_sen(daily), -0.2, 0.5)
    slope_ols = _clamp(_log_slope_ols(daily), -0.2, 0.5)
    slope7 = _clamp(_log_slope_ols(daily[-7:]), -0.2, 0.5)

    # Growth consistency: share of consecutive non-zero day pairs that rise.
    pairs = [(daily[i], daily[i + 1]) for i in range(n - 1)
             if daily[i] > 0 and daily[i + 1] > 0]
    consistency = (sum(1 for a, b in pairs if b > a) / len(pairs)
                   if pairs else 0.5)

    # Launch ramp: last non-zero day against the first non-zero day.
    ramp = (math.log10(nonzero[-1] / max(nonzero[0], 1))
            if len(nonzero) >= 2 else 0.0)

    visits = game.get("visits", 0)
    fav = game.get("favorites", 0) / max(visits, 1)
    need = TARGET_VISITS - visits

    # 30-day projection from the recent level, growing at 70% of the
    # observed log slope (forward growth runs slower than the window shows),
    # plus the flat (no-growth) projection for comparison.
    rate = _clamp(0.7 * slope_ts, -0.05, 0.25)
    base = level if level > 0 else last3
    if abs(rate) < 1e-9:
        projected = base * 30.0
    else:
        projected = base * ((1.0 + rate) ** 30 - 1.0) / rate
    proj_ratio = math.log10(max(projected, 1.0) / max(need, 1))
    flat_ratio = math.log10(max(base * 30.0, 1.0) / max(need, 1))

    return {
        "log_lvl": math.log10(base + 1.0),
        "log_last3": math.log10(last3 + 1.0),
        "slope_ts": slope_ts,
        "slope_ols": slope_ols,
        "slope7": slope7,
        "log_need": math.log10(max(need, 1)),
        "fav": fav,
        "sess": game.get("avg_session_min", 0.0),
        "log_dsr": math.log10(max(game.get("days_since_release", 1), 1)),
        "spike": spike,
        "last_spike": last_spike,
        "accel": math.log10(max(last3, 1.0) / max(prev3, 1.0)),
        "proj_ratio": proj_ratio,
        "flat_ratio": flat_ratio,
        "hist": hist,
        "cons": consistency,
        "ramp": ramp,
        "log_visits": math.log10(visits + 1.0),
        "log_last1": math.log10((daily[-1] if daily else 0) + 1.0),
    }


def week_features(games):
    """Platform drift: median growth of established games and the trend of
    total daily visits across the whole snapshot."""
    big = [g for g in games if g.get("visits", 0) >= ELIGIBLE_BELOW]
    slopes = sorted(_log_slope_ols(g.get("daily_visits") or []) for g in big)
    med_slope = slopes[len(slopes) // 2] if slopes else 0.0

    ndays = 0
    if games:
        ndays = len(games[0].get("daily_visits") or [])
    if ndays >= 2:
        totals = []
        for t in range(ndays):
            total = 0
            for g in games:
                daily = g.get("daily_visits") or []
                if t < len(daily):
                    total += daily[t]
            totals.append(total)
        first = sum(totals[:7]) / 7.0
        second = sum(totals[-7:]) / 7.0
        plat_log = math.log10(max(second, 1.0) / max(first, 1.0))
    else:
        plat_log = 0.0
    return med_slope, plat_log


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _sigmoid(z):
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def _phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def score_game(feats):
    """Breakout probabilities from the two fitted models."""
    x = [feats[name] for name in FEATURES]
    xs = [(x[j] - MU[j]) / SD[j] for j in range(len(FEATURES))]
    pred = REG_B + sum(w * v for w, v in zip(REG_W, xs))
    p_reg = 1.0 - _phi((5.0 - pred) / REG_SIGMA)
    z = LOG_B + sum(w * v for w, v in zip(LOG_W, xs))
    p_log = _sigmoid(z)
    return p_reg, p_log


def rank_games(scored):
    """Rank eligible games by the averaged rank positions of the two models.

    scored is a list of (game id, p_reg, p_log). Ties break toward the
    regression probability and then the game id, so the output is fully
    deterministic.
    """
    n = len(scored)
    if n == 0:
        return []
    by_reg = sorted(range(n), key=lambda i: (-scored[i][1], scored[i][0]))
    by_log = sorted(range(n), key=lambda i: (-scored[i][2], scored[i][0]))
    rank_reg = {idx: r + 1 for r, idx in enumerate(by_reg)}
    rank_log = {idx: r + 1 for r, idx in enumerate(by_log)}
    order = sorted(
        range(n),
        key=lambda i: (
            -(W_REG * (1.0 - rank_reg[i] / n)
              + (1.0 - W_REG) * (1.0 - rank_log[i] / n)),
            -scored[i][1],
            scored[i][0],
        ),
    )
    return [scored[i][0] for i in order]


def forecast(snapshot):
    """Full decision: the ranked list of game ids for one snapshot."""
    games = snapshot.get("games") or []
    if not games:
        return []

    med_slope, plat_log = week_features(games)

    # Quiet platform with no drift: a week where nothing breaks out.
    if med_slope < GATE_SLOPE and plat_log < GATE_PLAT_LOG:
        return []

    eligible = [g for g in games if g.get("visits", 0) < ELIGIBLE_BELOW]
    scored = []
    for game in eligible:
        feats = game_features(game)
        p_reg, p_log = score_game(feats)
        scored.append((game["id"], p_reg, p_log))
    ranked = rank_games(scored)

    if med_slope > VIRAL_SLOPE:
        max_len = MAX_LEN_VIRAL
    elif med_slope > NORMAL_SLOPE:
        max_len = MAX_LEN_NORMAL
    else:
        max_len = MAX_LEN_QUIET
    return ranked[:max_len]


# ---------------------------------------------------------------------------
# Entry point: read /input/<id>.in, write /output/<id>.out
# ---------------------------------------------------------------------------

def main(argv):
    if len(argv) >= 3:
        input_path, output_path = argv[1], argv[2]
    else:
        input_dir = "/input"
        output_dir = "/output"
        inputs = sorted(
            name for name in os.listdir(input_dir)
            if name.endswith(".in")
        ) if os.path.isdir(input_dir) else []
        if not inputs:
            # No case mounted: nothing to answer.
            return 0
        stem = inputs[0][:-3]
        input_path = os.path.join(input_dir, inputs[0])
        output_path = os.path.join(output_dir, stem + ".out")

    with open(input_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)

    ranked = forecast(snapshot)

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
