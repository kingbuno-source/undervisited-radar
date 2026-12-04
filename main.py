"""Undervisited Radar: rank undervisited Roblox games likely to pass
100,000 visits within 30 days of the snapshot.

Reads one snapshot JSON from /input/<id>.in, writes {"ranked": [...]}
to /output/<id>.out. File I/O only, deterministic, stdlib only.

Method (fitted on the 12 public practice snapshots):
  * Eligible games only (visits < 25,000). For each, take the daily
    series from its first non-zero day (pre-release zeros carry nothing).
  * Recent level L = mean of the last 3 days. Required multiplier
    R = (100000 - visits) / (30 * L): how many times the recent level
    the game must sustain, on average, to break out.
  * Growth = log-linear slope of daily visits (single biggest day
    removed so one spike cannot set the trend), shrunk toward zero
    for short histories: slope * n / (n + 4), capped at 0.25/day.
  * Score = 10 * growth - log(R) + quality, where quality rewards
    favorites share (favorites / visits, capped) and session length.
  * Spike rejection: a game whose daily visits ever jump > 2.5x
    day-over-day, or whose peak sits 2+ days back with the last 3
    days under 60% of it, is a one-day spike that fades - penalised
    hard. In the practice data no breakout ever jumped more than 2.43x.
  * New launches (<= 3 days) with a huge launch level (> 1500/day)
    are penalised: big launches usually fade instead of compounding.
  * Week gate: count established (7+ days, non-spike) growers with
    slope >= 0.10/day and level >= 150. In the practice data the
    no-breakout weeks have zero such growers and every breakout week
    has at least two, so fewer than two means an empty list.
  * Pick bar T = -(drift - 1), where drift is the platform-wide
    ratio of second-week to first-week daily visits over all games:
    in a strong week the bar drops and up to 10 games go out; in a
    weak week only the very strongest clear it.
"""

import json
import math
import os

IN_DIR = os.environ.get("RADAR_INPUT_DIR", "/input")
OUT_DIR = os.environ.get("RADAR_OUTPUT_DIR", "/output")

TARGET = 100000
ELIGIBLE_MAX = 25000
HORIZON = 30
MAX_PICKS = 10

BETA = 11.0        # weight on shrunk daily log-growth
SHRINK_K = 5       # history shrinkage: n / (n + K)
SLOPE_CAP = 0.25
SLOPE_FLOOR = -0.05
FAV_W = 3.0
FAV_CAP = 0.12
SESS_W = 0.3
SESS_CAP = 25.0
SPIKE_PENALTY = 3.0
JUMP_LIMIT = 2.5
LAUNCH_PENALTY = 0.75
LAUNCH_LEVEL = 1500.0
GATE_SLOPE = 0.10
GATE_LEVEL = 150.0
GATE_MIN_GROWERS = 2


def trimmed_mean(values):
    xs = sorted(values)
    if len(xs) >= 3:
        xs = xs[1:-1]
    return sum(xs) / len(xs) if xs else 0.0


def log_slope(series):
    """Least-squares slope of log(x + 1) over the series, biggest day out."""
    s = list(series)
    if len(s) >= 5:
        s.remove(max(s))
    n = len(s)
    if n < 2:
        return 0.0
    xs = list(range(n))
    ys = [math.log(x + 1.0) for x in s]
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def is_spike(series):
    """True for a one-day spike that fades: a >2.5x day-over-day jump,
    or a peak 2+ days back with the last days well below it."""
    for a, b in zip(series, series[1:]):
        if a > 0 and b / a > JUMP_LIMIT:
            return True
    n = len(series)
    if n >= 3:
        peak = max(series)
        peak_i = series.index(peak)
        last3 = sum(series[-3:]) / min(3, n)
        if n - 1 - peak_i >= 2 and last3 < 0.6 * peak:
            return True
    return False


def nonzero_series(game):
    daily = game.get("daily_visits") or []
    first = None
    for i, v in enumerate(daily):
        if v and v > 0:
            first = i
            break
    if first is None:
        return []
    return [max(0, int(v)) for v in daily[first:]]


def recent_level(series):
    return sum(series[-3:]) / min(3, len(series))


def score_game(game, series):
    n = len(series)
    visits = game.get("visits") or 0
    level = recent_level(series)
    if level <= 0:
        return -99.0
    slope = log_slope(series) if n >= 3 else 0.0
    slope = max(SLOPE_FLOOR, min(SLOPE_CAP, slope))
    growth = slope * n / (n + SHRINK_K)
    need = TARGET - visits
    required = need / (HORIZON * level)
    fav = (game.get("favorites") or 0) / visits if visits else 0.0
    sess = game.get("avg_session_min") or 0.0
    quality = FAV_W * min(fav, FAV_CAP) + SESS_W * min(sess, SESS_CAP) / SESS_CAP
    score = BETA * growth - math.log(required) + quality
    if is_spike(series):
        score -= SPIKE_PENALTY
    if n <= 3 and level > LAUNCH_LEVEL:
        score -= LAUNCH_PENALTY
    return score


def count_growers(eligible):
    """Established, non-spike games growing >= 10%/day at a real level."""
    count = 0
    for game, series in eligible:
        if len(series) < 7:
            continue
        if trimmed_mean(series[-7:]) < GATE_LEVEL:
            continue
        if is_spike(series):
            continue
        if log_slope(series) >= GATE_SLOPE:
            count += 1
    return count


def platform_drift(games):
    """Platform-wide drift: second-half vs first-half daily visits.

    Each game's own series is split in half, so snapshots whose games
    carry fewer than 14 daily counts (the brief's example has 7) still
    get a meaningful drift instead of a zero second half."""
    early = 0
    late = 0
    for game in games:
        daily = game.get("daily_visits") or []
        half = len(daily) // 2
        if half == 0:
            continue
        early += sum(daily[:half])
        late += sum(daily[half:])
    if early <= 0:
        return 1.0
    return late / early


def rank(snapshot):
    games = snapshot.get("games") or []
    eligible = []
    for game in games:
        visits = game.get("visits")
        if visits is None or visits >= ELIGIBLE_MAX:
            continue
        series = nonzero_series(game)
        if not series:
            continue
        eligible.append((game, series))
    if not eligible:
        return []
    # No-breakout weeks have no established growers at all. The gate
    # only means something on a full-size snapshot: with a handful of
    # eligible games (the brief's example has one) there is no week
    # to judge, so judge the games on their own scores instead.
    if len(eligible) >= 50 and count_growers(eligible) < GATE_MIN_GROWERS:
        return []
    drift = platform_drift(games)
    bar = -(drift - 1.0)
    scored = []
    for game, series in eligible:
        scored.append((score_game(game, series), game["id"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for score, gid in scored[:MAX_PICKS] if score >= bar]


def main():
    try:
        names = sorted(fn for fn in os.listdir(IN_DIR) if fn.endswith(".in"))
    except OSError:
        names = []
    if not names:
        return
    in_name = names[0]
    in_path = os.path.join(IN_DIR, in_name)
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = rank(snapshot)
    stem = in_name[:-3] if in_name.endswith(".in") else in_name
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, stem + ".out")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()
