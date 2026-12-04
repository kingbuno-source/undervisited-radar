# Undervisited Radar

A momentum forecaster that ranks undervisited Roblox games likely to pass
100,000 visits within 30 days of a snapshot.

`main.py` (Python 3.13, stdlib only) reads one snapshot JSON from
`/input/<id>.in` and writes `{"ranked": [...]}` — at most 10 eligible game
ids (under 25,000 visits), likeliest first — to `/output/<id>.out`.

How it ranks: for each eligible game it takes the recent daily level
(mean of the last 3 days), the visits still needed to reach 100,000, and
the log-linear growth slope of the 14-day series (spike day removed,
shrunk for short histories). One-day spikes that fade are penalised hard,
new launches with huge launch-day levels are discounted, and favorites
share plus session length count as staying-power quality. A week gate
counts established growers: a week with none scores an empty list.

Built for make.fun's bounty:

https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4
