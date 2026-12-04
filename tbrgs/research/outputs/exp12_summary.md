# Experiments 1-2: flow at the starting intersection, and routes through the day

Observed counts used as perfect predictions. Test week 25-31 Oct, departures every 15 min 06:00-21:45 (448 departures), 21 origin-destination pairs (2000 -> 3002 plus 20 random pairs at least 3 km apart, seed 7), top-5 loop-free routes. Default definition: Average approach at A.

## Experiment 1: which flow at A sets the travel time

| Definition | Link-slots above 1,500/h (06-22h) | Departures with every route link at capacity | Same best route as default | Top-5 overlap | Mean best trip | Extra min if its route is driven (mean / max) |
|---|---|---|---|---|---|---|
| Summed at A | 69.06% (35,270) | 35.4% | 90.1% | 0.88 | 12.96 min | 0.030 / 1.06 |
| Average approach at A | 0.07% (38) | 0.0% | 100.0% | 1.00 | 9.08 min | 0.000 / 0.00 |
| Link detector at A | 1.45% (740) | 0.0% | 94.8% | 0.95 | 9.19 min | 0.008 / 1.90 |

Summed at A: every link of the chosen route is at capacity at peak hour 17:00 in 59% of departures.

## Experiment 2: how the top-5 routes change through the day

| Definition | Top-5 set changes from one departure to the next | Best route changes | Different best routes per pair-day (median / max) | Pair-days with >1 best route | Different top-5 sets per pair-day (median) | Best time swing in a day (median / 90th pct) |
|---|---|---|---|---|---|---|
| Summed at A | 13.8% | 1.8% | 1 / 5 | 24% | 3 | 45.8% / 60.5% |
| Average approach at A | 4.7% | 1.5% | 1 / 3 | 13% | 1 | 10.2% / 18.0% |
| Link detector at A | 9.9% | 3.9% | 1 / 4 | 24% | 2 | 17.9% / 31.8% |

Example 2000 -> 3002:
- Tue 31 Oct, Summed at A: 4 best route(s); best 14.11-20.23 min (fastest 06:00, slowest 06:45)
- Tue 31 Oct, Average approach at A: 3 best route(s); best 12.19-14.39 min (fastest 06:00, slowest 08:15)
- Tue 31 Oct, Link detector at A: 4 best route(s); best 12.19-14.80 min (fastest 06:00, slowest 17:45)
- Sun 29 Oct, Summed at A: 4 best route(s); best 12.47-20.23 min (fastest 06:00, slowest 12:30)
- Sun 29 Oct, Average approach at A: 1 best route(s); best 12.19-13.31 min (fastest 06:00, slowest 12:45)
- Sun 29 Oct, Link detector at A: 2 best route(s); best 12.19-13.37 min (fastest 06:00, slowest 12:45)

Routes in fig_exp2_2000_3002_through_day.png:
- Route A: 2000 - 4043 - 4040 - 4266 - 4264 - 4263 - 3002
- Route B: 2000 - 3682 - 3804 - 4040 - 4266 - 4264 - 4263 - 3002
- Route C: 2000 - 4043 - 4040 - 3120 - 4035 - 3002
- Route D: 2000 - 3682 - 3804 - 4040 - 3120 - 4035 - 3002
