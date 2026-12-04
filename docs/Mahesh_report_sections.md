# Report sections: Mahesh (paste into the live report)

Every number below comes from the scripts in the repository, so re-running them reproduces the
text. Figures are in `tbrgs/data/summary/`, `tbrgs/graph/` and `tbrgs/research/outputs/`. Where the
text says "the tutor's reply", Omar adds the citation to her written answer.

---

## Progress tracker row (Mahesh)

**Status:** Done.

**Latest update (3 Dec):**
- Data loader, chronological split and data summary are in `tbrgs/data`.
- Road graph: 40 sites and 57 two-way roads, strongly connected. The CSVs are in `tbrgs/data/` for the router.
- The 4 inferred links were checked against the VicRoads map.
- Research rerun with the tutor's rules (flow at the starting intersection, average approach before capping), and with Ramy's LSTM and GRU test predictions. My 22 tests pass, and the whole team suite (152 tests, with Ahmed's and the 2A tests) passes under `python -m unittest discover -s tests`.

**Next step:** Ahmed merges his branch, then mine. If Faisal shares the GBT test predictions, they can be added to the route-cost analysis.

---

## Data and preprocessing (Mahesh)

**What the file contains.** The VicRoads file (sheet *Data*) has 4,192 rows. Each row is one detector on one day, with 96 counts of cars per 15 minutes; V00 is the interval 00:00 to 00:15. The file covers 40 SCATS sites and 140 detectors (approaches) from 1 to 31 October 2006.

The team loader (`tbrgs/data/scats.py`) reshapes the file into a long table of 402,432 readings (site, approach, time, count). From that it builds a 140 × 2,976 grid of detectors by 15-minute slots, plus tables per site. The LSTM/GRU script (`lstm_gru.py`) and the GBT evaluation (`evaluation/`) still use temporary loaders of their own, written before the team loader was ready. They were not switched afterwards, to avoid changing code after the models were trained. All three loaders use the same conventions, and they produce the same 169,344 test rows (84,672 per horizon), so the models are compared on identical data.

**Problems found and how we handled them.**

* **Removed days.** VicRoads deleted poor-quality days at 14 sites (970, 2000, 2820, 3001, 3002, 3127, 3682, 3685, 4057, 4262, 4263, 4264, 4272 and 4812): 14,208 readings, or 3.4% (Figure D1). We keep them as missing, never as zero. A site total is missing if any of its detectors is missing, so it is never silently too low. Model windows that touch a missing value are skipped.
* **Zero readings.** There are 3,910 exact zeros. Of these, 3,595 fall at night (21:00 to 06:00) and reflect real quiet traffic. Only 11 lie in daytime runs of two hours or more on a busy detector, which is the pattern of a sensor fault. The zeros are therefore kept as data.
* **Detector numbers.** The "HF VicRoads Internal" number alone is not unique: −1 is used at sites 2846, 4051 and 4821, and 5485 at both 4321 and 4335. Every detector is therefore keyed by the pair (site, approach).
  * Site 4335 looks like a one-approach site but has two different detectors (5485 and 15722) with the same name.
  * Sites 2825 and 4262 really have one detector each.
  * Detector *CHURCH_ST SW of BARKERS_RD* at site 3001 has only 2 days of data.
* **A wrong coordinate.** In our copy of the file, detector *AUBURN_RD N of BURWOOD_RD* at site 4266 sits at (0, 0). Detectors sit symmetrically around an intersection, so we reflected the opposite detector (*AUBURN_RD S*) through the centre of the site's other three detectors. That gives (−37.82517, 145.04343). A test checks that the result lies north of the S detector and within 0.001° of the site centre.
* **Weekly pattern.** Weekdays average 1.43 million cars across all detectors, Saturdays 1.27 million and Sundays 1.08 million (Figure D2). Weekdays peak at about 08:00 and 17:30, while weekends have one broad midday hump (Figure D3). The models therefore take time of day and day of week as inputs.
* **Flow above the formula's capacity.** The speed formula has no answer above 1,500 cars/h. How often a reading goes over depends on how the counts are combined (Figure D4):
  * Site summed: 43.3% of hourly readings (count × 4) are above 1,500.
  * One detector: 0.8% are above.
  * Average approach of a site: only 0.07% are above (77 of 111,072). All 77 are at the two one-detector sites, 2825 and 4262, where the average is that single detector.

  Following the tutor's reply, the router averages a site's approaches first, and caps only those few remaining values at 1,500 cars/h (32 km/h). We record the cap as an assumption.

**Split and windows.** The split is chronological and decided by the day of the *target* interval: train 1 to 20 October, validation 21 to 24, and test 25 to 31 (a full Wednesday-to-Tuesday week). Input windows may reach back into earlier days, but no training target falls after 20 October; the test `check_no_leakage` enforces this. Each detector is scaled by its maximum on training days only. With 12 lags (3 hours) and horizons of 15 minutes and one hour, this gives 262,362 training windows, 51,135 validation windows and 85,602 test windows.

*Figure D1. Share of each site's readings present per day; white cells are days removed by VicRoads.* (`fig_availability.png`)
*Figure D2. Total cars per day over all detectors, coloured by data split.* (`fig_daily_totals.png`)
*Figure D3. Average 15-minute count per detector by time of day for weekdays, Saturdays and Sundays.* (`fig_daily_profile.png`)
*Figure D4. Hourly flow for one detector and for a whole site against the 1,500 cars/h capacity of the speed formula.* (`fig_flow_vs_capacity.png`)

---

## How we built the road network (Integration section)

No road network was provided, so we built one (`tbrgs/graph/build_graph.py`, Figure G1).

**Nodes and links.** The nodes are the 40 SCATS sites that have data. The VicRoads map shows over 100 sites, but a site without counts cannot have a predicted flow. Every detector description names its road and the cross street, for example *BURKE_RD N of CANTERBURY_RD*. So for each road we listed the sites that name it, ordered them along the road, and checked that order against the VicRoads Boroondara map. Consecutive sites on a road became a two-way link. Seven roads change name between two sites, for example Victoria St becomes Barkers Rd over the Yarra, Union Rd becomes Warrigal Rd, and Toorak Rd becomes Burwood Hwy. Each of these is recorded with a note.

**Inferred links.** Four links are *inferred*, because one end has no detector on the connecting road. We checked each one against the map:

| Link | Length | Reason | Map check |
|---|---|---|---|
| 3662–4324 | 0.83 km | Cotham Rd starts at Kew Junction (3662), which has no Cotham Rd detector | Confirmed: the map shows a road running east from Kew Junction to the Glenferrie Rd intersection at 4324 |
| 970–2846 | 3.03 km | High St (Glen Iris) continues as High Street Rd at Warrigal Rd | Confirmed and sensible: one continuous road, labelled HIGH STREET east of Warrigal Rd. The map shows four sites without data between the two ends (3820, 2042, 3817, 3818), so the link has one 30 s delay where a real trip would have about five. Its travel time is therefore slightly underestimated. |
| 2846–4043 | 1.64 km | High St west to Burke Rd, then north to Toorak Rd | Consistent: Burke Rd runs south from 4043, crosses the freeway and meets High St just west of 2846 |
| 4262–4812 | 0.82 km | 4812 (Swan St / Madden Gv) shares no road with any other data site | Cannot be checked: 4812 lies west of the Yarra, outside the map. It is joined to the nearest site only so that it is reachable. This is the weakest link. |

**The result.** The graph has 57 two-way roads (114 directed links) and is strongly connected, so every site can reach every other. Links are 0.33 to 3.70 km long (median 1.08 km). Link length is the straight-line distance between site centres, which keeps the A* heuristic (straight line ÷ 60 km/h) admissible. Three sites are dead ends with a single neighbour:

* 2820, at Princess St / Earl St on the northern edge;
* 4812, the nearest-site link above;
* 4821, at Victoria St / Burnley St on the western edge.

A trip from or to a dead end has to start or end through that one link.

**Detectors for each link.** For every directed link A → B, the file also records the detector at A on the side of B (`from_approach`) and the detector at B on the side of A (`to_approach`). The router uses the average approach at A, so this only matters for the "link detector" reading in the Research section. In 103 of the 114 links that detector is on the link's own road. In the other 11 it is not: in 5 the site has only one detector (2825, 4262), and in 6 the site has no detector on that side. Two examples of the second kind are 3126, which has no Warrigal Rd north detector, and 4030, which has no Burke Rd north detector. In those 6 links we use the detector on the closest side instead.

*Figure G1. The TBRGS road graph: 40 SCATS sites; dashed links are inferred.* (`tbrgs/graph/fig_graph.png`)

---

## Research (Mahesh)

We ran three experiments to learn how the parts of TBRGS behave together. Experiments 1 and 2 use the *observed* counts as if they were perfect predictions, so they test the travel-time model and the route search on their own. Experiment 3 adds the prediction error of the real models.

Every experiment uses the same set-up:
- the test week, 25 to 31 October;
- departures every 15 minutes from 06:00 to 21:45, giving 448 departures;
- the top five loop-free routes;
- 21 origin–destination pairs: the brief's 2000 → 3002, plus 20 random pairs at least 3 km apart, chosen with a fixed seed.

### Experiment 1: which flow at the starting intersection should set the travel time?

The tutor confirmed that the flow comes from the starting intersection A. "Flow at A" can still be read three ways: all of A's detectors summed, the average of A's detectors, or the one detector at A on the link's road.

*Table R1. Effect of the flow definition (test week, 06:00 to 21:45).*

| Flow for link A → B | Link-times above 1,500/h | Departures with every route link at capacity | Same best route as average | Top-5 overlap with average | Mean best trip |
|---|---|---|---|---|---|
| Summed at A | 69.1% | 35.4% | 90.1% | 0.88 | 12.96 min |
| Average approach at A (used) | 0.07% | 0% | – | – | 9.08 min |
| Link detector at A | 1.45% | 0% | 94.8% | 0.95 | 9.19 min |

**What it taught us.** Summing a site counts every car crossing the intersection, from all directions, as if it used this one road. From 07:00 to 18:00 this holds the average link close to the 32 km/h capacity speed (Figure R1). In 35% of all departures, and in 59% at 17:00, every link of the chosen route is at capacity. The travel time then equals distance ÷ 32 km/h plus delays, so it no longer reacts to traffic. In effect the system routes by shortest distance without saying so.

Figure R3 shows this for 2000 → 3002 on Tuesday 31 October: under summed flow the best trip is stuck at 20.2 minutes from 06:45 to 19:00. Averaging divides the flow by the number of approaches. That brings it back to the scale of one road and leaves only 0.07% of values for the cap, which is why the tutor's rule (average first, then cap) works. The single link detector gives almost the same picture: 94.8% the same best route, and at most 1.9 minutes slower when the two disagree. We kept the average because every site has one, while the link detector sits on a different road for 11 of the 114 links.

*Figure R1. Mean link speed by hour under each reading of the flow at A.* (`fig_exp1_speed_by_hour.png`)

### Experiment 2: how the best five routes change through the day

*Table R2. How the top-5 routes change between consecutive departures and within a day.*

| Flow at A | Top-5 set changes, next departure | Best route changes | Pair-days with more than one best route | Best-time swing within a day (median / 90th pct) |
|---|---|---|---|---|
| Summed | 13.8% | 1.8% | 24% | 45.8% / 60.5% |
| Average (used) | 4.7% | 1.5% | 13% | 10.2% / 18.0% |
| Link detector | 9.9% | 3.9% | 24% | 17.9% / 31.8% |

For 2000 → 3002 under the average definition, Tuesday's best trip ranges from 12.2 minutes (06:00) to 14.4 minutes (08:15), with a second peak at about 17:30. Three different routes are best at some time of day. The usual winner is 2000–4043–4040–4266–4264–4263–3002 (Toorak Rd, Camberwell Junction, Burwood Rd), best at 53 of 64 departures. On Sunday one route is best all day, and the trip varies by only 1.1 minutes (Figure R2).

**What it taught us.**
- Traffic changes **how long** a trip takes far more than **which way** to go. The best time of a typical pair moves by 10% within a day, but 87% of pair-days keep the same best route all day.
- The five routes are usually near-duplicates: for 2000 → 3002 all five lie within about one minute of each other at every departure. They mostly differ by one detour around Camberwell Junction. A user therefore sees five real alternatives with almost equal times, and should read them as such.
- With summed flow, the routes change more often only because one site near capacity flips which link looks worst, not because the traffic has really changed. This is another reason not to sum.

*Figure R2. Travel time of each top-5 route from 2000 to 3002 through a weekday and a Sunday (average approach at A).* (`fig_exp2_2000_3002_through_day.png`)
*Figure R3. Best trip from 2000 to 3002 on Tuesday 31 October under each flow definition.* (`fig_exp2_best_time_by_definition.png`)

### Experiment 3: where the models are wrong, and what that costs a driver

We used Ramy's final LSTM and GRU test predictions and the three baselines, on the same 84,672 test detector-intervals per horizon as Faisal's evaluation. Our scores for LSTM, GRU and the baselines match Faisal's final test table to the last decimal, although the two are separate programs with separate data loaders, which cross-checks both. The GBT row comes from Faisal's single test run. Only its scores are in the repository, not its predictions, so it is not in the route-cost analysis. No setting was changed after the test run.

*Table R3. Test-week error in cars per 15 minutes per detector. LSTM and GRU: mean ± standard deviation over 3 seeds.*

| Model | MAE, 15 min | MAE, 1 hour | WAPE, 15 min |
|---|---|---|---|
| Gradient-boosted trees (Faisal) | 10.34 | 10.52 | 10.0% |
| LSTM | 10.52 ± 0.08 | 10.65 ± 0.06 | 10.2% |
| GRU | 10.57 ± 0.03 | 10.74 ± 0.08 | 10.2% |
| Weekday-and-time average | 11.16 | 11.16 | 10.8% |
| Last value | 15.11 | 27.01 | 14.6% |
| Same time yesterday | 22.19 | 22.19 | 21.5% |

**What it taught us.**
- **All three learned models beat every baseline, but only narrowly.** The GBT is best (MAE 10.34), then the LSTM (10.52) and GRU (10.57). They improve on the strongest baseline, the average for that weekday and time, by 5 to 7%. Most of the variation in traffic is the regular daily pattern, which a simple average already captures.
- **Seeds matter.** The LSTM and GRU differ by less than the spread between seeds. Averaging the three seeds' predictions lowers the MAE to 10.23 for both, about 3% better than a single seed on average, so the router could use the seed average.
- **Error by time and site.** Absolute error is highest in the evening peak (LSTM: MAE 16.1 at 17:00) and lowest before dawn (3.1 at 04:00). Percentage error is the reverse: 49% at 02:00, when counts are tiny (Figure R4). By site, error is lowest at 4262, 3127 and 3122 (7.5 to 8.1%) and highest at 3812 and 3001 (about 20%, Figure R5). Site 3001 includes the detector with only two days of data, so the models had little to learn from there.
- **Prediction error barely changes the route.** We turned error into minutes: each model's predictions set the link times and pick the best route, and that route is then timed with the *actual* counts. LSTM and GRU choose the same route as perfect knowledge in 99.0% of trips; their worst case is 0.2 to 0.3 minutes and their average loss is under 0.1 second. Even with no traffic information at all (every link at 60 km/h), the route is right in 93.5% of trips. Under the lecturer's speed curve, a link slows only above 351 cars/h, and once averaged few links come near capacity, so distance and the 30-second delays decide most routes. Better prediction mainly makes the **travel time shown to the user** more accurate, which is why we judge the models on travel time as well as on MAE.

*Table R4. Route cost of prediction error (average approach at A, best route).*

| Model | Same route as with actual counts | Worst extra time on one trip |
|---|---|---|
| GRU | 99.0% | 0.18 min |
| LSTM | 99.0% | 0.30 min |
| Weekday-and-time average | 98.8% | 0.16 min |
| Last value | 98.5% | 0.20 min |
| Same time yesterday | 97.5% | 0.48 min |
| No traffic information | 93.5% | 0.32 min |

*Figure R4. MAE by hour of day for each model, next 15 minutes.* (`fig_exp3_mae_by_hour.png`)
*Figure R5. Percentage error by site and hour for the LSTM; sites sorted from best to worst.* (`fig_exp3_wape_site_hour.png`)

**Limits.**
- One month of 2006 data.
- Only the 40 sites with counts, so links skip intersections without data and under-count their 30-second delays.
- A hand-built graph with four inferred links, and straight-line distances.
- Every link uses the flow at departure time, not the flow when the car reaches it.
