# Experiment 3: prediction error by hour and site, and its cost in route choice

Test week 25-31 Oct; 84,672 identical detector-intervals per model, seed and horizon (intervals with a real reading). Neural models: mean +/- standard deviation over seeds; breakdowns below use seed 0.

| Model | Horizon | Seeds | MAE | RMSE | WAPE % |
|---|---|---|---|---|---|
| LSTM | 15 min | 3 | 10.521 +/- 0.084 | 16.073 +/- 0.122 | 10.18 +/- 0.08 |
| GRU | 15 min | 3 | 10.565 +/- 0.034 | 16.152 +/- 0.098 | 10.22 +/- 0.03 |
| weekday_profile | 15 min | 1 | 11.159 | 17.240 | 10.80 |
| last_value | 15 min | 1 | 15.109 | 23.115 | 14.62 |
| yesterday | 15 min | 1 | 22.192 | 39.409 | 21.48 |
| LSTM | 1 hour | 3 | 10.647 +/- 0.061 | 16.230 +/- 0.080 | 10.30 +/- 0.06 |
| GRU | 1 hour | 3 | 10.742 +/- 0.084 | 16.382 +/- 0.182 | 10.40 +/- 0.08 |
| weekday_profile | 1 hour | 1 | 11.159 | 17.240 | 10.80 |
| yesterday | 1 hour | 1 | 22.192 | 39.409 | 21.48 |
| last_value | 1 hour | 1 | 27.013 | 42.270 | 26.14 |

Best at 15 minutes: **LSTM**.
- By hour (LSTM): highest MAE at 17:00 (16.1), lowest at 4:00 (3.1). Highest WAPE at 2:00 (49%): small night counts make percentage error large even when absolute error is tiny.
- By site (LSTM): best 4262 (7.5%), 3127 (7.8%), 3122 (8.1%); worst 4030 (12.3%), 3812 (19.3%), 3001 (20.3%).

## Route cost of prediction error (average approach at the starting intersection, top-1 route)

| Model | Same route as with actual counts | Mean extra time per trip | 95th percentile | Worst case |
|---|---|---|---|---|
| GRU | 99.0% | 0.0 s | 0.0 s | 0.18 min |
| weekday_profile | 98.8% | 0.0 s | 0.0 s | 0.16 min |
| LSTM | 99.0% | 0.0 s | 0.0 s | 0.30 min |
| last_value | 98.5% | 0.0 s | 0.0 s | 0.20 min |
| yesterday | 97.5% | 0.1 s | 0.0 s | 0.48 min |
| free_flow | 93.5% | 0.3 s | 1.2 s | 0.32 min |

Mean true best trip: 9.08 min.
