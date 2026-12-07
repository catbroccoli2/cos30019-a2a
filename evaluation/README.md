# Third model, baselines and model comparison (Faisal)

Run these inside this folder, with the VicRoads traffic file renamed to `data.xls`.

| Step | Command |
|---|---|
| Tests | `py -m unittest -v test_evaluation` |
| Practice run (validation days) | `py evaluate.py --data data.xls` |
| Add LSTM and GRU | `py evaluate.py --data data.xls --extra lstm_gru_val.csv` |
| Test rows for LSTM and GRU (no scores shown) | `py evaluate.py --data data.xls --split test --rows-only` |
| Final run, after all tuning | `py evaluate.py --data data.xls --split test --extra lstm_gru_test.csv` |
| Repeat the settings search (a few minutes) | `py tune.py --data data.xls` |
| Boosted trees with another number of seeds (default 3) | add `--seeds 5` to any `evaluate.py` run |

Results go to the `outputs` folder. The boosted trees are trained with seeds 0, 1 and 2 (like the LSTM and GRU), so their scores are the mean over three runs with the spread in the `_std` columns; seed 0 is the model saved in `outputs/gbt_model.joblib`.

## Rules used
- Split by target day: train 1-20, validation 21-24, test 25-31 October.
- Inputs: the last 12 counts, time of day, weekday, site and detector.
- Horizon 1 = the next 15-minute count. Horizon 4 = the count of the 15-minute
  interval that ends one hour after the last known count.
- Every model is scored on the same rows. Rows with a missing target, lag,
  "yesterday" value or weekday average are left out.
- MAE and RMSE are in cars per 15 minutes, per detector. R2 pools all detectors,
  so differences between detectors make it look high: discuss MAE and WAPE too.
- Settings were chosen on validation days, so only test scores are final.

## File for LSTM and GRU predictions
Use `outputs/rows_val.csv` (or `rows_test.csv`) as the list of rows. Return a CSV with
`model, seed, site, approach, time, horizon, prediction`, where model is `LSTM` or `GRU`.
Each model and seed must answer every row, for both horizons.
`approach` is the detector's "HF VicRoads Internal" number. Training and prediction
times of the LSTM and GRU are not read from this file: report them separately.

## Using the third model
    from eval_models import GradientBoostedTrees
    model = GradientBoostedTrees.load("outputs/gbt_model.joblib")
    model.predict(2000, "2006-10-22 08:00")            # sum of the site's detectors
    model.predict(4335, "2006-10-22 08:00", approach=5485)
    model.approaches(4335)                             # detector numbers at a site

To load the saved model, `eval_models.py` and `eval_data.py` must be importable by
exactly those names, ideally with the scikit-learn version that saved it.

## To do
`load_counts()` in `eval_data.py` is a temporary loader. Switch it to the team
loader when that is merged.
