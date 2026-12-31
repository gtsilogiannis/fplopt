# Validation

[Back to the README](../README.md)

## Backtest of the xP model

`scripts/calibrate_xp.py` predicts every gameweek of a completed season (GW2–38) using only the
data before it, from the per-gameweek files of
[vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League). The
baseline is the FPL projection stored in that dataset for the same gameweek: a **proxy** for the
`ep_next` that FPL shows before the deadline, and probably weaker than it.

The two most recent completed seasons are used; the current season (2026/27) is checked live
with `--mode evaluate`.

| | 2024/25 | 2025/26 |
|---|---|---|
| RMSE per player-gameweek (rows where FPL's projection > 0) | 2.5314 (12,693 rows) | 2.4926 (4,071 rows) |
| MAE, relevant players (model or FPL ≥ 2): model / FPL proxy | 2.16 / 2.57 | 2.10 / 2.54 |
| Bias, relevant players: model / FPL proxy | −0.08 / +0.38 | −0.06 / +0.41 |
| Best XI + captain per GW, predicted − actual (mean ± s.e., 37 GWs) | −0.56 ± 3.40 | +7.78 ± 2.64 |

How to read it:

- The 2025/26 file of the dataset has FPL's projection in only 11 gameweeks (GW1-6, 8, 9, 24, 29,
  38; it is 0 for every player in the others, checked 2026-10-23), so its RMSE and baseline rows
  come from those gameweeks; 2024/25 lacks it only in GW22, 32 and 34.
- The `[tuned]` constants were chosen on **2024/25 only**; 2025/26 is the check. Some
  `[measured]` and `[fitted]` constants pool both seasons, and the DefCon dispersion was fitted
  on 2025/26 (the only season with that data), so 2025/26 is not a fully independent test.
- The last row is a scale check: the 11 highest predictions of each gameweek plus the captain,
  with no budget. In 2025/26 the model **over-predicts** that group by about 8 points per
  gameweek; see [Limitations](model.md#limitations-and-assumptions).
- 2023/24 is kept as a **blind** season: no constant was chosen on it, and it is looked at only to
  check a final candidate (`check_acceptance.py --blind`). It has no DefCon points.
- About a fifth of the squared error comes from the minutes: with the exact minutes of every player
  the RMSE would be 2.26 / 2.21, with the starting line-ups 2.36 / 2.33 (`check_minutes.py known`).
- A change to the xP model is accepted only if, in **both** seasons, its RMSE is lower and the
  best-XI gap does not get worse by more than 2 standard errors of the paired difference
  (`scripts/check_acceptance.py`).

Live comparisons with the real `ep_next` come from `--mode evaluate` during the season.

## Fixture congestion

`scripts/check_congestion.py` tests whether the minutes model misses rotation after midweek
matches outside the Premier League (Champions League, Europa League, Conference League, FA Cup,
EFL Cup). The fixtures come from [openfootball](https://github.com/openfootball) (public domain);
2024/25 is the only season it covers in full. For every player in every league match, the residual
(actual − predicted) of P(appear) and P(60+) is compared between matches that came ≤ 4 days after
a match outside the league and matches with ≥ 6 days of rest, with standard errors clustered by
team and match. The rule, fixed before the run, was to model the effect only above 2 standard errors.

| 2024/25 (12,542 player-matches) | difference | s.e. |
|---|---|---|
| P(appear) residual | −0.008 | 0.006 |
| P(60+) residual | −0.003 | 0.006 |

No group of players (regular starters, rotation players, each position) passes 2 standard errors,
so congestion is not in the model: the recent-weighted appearance history already reflects how a
club rotates.
