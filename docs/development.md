# Development

[Back to the README](../README.md)

```
src/fplopt/     the package
  cli.py          command line, exit codes          engine.py    one run -> result object
  xp_model.py     xP model (self-contained)         milp.py      MILP and solver (only PuLP user)
  chips.py        chip gains and suggestion rule    squad.py     squad, selling prices, free transfers
  decision.py     decision check (G, R, timing)     summary.py   plain-English summary (default output)
  data.py         gameweeks, fixtures, history      api.py       FPL API client, retries, cache
  report.py       text output (summary, --details)  jsonout.py   JSON output
  predictions.py  prediction log and evaluation     rules.py     transfer and chip rules
scripts/        backtest, calibration and acceptance check of the xP model; solver timing
tests/          pytest suite (offline)
docs/           usage, model, validation, development, JSON output reference
```

```sh
pip install -r requirements-dev.txt
pip install -e . --no-deps
pytest                    # fast tests
pytest -m slow            # full runs; use an otherwise idle machine
ruff check .              # lint, also run by the CI
```

Backtest and acceptance check (run from the repository root; they download the vaastav data into
`data_cache/`):

```sh
python scripts/calibrate_xp.py --season 2025-26
cp src/fplopt/xp_model.py xp_model_base.py          # before changing the model
python scripts/check_acceptance.py xp_model_base.py # after: prints ACCEPTED or NOT ACCEPTED
```

Rolling-horizon backtest of the whole optimizer: every gameweek of a past season is planned
with only the data known before its deadline, the decisions of that gameweek are applied, and the
real points are counted (autosubs, vice-captain, chips, hits). Two settings are compared by
their paired difference per gameweek:

```sh
python scripts/backtest_season.py --season 2024-25 --lookahead 3 --out a.csv
python scripts/backtest_season.py --compare a.csv b.csv
```

`--gw-weight` and `--ft-value` try other values of the two planning constants. With `--save-gws all`
a run that was stopped goes on with `--resume`.

Chip rules are compared on one path, the season played without chips: at every gameweek the
exact and estimated gains and the real gain of each chip are recorded, then the rules are replayed
on these records (one season and lookahead 3 take about an hour):

```sh
python scripts/chip_study.py collect --season 2024-25 --out chips_2425.jsonl
python scripts/chip_study.py evaluate chips_2425.jsonl chips_2526.jsonl
```

Other scripts: `check_minutes.py` (calibration of the minutes model), `check_papp.py`
(appearance probability only), `bench_solver.py` (solver timing on a 700-player synthetic
season), `bench_chip_solve.py` (time of Wildcard and Free Hit plans on squads saved by
`backtest_season.py --save-gws`), `bench_gap.py` (cost and effect of the solver's gap target on
the default run, same squads), `check_congestion.py` (fixture congestion against the minutes
model; needs clones of `openfootball/england` and `openfootball/champions-league`).

## Tests

`pytest` runs 449 fast tests (1–2.5 minutes) on a synthetic season, with no network: the MILP on
small pools checked by hand (free transfers, hits, chips, budget, vice-captain, formations), selling prices,
the chip rules, the decision check, the summary (every field against its source, no technical
words, the deadline in local time), the JSON output and exit codes, retries against a local HTTP server, the cache.
`pytest -m slow` runs 14 full optimizer runs (about 5–10 minutes) and compares the output (full
and summary) with a stored reference run.
