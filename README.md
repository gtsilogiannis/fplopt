# fplopt

[![tests](https://github.com/gtsilogiannis/fplopt/actions/workflows/tests.yml/badge.svg)](https://github.com/gtsilogiannis/fplopt/actions/workflows/tests.yml)

A squad optimizer for Fantasy Premier League (FPL). It estimates the expected points (xP) of every
player, then solves a mixed-integer linear program (MILP) that plans your transfers, starting XI,
captain, bench and chips over the next 5 gameweeks. It can also check a decision of your own
against the model's plan.

> Not affiliated with the Premier League or Fantasy Premier League. The program reads the public,
> undocumented FPL API, which can change without notice.

**Status:** version 0.15.0. Before 1.0 the command-line options and the JSON output may still
change. The tests run on Linux and Windows with Python 3.12, 3.13 and 3.14.

## Example output

A real run of version 0.15.0:

```text
Fantasy Premier League plan for GW19
Deadline: Fri 1 Jan, 20:30 (your time)

== TRANSFERS ==
Free transfers: 2
    Hill      -> Silva        (+£0.5m)
    Tavernier -> Szoboszlai   (-£0.5m)
Bank: £0.7m now -> £0.7m after
Gain: +1.5 points vs no transfer this gameweek, +1.4 over GW19-GW23

== STARTING XI (3-5-2) ==
GK:    Tzolakis
DEF:   Silva, De Cuyper, Muharemović
MID:   Ødegaard, Groß, Wirtz, Szoboszlai, Gibbs-White
FWD:   Isak, Haaland
Bench: Verbruggen (GK), 1. Calvert-Lewin, 2. Justin, 3. Konsa

== CAPTAINS ==
C:  Haaland (about 8 expected points, about 16 as captain)
VC: Isak

== CHIPS ==
Bench Boost:    Used in GW16; the next one from GW20
Triple Captain: Used in GW15; the next one from GW20
Wildcard:       Used in GW8; the next one from GW20
Free Hit:       Used in GW9; the next one from GW20

Suggested: No chip can be played this gameweek.

== EXPECTED POINTS ==
About 68 this gameweek
In 8 of 10 gameweeks: Between 46 and 89

Full numbers: Run again with --details
```

`--details` prints every number of the model and `--json` prints one JSON document for other programs.

## Quick start

You need git and Python 3.12 or newer (PuLP 4 is not released for older versions).

Linux / macOS:

```sh
git clone https://github.com/gtsilogiannis/fplopt.git
cd fplopt
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

Windows (PowerShell):

```powershell
git clone https://github.com/gtsilogiannis/fplopt.git
cd fplopt
py -3.12 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
pip install -e . --no-deps
```

Open your team's **Points** page on the FPL website. The address is
`https://fantasy.premierleague.com/entry/<TEAM_ID>/event/<GW>`, and the number after `entry/` is
your team ID. Run this before the deadline, once the previous gameweek is final:

```sh
python -m fplopt --team <TEAM_ID>
```

A run takes about 1–3 minutes. All the options are in [docs/usage.md](docs/usage.md#options).

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pipeline-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/pipeline-light.svg">
  <img alt="Data from the FPL API feeds the xP model, the MILP uses the xP to choose, and the result is the plan" src="docs/assets/pipeline-light.svg" width="100%">
</picture>

- **xP model:** minutes, goals, assists, clean sheets, saves, defensive contributions, bonus and
  cards, estimated for each match from FPL's own per-match data.
- **MILP:** all the gameweeks are solved together, so the plan can save a free transfer or take a
  −4 hit now for a later gain. The solver is HiGHS, through PuLP.
- **Chips:** the gain of playing each available chip now, against estimates for later gameweeks.

The formulas and constraints are in [docs/model.md](docs/model.md).

## Backtest results

Each gameweek of two past seasons (GW2–38) is predicted using only the data before it. The
baseline is the FPL projection stored in the
[vaastav dataset](https://github.com/vaastav/Fantasy-Premier-League).

| | 2024/25 | 2025/26 |
|---|---|---|
| RMSE per player-gameweek (rows where FPL's projection > 0) | 2.5314 (12,693 rows) | 2.4926 (4,071 rows) |
| MAE, relevant players (model or FPL ≥ 2): model / FPL proxy | 2.16 / 2.57 | 2.10 / 2.54 |
| Bias, relevant players: model / FPL proxy | −0.08 / +0.38 | −0.06 / +0.41 |
| Best XI + captain per GW, predicted − actual (mean ± s.e., 37 GWs) | −0.56 ± 3.40 | +7.78 ± 2.64 |

What these numbers do not show:

- The baseline is a proxy for the `ep_next` that FPL shows before the deadline, and probably
  weaker than it.
- In 2025/26 the dataset has FPL's projection in only 11 gameweeks, so the RMSE and the baseline
  rows of that season come from those.
- The tuned constants were chosen on 2024/25. A few others also use 2025/26, so it is not a fully
  independent test.
- The last row picks the 11 highest predictions with no budget. In 2025/26 the model over-predicts
  that group by about 8 points per gameweek.

The method and the acceptance rule for model changes are in [docs/validation.md](docs/validation.md).

## Limitations

- The highest predictions are too high: players predicted above 6 points scored 0.4–0.9 less on
  average. This affects the captain choice.
- Own goals, penalty saves and misses, and minutes in other competitions are not modeled.
- Player prices are taken as constant over the planned gameweeks.
- Chip suggestions rest on estimates for future gameweeks, made on the current plan's squad.
- A plan is optimal for these xP values. That is not a guarantee of points.

The full list is in [docs/model.md](docs/model.md#limitations-and-assumptions).

## Documentation

- [Usage](docs/usage.md): options, checking your own decision, output, exit codes
- [Model](docs/model.md): xP, MILP, chips, decision check, all the assumptions
- [Validation](docs/validation.md): backtest, fixture congestion
- [Development](docs/development.md): code layout, tests, backtest scripts
- [JSON output](docs/json-output.md): the full schema

## AI assistance

The Python engine was developed with an AI assistant (Claude, by Anthropic), which wrote most of
the code and the test suite. I defined the requirements, approved each modeling and design
decision, reviewed every change and ran it against the tests before merging it, and ran the
optimizer on live data each gameweek. In the C console frontend, under development, the C code and
the Makefiles are my own; the assistant explains and reviews them, and writes the supporting files.

## License

Copyright (C) 2026 Giannis Tsilogiannis. [AGPL-3.0-only](LICENSE), without any warranty. You may
use, change and share it. If you distribute it, changed or not, or let other people use a changed
version over a network, you must offer them its source code under the same license.
