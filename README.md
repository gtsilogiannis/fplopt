# fplopt

[![tests](https://github.com/gtsilogiannis/fplopt/actions/workflows/tests.yml/badge.svg)](https://github.com/gtsilogiannis/fplopt/actions/workflows/tests.yml)

A Fantasy Premier League (FPL) squad optimizer. It estimates the expected points (xP) of every
player in every remaining gameweek, then solves a multi-period mixed-integer linear program
(MILP) that plans transfers, starting XI, captain, vice-captain and bench order over the next
gameweeks, with free transfers, −4 hits, the budget and chips modeled explicitly.

The xP model is checked with a walk-forward backtest on two past seasons, and every change to it
must pass a fixed acceptance criterion on both (see [Validation](#validation)).

> Not affiliated with the Premier League or Fantasy Premier League. The program reads the public,
> undocumented FPL API, which can change without notice.

**Status:** version 0.15.0 (before 1.0 the command-line options and the JSON output may still
change). The test suite runs on Linux and Windows with Python 3.12, 3.13 and 3.14 (GitHub
Actions); weekly runs on real data are made on Linux.

---

## Contents

- [What it does](#what-it-does)
- [Installation](#installation)
- [Usage](#usage)
- [Output](#output)
- [How it works](#how-it-works)
- [Validation](#validation)
- [Limitations and assumptions](#limitations-and-assumptions)
- [Development](#development)
- [AI assistance](#ai-assistance)
- [License](#license)

---

## What it does

- **Expected points per player and gameweek.** A component model (appearance, goals, assists,
  clean sheet, goals conceded, saves, defensive contributions, bonus, cards) built from FPL's own
  per-match data (xG, xA, xGC, defensive contributions, minutes). Double and blank gameweeks are
  handled per match.
- **Multi-period plan** (default: 5 gameweeks). One MILP decides the squad of every gameweek,
  so it can bank free transfers, take a hit now for a later gain, or wait. It models selling
  prices (the 50% profit rule), the bank, the 3-per-club limit, formations, the vice-captain and
  the expected value of the bench through autosubs.
- **Chip suggestions** (Wildcard, Free Hit, Bench Boost, Triple Captain): the exact gain of
  playing each available chip now, an estimate for every later gameweek until the chip expires,
  and a rule that suggests a chip only when now looks like its best gameweek.
- **Decision check** for managers who make their own choices: you give a decision (your
  transfers this gameweek; Triple Captain on a player of your choice; Bench Boost; a Wildcard or
  Free Hit with your own 15-man squad; a chip in any gameweek of the horizon) and the program says
  what it gains against not doing it, what it leaves against the model's best version of it, and,
  for a chip, whether another gameweek looks better.
- **Plain-English summary** (the default output): what to do this gameweek — transfers with the
  money they free or cost, the starting XI and bench order, captain and vice-captain, each chip's
  state, the expected points with a measured range — written for readers with no background in
  statistics. Every number of the model is printed with `--details`.
- **Model evaluation**: every run logs its predictions; after the gameweek,
  `--mode evaluate` compares them with the actual points and with FPL's own `ep_next`.
- **Machine-readable output** (`--json`) and documented exit codes, for use by other programs.

## Installation

Requirements: **Python 3.12 or newer** (PuLP 4 is not released for older versions) and git.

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

- `requirements.txt` pins the exact versions the tests passed with (PuLP 4.2.0 with the HiGHS
  solver through `highspy`, pandas, numpy, requests). Use `requirements-dev.txt` instead to also
  get pytest and ruff.
- `pip install -e .` installs the package in editable mode (the installed package is this
  folder) and creates the `fplopt` command. `--no-deps` keeps the pinned versions.

## Usage

### Your team ID

Open your team's **Points** page on the FPL website. The address is
`https://fantasy.premierleague.com/entry/<TEAM_ID>/event/<GW>`; the number after `entry/` is
your team ID.

### Weekly run

Run before the deadline, **after the previous gameweek is final** (FPL can still change points
and bonus until then; the program says so with an `[INFO]` line if it is not):

```sh
python -m fplopt --team <TEAM_ID>
```

`fplopt --team <TEAM_ID>` is the same command. It prints a short summary of what to do this
gameweek (see [Output](#output)); add `--details` for every number of the model. A run takes about 1–3 minutes, most of it in the
solver: with the default 5-gameweek horizon, about 40–60 s for the plan and 90 s for the chip
analysis on a recent laptop. `--time-limit` caps the solver time of the whole run. A number of
the chip section that the time limit would cut short is not shown (`not computed`), and a chip
without all its numbers gets no suggestion: the numbers that are shown are the same on a slower
machine, which only shows fewer of them.

When the chip section suggests a chip (Triple Captain, Bench Boost or Free Hit), the plan that uses it
is solved too, in the time left of the same limit, and shown after the chips ("WITH TRIPLE CAPTAIN" in
the summary, "PLAN WITH TC" with `--details`). It is the plan of a run with that chip; if the time limit
does not leave enough time for it, the output says so, and you can run with the chip yourself:

```sh
python -m fplopt --team <TEAM_ID> --chip TC --no-log
```

The suggestion rule never suggests a Wildcard (it cannot estimate a Wildcard after the current
gameweek); to see a Wildcard plan, run with `--chip WC`. A chip given with `--chip` must be playable in
the current gameweek: an unplayed set of it is open now, or you have already activated it for this
gameweek (the run then warns that it is active and asks for `--chip`). Otherwise the run stops before
any solve with exit code 2 and says why, e.g. `WC cannot be played in GW11: GW2-19 played GW8, GW20-38
available`.

A Wildcard is the slowest plan to solve. On 8 squads of past seasons (`bench_chip_solve.py` below)
the 5-gameweek Wildcard plan took 24–460 s (median 112 s) to reach the gap target on a recent laptop,
against 14–34 s for a Free Hit. With `--chip WC` the default time limit is therefore
900 s instead of 180 s; a solve that finishes earlier stops earlier, and `--time-limit` still
overrides it. At the time limit the plan is printed with its gap.

### Checking your own decision

The plan and the chip suggestions are the model's choices. To check a decision of your own:

```sh
python -m fplopt --team <TEAM_ID> --explain "Haaland,Salah" --lookahead 1 --no-chip-report --no-log
python -m fplopt --team <TEAM_ID> --check TRANSFERS --out <ID>,<ID> --in <ID>,<ID> --no-log
python -m fplopt --team <TEAM_ID> --check TC --captain <PLAYER_ID> --no-log
python -m fplopt --team <TEAM_ID> --check BB --check-gw 12 --lookahead 5 --no-log
python -m fplopt --team <TEAM_ID> --check WC --squad <ID>,<ID>,...,<ID> --no-log
python -m fplopt --team <TEAM_ID> --check FH --squad <ID>,<ID>,...,<ID> --check-gw 12 --no-log
```

The summary shows the check first, as **YOUR DECISION**: the gain this gameweek, a better captain,
set of transfers or squad if the model finds one, a better gameweek for a chip, and a verdict in plain
words. `--details` prints the numbers below.

The first command prints the FPL id of each named player (`[explain] Haaland (id 430, ...)`);
the squad table of any run shows your own players. The check is solved three ways over the
horizon, with the transfers after your gameweek left free (the horizon measures the decision; it
is not a plan you have to follow):

- **G** = your decision − the plan without the action (no chip; for transfers, no transfer this
  gameweek): what the decision gains, hits included (it can be negative);
- **R** = the model's best version of the same action − your decision: what your choice leaves
  (the model's captain with Triple Captain, the model's transfers with transfers, the model's
  squad with Wildcard and Free Hit; 0 for Bench Boost, which has nothing to choose);
- **timing** (Triple Captain, Bench Boost, Free Hit): the chip's estimate in every gameweek from
  now to the end of its window, as in the chip suggestions.

A Wildcard or Free Hit is checked with your squad of that gameweek (`--squad`: the 15 player ids,
comma-separated); the starting XI, captain and bench are the model's. The players that differ from
the model's best squad are listed with their expected points. A Wildcard is measured only up to
the end of the horizon (its squad has no value after it, as in the chip suggestions), so raise
`--lookahead` to measure it over more gameweeks; its gameweek is not checked, because no
one-gameweek estimate of a Wildcard exists. The squad must be valid in the same way as transfers;
a Free Hit right after a Free Hit is not allowed. The default time limit is 900 s with
`--check WC` (the Wildcard solve is the slow one: up to about 8 minutes measured).

Transfers are checked for the current gameweek: the players sold (`--out`) and bought (`--in`),
same number, comma-separated ids. The new squad (of transfers, or of a Wildcard or Free Hit) must
be valid (2/5/5/3, at most 3 per club, within
the budget in whole £0.1m as the game counts it, kept players at their selling price); extra
transfers beyond your free ones cost −4 each and are counted in G.

Each number comes with the bounds that the solver gaps put on it, and the verdict follows from
them alone: *worse than not playing the chip*, *no clear gain*, *a better gameweek*, *a better
version* (captain, squad or transfers), or *agrees*. A captain you do not own is bought in the decision's plan (the transfer
counts); one below `--min-chance` can still be captain, with 0 expected points. A chip already
played or out of its window, or transfers that break a squad rule, make the check invalid, with
the reason; the plan is still printed. The check shares `--time-limit` with the plan and the chip suggestions.

### Options

| Option | Meaning | Default |
|---|---|---|
| `--team ID` | FPL team ID (required for `optimize`) | — |
| `--mode optimize\|evaluate` | plan the next gameweeks, or evaluate a past gameweek | `optimize` |
| `--gw N` | gameweek to evaluate (required for `evaluate`) | — |
| `--lookahead N` | gameweeks planned, current one included | 5 |
| `--ft N` | free transfers now, 1–5 | rebuilt from your history |
| `--chip WC\|FH\|BB\|TC\|NONE` | chip played in the current gameweek; it must be playable now (else exit 2) | `NONE` |
| `--no-chip-report` | skip the chip suggestions (saves their solve time) | off |
| `--check TC\|BB\|WC\|FH\|TRANSFERS` | check your own decision (see above); not with `--chip` | — |
| `--out ID,ID` / `--in ID,ID` | `--check TRANSFERS`: players you sell / buy now (same number) | — |
| `--check-gw N` | gameweek of the checked decision, inside the horizon | current |
| `--captain ID` | `--check TC`: FPL id of your captain (`--explain NAME` prints it) | — |
| `--squad ID,...` | `--check WC` or `FH`: the 15 player ids of your squad in the chip's gameweek | — |
| `--max-hits N` | cap on paid transfers per gameweek | no cap |
| `--min-chance P` | players below P% chance of playing count as unavailable | 75 |
| `--override-budget X` | selling value of the squad + bank in £m, as shown in the app | computed |
| `--time-limit S` | solver seconds for the whole run (plan, decision check, chip analysis) | 180 (900 with `--chip WC` or `--check WC`) |
| `--solver highs` | MIP solver (HiGHS is the only one) | HiGHS |
| `--explain "A,B"` | print the xP components of these players (FPL web names) | — |
| `--no-log` | do not write the predictions of this run to `predictions_log.csv` | off |
| `--refresh-cache` | download the cached live data of final gameweeks again | off |
| `--details` | print every number of the model (the full output) instead of the summary | off |
| `--json` | print the result as one JSON document instead of text | off |

`--no-log` is for comparison runs: the log keeps one run per gameweek and team (the last one), so it
should hold the run you acted on.

### Evaluating the model

After a gameweek is final:

```sh
python -m fplopt --mode evaluate --gw 8
```

It compares the logged predictions of that gameweek with the actual points (mean absolute error
and bias) for all logged players, the relevant ones and your starting XI, side by side with FPL's
`ep_next`. One gameweek is a small sample; judge the model over many. A gameweek still being played
is refused (exit 6). With several teams in the log, choose one with `--team`.

### Files written

Both are written in the folder you run the command from:

- `predictions_log.csv`: one row per player, gameweek, season and team (model xP, FPL `ep_next`, role).
- `data_cache/fpl_live/`: the live data of gameweeks that FPL marks as `finished` and
  `data_checked`, so later runs do not download them again.

### Environment variable

`FPLOPT_API_URL` replaces the base URL of the FPL API (default
`https://fantasy.premierleague.com/api`). The tests use it to point the program at a local fake
server; normal runs do not need it.

## Output

**Summary (default).** A short plain-English answer to "what do I do this gameweek", for readers
with no background in statistics:

```text
Fantasy Premier League plan for GW10
Deadline: Fri 6 Nov, 20:30 (your time)

== TRANSFERS ==
Free transfers: 2
    Calafiori     -> Konsa   (+£1.1m)
    Calvert-Lewin -> Isak    (-£3.1m)
Bank: £3.0m now -> £1.0m after
Selling Calafiori is what makes the other purchases fit your budget.
Gain: +2.6 points vs no transfer this gameweek, +2.7 over GW10-GW14

== STARTING XI (3-4-3) ==
GK:    Verbruggen
DEF:   Konsa, De Cuyper, Van Hecke
MID:   Rice, Ødegaard, Tavernier, Groß
FWD:   Evanilson, Isak, Haaland
Bench: Tzolakis (GK), 1. Muharemović, 2. Araujo, 3. Cherki

== CAPTAINS ==
C:  Haaland (about 9 expected points, about 17 as captain)
VC: Isak

== CHIPS ==
Bench Boost:    Keep it (now +9.1, best GW12: +10.9)
Triple Captain: Keep it (now +8.9, best GW16: +10.6)
Wildcard:       Used in GW8; the next one from GW20
Free Hit:       Used in GW9; the next one from GW20

Suggested: No chip this gameweek.
Chip gains are estimates: differences of a few tenths are within the
model's error.

== EXPECTED POINTS ==
About 64 this gameweek
In 8 of 10 gameweeks: Between 38 and 88

== BEFORE YOU DECIDE ==
Some selling prices are known only to within £0.1m.
Your budget may be £0.1m higher than shown.
Check it in the app.
```

Nothing in it is computed apart from the model: it is a plain-words reading of the same result,
rounded (totals to whole points, differences to one decimal). Two numbers are added for it: the
gain of this gameweek's transfers over making none (one more solve), and the range of the
expected points. That range is measured, not assumed: the 10th to 90th percentile of (actual −
predicted) points of the best XI + captain per gameweek in the walk-forward backtest, −25 to +24
over 44 gameweeks of 2024/25 and 2025/26 (`RANGE_LOW`, `RANGE_HIGH` in `src/fplopt/summary.py`).
While it runs, stderr shows one line (`Working...`) and any warning; the deadline is shown in the
time zone of the computer.

**Full output (`--details`).** Results on stdout: the squad of the current gameweek with roles (`>>` marks a
player to buy), the players to sell with the price each one returns, the plan of every gameweek
of the horizon (transfers, hits, captain), the expected points split into their parts, the plan's
formation against the next two best formations of the same squad, the solver's optimality gap,
the decision check (with `--check` only) and the chip suggestions. Progress lines (`[*]`,
`[INFO]`, `[WARNING]`) go to stderr. Both streams are UTF-8 on every platform.

**JSON (`--json`).** Exactly one JSON document on stdout per run, also when the run fails:

```json
{"schema_version": "1.0", "engine_version": "0.15.0", "ok": true, "mode": "optimize", ...}
{"schema_version": "1.0", "engine_version": "0.15.0", "ok": false, "mode": "optimize",
 "error": {"exit_code": 4, "type": "not_found", "message": "..."}, "warnings": []}
```

Per-gameweek values are arrays of `{"gw": ..., ...}` objects, numbers are not rounded and
`null` means "not applicable" or "unknown". The field `summary` holds the summary, both as data
and as the printed lines, so a frontend can show it without rebuilding it. The full schema is in
[docs/json-output.md](docs/json-output.md).

**Exit status.**

| Code | `error.type` | Meaning |
|---|---|---|
| 0 | — | success (also when the time limit stopped the solver; the gap says how far from proven) |
| 1 | `internal` | unexpected error (a bug) |
| 2 | `input` | invalid argument (also `--chip` with a chip that cannot be played this gameweek) |
| 3 | `network` | FPL API unreachable, timeout, server error after retries, or a reply that is not JSON |
| 4 | `not_found` | HTTP 404: unknown team ID or gameweek |
| 5 | `solver` | no plan satisfies the constraints |
| 6 | `user_action` | the run needs you (the message says what, e.g. `--ft`) |
| 7 | `data` | a local file is missing (e.g. `evaluate` without `predictions_log.csv`) |
| 130 | `internal` | interrupted (Ctrl+C) |

## How it works

### 1. Expected points (`src/fplopt/xp_model.py`)

The xP of player *i* in a match is a sum of components, each one
(FPL points per event) × (expected number of events):

```math
\mathrm{xP}_i = \underbrace{P_{\text{app}} + P_{60}}_{\text{appearance}}
+ \text{goals} + \text{assists} + \text{clean sheet} + \text{conceded} + \text{saves}
+ \text{DefCon} + \text{bonus} + \text{cards}
```

- **Minutes model.** For each player, recency-weighted counts (weight 0.6 per gameweek of age)
  of appearances, 60-minute appearances and minutes in his team's matches, only at his current
  club. The raw frequencies are shrunk toward a prior that counts like a small pseudo-sample,
  e.g. $P_{\text{app}} = (S_{\text{app}} + a m)/(W + a)$. This keeps a player with one good
  week from being treated as a certain starter, and guarantees $P_{60} \le P_{\text{app}}$.
- **Rates per 90 minutes** (xG, xA, xGC, defensive contributions, saves, bonus, cards) are shrunk
  toward the mean of the player's position with 600 pseudo-minutes. For xG, xA and bonus the
  target also depends on price (∝ price², normalized so the position mean does not change).
- **Team strength.** xG for and against per match relative to the league average, with 3
  pseudo-matches of an average team; a home factor of 1.08.
- **Scoring rules** of the 2026/27 season. Non-linear rules use their exact expectation under the
  stated distribution: clean sheet $= e^{-1.08 \lambda}$ (Poisson goals against), "1 point per 3
  saves" and "−1 per 2 goals conceded" as $\mathbb{E}\lfloor X/k \rfloor$ with Poisson $X$,
  defensive contributions as a negative-binomial tail above the threshold.
- A **double gameweek** adds the xP of both matches; a **blank** gives 0. FPL's
  `chance_of_playing` scales the current gameweek. A player below `--min-chance` gets 0 in the
  current gameweek; later, 0 only in matches before the return date in FPL's news ("Suspended until
  30 Dec"), or, without a date, his xP times that percentage (0 for an unknown return). Players
  with no data at their current club yet (e.g. new signings) use FPL's `ep_next` instead of the model.

Every constant in the file is labeled `[measured]`, `[fitted]`, `[tuned]` or `[assumption]`,
with the data it came from.

### 2. The plan (`src/fplopt/milp.py`)

Binary variables per player *i* and gameweek *g*: in the squad $x_{ig}$, in the XI $l_{ig}$,
captain $c_{ig}$, vice-captain $v_{ig}$. The objective is the expected points of the horizon
minus the hits, with weight $w_g = 0.85^{g - g_0}$ for gameweeks further ahead:

```math
\max \sum_g w_g \Big[ \sum_i \mathrm{xP}_{ig}\,(l_{ig} + c_{ig})
+ \text{vice-captain} + \text{autosubs} - 4\,h_g \Big]
```

Main constraints:

- 15 players (2 GK, 5 DEF, 5 MID, 3 FWD), at most 3 per club (a squad with more after a real
  transfer may stay until its next transfer); a valid XI (1 GK, at least
  3 DEF, 2 MID, 1 FWD); one captain from the XI.
- **Transfers and hits.** $T_g$ = players bought in gameweek *g*, $F_g$ = free transfers,
  $h_g$ = paid transfers:
  $h_g \ge T_g - F_g$, $F_{g+1} \le F_g - T_g + h_g + 1$ and $1 \le F_g \le 5$.
  Since $h_g = \max(0, T_g - F_g)$ at the optimum, the bound is $F_{g+1} \le \max(0, F_g - T_g) + 1$,
  and a larger $F_{g+1}$ never lowers the objective, so the model can always reach the FPL rule
  $F_{g+1} = \min(5, \max(0, F_g - T_g) + 1)$. The free transfers and hits of the plan are
  recomputed with that rule when the solution is read.
- **Budget** in every gameweek: an owned player counts at his selling price, a bought one at his
  current price (prices are taken as constant over the horizon).
- **Vice-captain**: $(1 - P_C)\cdot\mathrm{xP}_{VC}$, the points he adds when the captain does
  not play (independence assumed), linearized without big-M constants.
- **Bench**: the bench GK is valued like the vice-captain; bench slot *k* gets weight
  $\beta_k = P(\text{at least } k \text{ outfield starters do not play})$, computed exactly from
  the starters' appearance probabilities. $\beta$ depends on the chosen XI, so the MILP is
  re-solved with the new weights (up to 3 passes) until they stop changing.
- **Chips**: Wildcard and Free Hit switch off the hit constraints for one gameweek (a Free Hit
  squad reverts afterwards); Bench Boost scores the bench; Triple Captain adds the captain once
  more. Products of binary variables are written as continuous variables bounded by both.

HiGHS solves the model until the plan is proven within 0.05% of the best plan of this model, or
until the time limit; the remaining gap is always reported. A smaller gap target was measured
(`bench_gap.py`, 8 squads of past seasons): 0.02% and 0.01% gave the same plans, captains, transfers
and chip suggestions on all 8, and only a tighter proof, but cut more chip numbers within the
default 180 s, so the target stays 0.05%.

### 3. Chip suggestions (`src/fplopt/chips.py`)

For each chip that can be played now: the **exact gain now** = best 3-gameweek plan with the chip
minus best plan without it (unweighted points, with a bound on the error from both solves), and
an **estimate** for every later gameweek until the chip expires, made on the squad of the plan.
Only one chip can be played per gameweek, so the chips are placed together: the schedule with the
largest sum of estimates until they expire. A chip is suggested only if a best schedule plays it now
and its exact gain is positive; for chips with different best gameweeks this means that now is the
best one. The Wildcard is not estimated after the current gameweek (no one-gameweek proxy exists).

### 4. Decision check (`src/fplopt/decision.py`)

A decision of the user is a set of variables held fixed in the same MILP: the chip in gameweek
$g$ ($u_{c,g} = 1$) and, for Triple Captain, the captain ($c_{X,g} = 1$). With $J$ the objective of
a plan (weighted expected points, hits subtracted, tie-breaks left out). For a Wildcard or Free
Hit the squad of gameweek $g$ is fixed to yours ($x_{i,g} = 1$ for each of your 15 players
$i \in S$):

```math
Z_0 = \max J \text{ (no chip)}, \qquad Z^+ = \max J \text{ (chip in } g\text{)}, \qquad Z(D) = \max J \text{ (chip in } g \text{, your choices)}
```

```math
G = Z(D) - Z_0, \qquad R = Z^+ - Z(D) \ge 0, \qquad G + R = Z^+ - Z_0
```

For transfers ($D$: the squad of the current gameweek fixed to yours), $Z_0$ fixes the current
squad (no transfer) and $Z^+$ is the main plan itself.

$R \ge 0$ because fixing a choice only removes plans. Each solve is proven within its gap $\gamma$
($\hat Z \le Z \le \hat Z + \gamma$), so a difference $\hat A - \hat B$ lies in
$[\hat A - \hat B - \gamma_B, \hat A - \hat B + \gamma_A]$; the verdict uses only these bounds and
the timing rule of the chip suggestions, with no constant of its own.

## Validation

### Backtest of the xP model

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
  gameweek; see [Limitations](#limitations-and-assumptions).
- 2023/24 is kept as a **blind** season: no constant was chosen on it, and it is looked at only to
  check a final candidate (`check_acceptance.py --blind`). It has no DefCon points.
- About a fifth of the squared error comes from the minutes: with the exact minutes of every player
  the RMSE would be 2.26 / 2.21, with the starting line-ups 2.36 / 2.33 (`check_minutes.py known`).
- A change to the xP model is accepted only if, in **both** seasons, its RMSE is lower and the
  best-XI gap does not get worse by more than 2 standard errors of the paired difference
  (`scripts/check_acceptance.py`).

Live comparisons with the real `ep_next` come from `--mode evaluate` during the season.

### Fixture congestion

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

### Tests

`pytest` runs 449 fast tests (1–2.5 minutes) on a synthetic season, with no network: the MILP on
small pools checked by hand (free transfers, hits, chips, budget, vice-captain, formations), selling prices,
the chip rules, the decision check, the summary (every field against its source, no technical
words, the deadline in local time), the JSON output and exit codes, retries against a local HTTP server, the cache.
`pytest -m slow` runs 14 full optimizer runs (about 5–10 minutes) and compares the output (full
and summary) with a stored reference run.

## Limitations and assumptions

- **xP calibration.** The highest predictions are too high: players predicted above 6 points
  scored 0.4–0.9 less on average, and players over £10m are over-predicted by 0.7–1.1 points per
  gameweek from GW9 on. This affects the captain choice.
- **Not modeled:** own goals, penalty saves and misses; minutes in other competitions; price
  changes within the horizon (prices are constant). Fixture congestion was measured and left out
  (see [Fixture congestion](#fixture-congestion)).
- **Assumptions:** the weight 0.85 per gameweek ahead; the matches of a double gameweek and the
  appearances of different players are independent; FPL's `chance_of_playing` and the return dates
  of its news are taken at face value; free transfers left at the end of the horizon have no value.
- **Chip suggestions** rest on estimates for future gameweeks made on the current plan's squad.
  A number the time limit would cut short is not shown, so the numbers that are shown are the
  same on every machine, except that last-digit floating-point differences can pick another of
  two plans that are equal within the solver's gap target (0.05%).
- **Decision check**: G and R are differences inside the model. A gain of one or two points over
  the horizon is real in the model but smaller than the error of the xP itself (RMSE about 2.5
  per player-gameweek). A Wildcard's value counts only inside the horizon, and its gameweek is
  not checked; the budget of a squad in a later gameweek is checked at today's prices.
- **Summary**: its words are a reading of the model's numbers, not a separate judgment. The range
  of the expected points is measured on the 11 highest predictions of each gameweek with no budget
  or formation, which is close to, but not the same as, the plan's XI.
- **Optimality** is relative to this model: a proven plan is the best plan *for these xP values*,
  not a guarantee of points.
- **The FPL API** is undocumented and can change; the program retries temporary failures (4
  attempts) and stops with exit code 3 otherwise.
- **Windows**: the test suite passes there (GitHub Actions), but the optimizer has not yet been
  run on real FPL data on a Windows machine.

## Development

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
docs/           JSON output reference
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

## AI assistance

The Python engine was developed with an AI assistant (Claude, by Anthropic), which wrote most of
the code and the test suite. I defined the requirements, approved each modeling and design
decision, reviewed and ran every change against the tests before merging it, and ran the optimizer
on live data each gameweek.

In the C console frontend, under development, the C code and the Makefiles are my own; the
assistant explains and reviews them. The assistant writes the supporting files around that code:
ignore rules, CI configuration, test scripts and the frontend's documentation.

## License

Copyright (C) 2026 Giannis Tsilogiannis

This program is free software: you can redistribute it and/or modify it under the terms of the
GNU Affero General Public License, version 3 only (`AGPL-3.0-only`), as published by the Free
Software Foundation. It is distributed WITHOUT ANY WARRANTY. See [LICENSE](LICENSE).

In short: you may use, change and share it. If you distribute it, changed or not, or let other
people use a changed version over a network, you must offer them its source code under the same
license.
