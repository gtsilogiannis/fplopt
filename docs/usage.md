# Usage

[Back to the README](../README.md)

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

## Installed packages

- `requirements.txt` pins the exact versions the tests passed with (PuLP 4.2.0 with the HiGHS
  solver through `highspy`, pandas, numpy, requests). Use `requirements-dev.txt` instead to also
  get pytest and ruff.
- `pip install -e .` installs the package in editable mode (the installed package is this
  folder) and creates the `fplopt` command. `--no-deps` keeps the pinned versions.

## Weekly run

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

A Wildcard is the slowest plan to solve. On 8 squads of past seasons (`scripts/bench_chip_solve.py`)
the 5-gameweek Wildcard plan took 24–460 s (median 112 s) to reach the gap target on a recent laptop,
against 14–34 s for a Free Hit. With `--chip WC` the default time limit is therefore
900 s instead of 180 s; a solve that finishes earlier stops earlier, and `--time-limit` still
overrides it. At the time limit the plan is printed with its gap.

## Checking your own decision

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

## Options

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

## Evaluating the model

After a gameweek is final:

```sh
python -m fplopt --mode evaluate --gw 8
```

It compares the logged predictions of that gameweek with the actual points (mean absolute error
and bias) for all logged players, the relevant ones and your starting XI, side by side with FPL's
`ep_next`. One gameweek is a small sample; judge the model over many. A gameweek still being played
is refused (exit 6). With several teams in the log, choose one with `--team`.

## Files written

Both are written in the folder you run the command from:

- `predictions_log.csv`: one row per player, gameweek, season and team (model xP, FPL `ep_next`, role).
- `data_cache/fpl_live/`: the live data of gameweeks that FPL marks as `finished` and
  `data_checked`, so later runs do not download them again.

## Environment variable

`FPLOPT_API_URL` replaces the base URL of the FPL API (default
`https://fantasy.premierleague.com/api`). The tests use it to point the program at a local fake
server; normal runs do not need it.

## Output

**Summary (default).** A short plain-English answer to "what do I do this gameweek", for readers
with no background in statistics.

The [README](../README.md#example-output) has a full example.

Nothing in the summary is computed apart from the model: it is a plain-words reading of the same result,
rounded (totals to whole points, differences to one decimal). Two numbers are added for it: the
gain of this gameweek's transfers over making none (one more solve), and the range of the
expected points. That range is measured, not assumed: the 10th to 90th percentile of (actual −
predicted) points of the best XI + captain per gameweek in the walk-forward backtest, −22.1 to +21.1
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
[json-output.md](json-output.md).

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
