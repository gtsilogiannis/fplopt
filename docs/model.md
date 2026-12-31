# Model

[Back to the README](../README.md)

## 1. Expected points (`src/fplopt/xp_model.py`)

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

## 2. The plan (`src/fplopt/milp.py`)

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

## 3. Chip suggestions (`src/fplopt/chips.py`)

For each chip that can be played now: the **exact gain now** = best 3-gameweek plan with the chip
minus best plan without it (unweighted points, with a bound on the error from both solves), and
an **estimate** for every later gameweek until the chip expires, made on the squad of the plan.
Only one chip can be played per gameweek, so the chips are placed together: the schedule with the
largest sum of estimates until they expire. A chip is suggested only if a best schedule plays it now
and its exact gain is positive; for chips with different best gameweeks this means that now is the
best one. The Wildcard is not estimated after the current gameweek (no one-gameweek proxy exists).

## 4. Decision check (`src/fplopt/decision.py`)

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

## Limitations and assumptions

- **xP calibration.** The highest predictions are too high: players predicted above 6 points
  scored 0.4–0.9 less on average, and players over £10m are over-predicted by 0.7–1.1 points per
  gameweek from GW9 on. This affects the captain choice.
- **Not modeled:** own goals, penalty saves and misses; minutes in other competitions; price
  changes within the horizon (prices are constant). Fixture congestion was measured and left out
  (see [Fixture congestion](validation.md#fixture-congestion)).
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
