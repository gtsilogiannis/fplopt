"""One optimizer run: API data, xP of every player, multi-period MILP, chip analysis.

optimize() returns an OptimizeResult (plain data, no printing): report.py turns it into text,
jsonout.py into JSON. Progress and warnings are sent to the 'fplopt' logger as they happen
(the command line prints them on stderr); warnings are also collected in result.warnings.
"""
import logging
import time
from dataclasses import dataclass, field, replace

import pandas as pd

from . import xp_model as xpm
from .chips import advise, chip_report, formation_values
from .data import (
    build_fixture_map,
    correct_past_clubs,
    fetch_history,
    get_current_gw,
    later_share,
    return_date,
)
from .decision import CHECK_KINDS, SQUAD_CHIPS, check_decision, transfer_gain, verdict
from .errors import InputError, SolverError, UserActionError
from .messages import collect
from .milp import (
    BENCH_BETA_TOL,
    MIN_PASS_SECONDS,
    MIP_REL_GAP,
    SOLVER_TIME_LIMIT,
    WILDCARD_TIME_LIMIT,
    plan_squad,
    require_pulp_4,
)
from .predictions import PREDICTIONS_FILE, log_predictions, season_of
from .rules import HIT_COST
from .squad import (
    available_chips,
    chips_active_now,
    free_transfers_from_history,
    load_current_squad,
)

log = logging.getLogger(__name__)

# Discount weight per gameweek ahead in the objective: w_g = 0.85^(g - current GW), applied to
# both the points and the hits of GW g. [assumption] A decision parameter (projections further
# ahead are less reliable). Of 12 settings (0.75, 0.85, 0.95, each with FT_END_VALUE 0, 0.5, 1,
# 1.5) run with scripts/backtest_season.py, none differs from 0.85 and 0 by more than 2 standard
# errors over 2024/25 and 2025/26 together, so both stay.
TIME_DECAY_RATE = 0.85
# P(appears in a match) of a player with no GW at his club yet, from FPL's ep_next per match.
# [fitted] on the news-free players of GW1 and new signings of 2024/25 (559 player-GWs), checked on
# 2025/26 (677): log-loss 0.654 / 0.674, against 0.715 / 0.693 with the prior mean 0.45 for all.
FALLBACK_PAPP_BASE, FALLBACK_PAPP_PER_EP, FALLBACK_PAPP_MAX = 0.42, 0.10, 0.90
POSITION_NAME = {1: 'GK', 2: 'DEF', 3: 'MID', 4: 'FWD'}


@dataclass
class Options:
    """Everything a run depends on besides the API data (the command-line options)."""
    team_id: int
    ft: int | None = None                # free transfers now; None = rebuilt from the history
    chip: str = 'NONE'                   # chip played in the current GW: WC, FH, BB, TC or NONE
    min_chance: int = 75                 # below this chance_of_playing a player counts as out
    lookahead: int = 5                   # gameweeks planned, the current one included
    override_budget: float | None = None
    max_hits: int | None = None          # cap on paid transfers per GW; None = no cap
    explain: str | None = None           # comma-separated web names for the xP breakdown
    use_vice: bool = True                # vice-captain term in the objective
    use_bench: bool = True               # autosub value of the bench
    time_limit: int | None = None        # seconds for the whole run; None = SOLVER_TIME_LIMIT (WC: WILDCARD_TIME_LIMIT)
    solver: str | None = None            # 'highs' (the only solver); None = HiGHS
    chip_report: bool = True             # compute the Chip suggestions section
    write_log: bool = True               # append the predictions to log_path
    log_path: str = PREDICTIONS_FILE
    check: str | None = None             # decision check: TC, BB, WC, FH or TRANSFERS; None = none
    check_gw: int | None = None          # GW of that decision; None = the current GW
    check_captain: int | None = None     # TC: the user's captain (FPL player id)
    check_out: list | None = None        # TRANSFERS: the players the user sells now (ids)
    check_in: list | None = None         # TRANSFERS: the players the user buys now (ids), same count
    check_squad: list | None = None      # WC/FH: the user's 15-man squad of the chip's GW (ids)
    transfer_gain: bool = True           # solve 'no transfer now' for the summary (one more solve)
    formations: bool = True              # value every formation of the current GW's squad (--details)
    chip_plan: bool = True               # plan with the suggested chip (TC/BB/FH), one more solve
    team_prior: dict | None = None       # {team id: (attack, defense)} from another source, relative to the
                                         # league average: the starting point of the team ratings


@dataclass
class SquadRow:
    """One player of the squad chosen for the current GW."""
    id: int
    name: str
    team: int
    position: str              # GK, DEF, MID, FWD
    pos_id: int                # 1-4
    cost: float                # selling price if kept, current price if bought (GBPm)
    xp_now: float              # xP in the current GW
    papp_now: float            # P(appears at least once in the current GW)
    xp_horizon: float          # weighted xP over the horizon
    n_matches_now: int         # 0 = blank, 2 = double gameweek
    role: str                  # Captain, Vice, Start, Bench
    bench_slot: int            # position in the bench order (0 = GK), -1 for starters
    action: str                # KEEP or BUY
    available: bool            # False = below --min-chance (may not start this GW)
    source: str                # 'model' or 'FPL ep' (fallback: no GW at his club yet)


@dataclass
class Transfer:
    out_id: int
    out_name: str
    in_id: int
    in_name: str


@dataclass
class PlanGW:
    """The plan of one gameweek of the horizon."""
    gw: int
    chip: str | None
    ft: int | None             # free transfers before this GW's transfers (None = unlimited)
    ft_unlimited: bool         # first deadline of the team, Wildcard or Free Hit
    transfers: list            # [Transfer], sales and buys paired by position
    hits: int
    captain_id: int
    captain_name: str
    vice_id: int | None
    vice_name: str | None
    squad: list                # 15 player ids
    xi: list                   # 11 player ids
    bench: list                # bench order: GK first, then outfield slots 1-3


@dataclass
class ExpectedPoints:
    """Expected points of the current GW, split into the terms of the objective (unweighted)."""
    xi: float
    captain: float
    vice: float
    autosubs: float
    hits: int                  # points deducted (4 per hit)
    total: float
    bench_weights: list | None = None      # [b1, b2, b3] = P(bench slot k is used); None with BB


@dataclass
class SolverInfo:
    name: str
    seconds: float
    passes: int
    proven: bool               # stopped by the gap target, not by the time limit
    gap: float | None          # weighted points; None = bound unknown
    objective: float           # weighted over the horizon, hits included
    beta_change: float


@dataclass
class ChipSection:
    """Chip suggestions."""
    source: str                # where the chip windows came from (API or rule fallback)
    sets: list                 # [(chip, start GW, stop GW, state)], state: available / played GWn / expired
    status: str                # computed | no_chip_now | skipped_flag (--no-chip-report) | skipped_chip (--chip)
    window: dict = field(default_factory=dict)     # {chip: last GW of the window that contains now}
    exact: dict = field(default_factory=dict)      # {chip: Delta now}
    error: dict = field(default_factory=dict)      # {chip: bound on the error of Delta now}
    estimates: dict = field(default_factory=dict)  # {chip: {gw: estimated Delta}}
    advice: dict | None = None                     # chips.advise()
    not_computed: list = field(default_factory=list)
    seconds: float | None = None


@dataclass
class ChipPlan:
    """The plan with the chip the analysis suggests for the current GW.

    It is the same plan as a run with --chip X (same solve, same options). Only TC, BB and FH:
    the suggestion rule never suggests a Wildcard."""
    chip: str
    status: str                # computed | not_computed (time limit; never a partial plan)
    squad: list = field(default_factory=list)       # [SquadRow] of the current GW
    plan: list = field(default_factory=list)        # [PlanGW] over the horizon
    sales_now: list = field(default_factory=list)   # [(id, name, selling price, available)]
    expected_now: ExpectedPoints | None = None
    solver: SolverInfo | None = None
    seconds: float = 0.0


@dataclass
class DecisionSection:
    """Decision check: the user's decision against the main plan (decision.py)."""
    chip: str
    gw: int
    captain_id: int | None
    captain_name: str | None
    status: str                # computed | not_computed (time limit) | invalid (a rule of the game)
    violations: list = field(default_factory=list)   # [{'code', 'message'}] when status is invalid
    notes: list = field(default_factory=list)        # [{'code', 'message'}]: facts the user should see
    result: dict | None = None                       # decision.check_decision(); None when invalid
    names: dict = field(default_factory=dict)        # {player id: web_name} for the two plans
    verdict: list = field(default_factory=list)      # decision.verdict() codes; [] = no verdict
    transfers_out: list = field(default_factory=list)  # TRANSFERS: the user's sales (ids)
    transfers_in: list = field(default_factory=list)   # TRANSFERS: the user's purchases (ids)
    squad: list = field(default_factory=list)          # WC/FH: the user's squad of the chip's GW (ids)


@dataclass
class ExplainEntry:
    """--explain: the parts of one player's xP."""
    id: int
    name: str
    team_name: str
    pos_id: int
    price: float
    source: str
    chance: int | None
    minutes_model: dict | None      # Papp, P60, Emin (shrunk) and raw_*, Wapp, minutes_total, price_factor
    per90: list                     # [(stat, value per 90)]
    components: dict                # {component: points} in the current GW
    ep_next: float
    xp_by_gw: list                  # [(gw, xP)] over the horizon


@dataclass
class EngineState:
    """Internals of a run, for tests and scripts/backtest_season.py (not part of the JSON)."""
    pool: dict
    plan_result: dict
    horizon: list
    weights: dict
    start_squad: list
    budget: float
    ft0: int | None
    players: list
    chip_plans: dict = field(default_factory=dict)   # {chip or 'NONE': GW-t0 plan of the exact Delta solves}


@dataclass
class OptimizeResult:
    options: Options
    current_gw: int
    horizon: list
    weights: dict                   # {gw: weight}
    history_gws: list               # finished GWs the model learned from
    history_rows: int
    gw_fixtures: list               # [(gw, [blank teams], [double teams])] where any
    ft: int | None
    ft_source: str                  # history | override | unlimited
    ft_rebuilt: int | None          # value rebuilt from the history (also when --ft is given)
    budget: float
    squad_value: float | None       # selling value of the current squad (None at GW1)
    bank: float
    budget_source: str              # computed | override | default (GW1)
    squad: list                     # [SquadRow], XI by position then the bench in its order
    plan: list                      # [PlanGW] over the horizon
    sales_now: list                 # [(id, name, selling price, available)]
    expected_now: ExpectedPoints
    solver: SolverInfo
    chips: ChipSection
    fallback_players: int           # players using FPL's ep_next
    explain: list                   # [ExplainEntry]
    explain_not_found: list
    log_written: str | None         # path of the predictions log, None if not written
    warnings: list                  # [{'code', 'message'}]
    timings: dict                   # data_s, solve_s, chips_s, total_s
    api_stats: dict                 # requests, retries, cache_hits, cache_writes of the client
    state: EngineState = field(repr=False, default=None)
    decision: DecisionSection | None = None        # --check; None without it
    # Facts for the plain-English summary (summary.py)
    deadline: str | None = None                    # deadline of the current GW as the API gives it (UTC)
    squad_value_high: float | None = None          # upper bound of the squad's selling value; None = exact
    no_transfer: dict | None = None                # decision.transfer_gain(); None = not computed
    formations: list = field(default_factory=list)  # chips.formation_values() for the current GW; [] = none
    chip_plan: ChipPlan | None = None              # plan with the suggested chip; None = no suggestion


def optimize(client, opts):
    """Run the optimizer for opts.team_id with data from client (api.FplClient or a fake)."""
    require_pulp_4()
    if opts.time_limit is None and (opts.chip == 'WC' or opts.check == 'WC'):
        # A Wildcard solve often needs more than the general default (see milp.WILDCARD_TIME_LIMIT);
        # an explicit --time-limit is kept. With --check WC the main plan, Z+ and Z(D) took at most
        # 552 s on 8 squads of past seasons (bench_decision.py), within 900 / 1.2. --check FH (at
        # most 120 s) keeps the general default.
        opts = replace(opts, time_limit=WILDCARD_TIME_LIMIT)
    with collect() as warnings:
        return _optimize(client, opts, warnings)


def _optimize(client, opts, warnings):
    t_start = time.time()
    team_id, user_ft, chip_used, min_chance = opts.team_id, opts.ft, opts.chip, opts.min_chance
    lookahead, override_budget, max_hits, explain = opts.lookahead, opts.override_budget, opts.max_hits, opts.explain
    use_vice, use_bench, time_limit, solver = opts.use_vice, opts.use_bench, opts.time_limit, opts.solver
    log.info(f"[*] MILP Optimizer | Team: {team_id} | Lookahead: {lookahead} GWs")

    bootstrap = client.bootstrap()
    current_gw = get_current_gw(bootstrap['events'])

    # The planning horizon is a list of gameweeks, e.g. [8, 9, 10]. With a Free Hit the later
    # GWs are planned from the squad it reverts to.
    horizon = [g for g in range(current_gw, current_gw + lookahead) if g <= 38]
    gw_weight = {g: TIME_DECAY_RATE ** (g - current_gw) for g in horizon}
    log.info(f"[*] Planning horizon: GW{horizon[0]}-GW{horizon[-1]} | weights: "
             + ", ".join(f"GW{g}={w:.2f}" for g, w in gw_weight.items()))
    check_gw = _check_decision_inputs(opts, horizon, bootstrap)    # None without --check

    history = client.entry_history(team_id)     # first, so that an unknown team id stops the run at once
    all_fixtures = client.fixtures()                                # the whole season, one request
    # xP for every remaining GW, not only the horizon: the chip estimates compare GWs up to the
    # end of each chip's window (GW19 or GW38). The MILP uses only the horizon.
    ext_gws = list(range(current_gw, 39))
    fixtures_map = build_fixture_map(current_gw, len(ext_gws), all_fixtures)

    # The model's inputs come from finished GWs of this season only.
    hist, history_gws = fetch_history(client, bootstrap, all_fixtures, current_gw)
    pos_of = {p['id']: p['element_type'] for p in bootstrap['elements']}
    price_of = {p['id']: p['now_cost'] / 10.0 for p in bootstrap['elements']}
    # GW from which each player is at his current club (bootstrap field team_join_date)
    deadlines = {e['id']: pd.Timestamp(e['deadline_time']) for e in bootstrap['events']
                 if e.get('deadline_time')}
    join_dates = {p['id']: p.get('team_join_date') for p in bootstrap['elements']}
    if deadlines and any(join_dates.values()):
        start_gw_of = xpm.first_gw_at_club(join_dates, deadlines)
    else:  # field missing from the API: the minutes model uses all GWs
        log.warning("[WARNING] deadline_time / team_join_date missing; minutes model uses all GWs.",
                    extra={'code': 'join_dates_missing'})
        start_gw_of = None
    hist = correct_past_clubs(client, hist, start_gw_of, all_fixtures)
    feats, team_rating, league_xg = xpm.build_features(hist, pos_of, current_gw, price_of, start_gw_of,
                                                        team_prior=opts.team_prior)
    # A GW that is not final yet (bonus points or corrections pending) is missing from hist. The
    # ages stay calendar ages, so W is smaller and the minutes model shrinks more toward its
    # prior; this is intended and only reported here.
    if not hist.empty and hist['gw'].max() < current_gw - 1:
        log.info(f"[INFO] GW{current_gw - 1} is not final yet: the minutes model uses data up to "
                 f"GW{int(hist['gw'].max())} (its estimates are shrunk more towards the prior).",
                 extra={'code': 'previous_gw_not_final'})
    if league_xg is None:
        log.warning("[WARNING] No finished GW yet: every player uses FPL's ep_next (fallback).",
                    extra={'code': 'no_history'})

    # Number of matches per (team, GW): 0 = blank, 2 = double.
    team_ids = [t['id'] for t in bootstrap['teams']]
    n_matches = {(t, g): 0 for t in team_ids for g in ext_gws}
    for t, matches in fixtures_map.items():
        for m in matches:
            n_matches[(t, m['gw'])] += 1
    # Display only; the fallbacks keep a renamed API field from crashing the run.
    team_name = {t['id']: t.get('short_name') or t.get('name') or str(t['id']) for t in bootstrap['teams']}
    gw_fixtures = []
    for g in horizon:
        blank = [team_name[t] for t in team_ids if n_matches[(t, g)] == 0]
        double = [team_name[t] for t in team_ids if n_matches[(t, g)] >= 2]
        if blank or double:
            gw_fixtures.append((g, blank, double))
            log.info(f"[*] GW{g}: blank: {', '.join(blank) or '-'} | double: {', '.join(double) or '-'}")

    # The current squad is loaded before the player filter, which keeps every owned player.
    ft0 = None   # None = unlimited free transfers (before the team's first deadline)
    ft_api, ft_source = None, 'unlimited'
    # A team created during the season has an empty 'current' list until its first deadline has
    # passed, and no picks yet (asking for them returns a misleading 404). It starts like a GW1
    # team: no squad, GBP 100.0m, unlimited transfers.
    # [assumption] The API returns current = [] for such a team (checked on the fake API only).
    new_team = current_gw == 1 or not history.get('current')
    if new_team:
        current_squad = []
        bank = 0.0
        sell_price = {}
    else:
        # Squad after a possible Free Hit revert, bank, selling prices
        current_squad, bank, sell_price, sell_hi = load_current_squad(client, team_id, current_gw, bootstrap,
                                                                      history)
        # Free transfers rebuilt from the GW history; --ft overrides
        ft_api, issues = free_transfers_from_history(history, current_gw)
        for msg in issues:
            log.warning(f"[WARNING] Free-transfer rebuild: {msg}", extra={'code': 'ft_rebuild'})
        if user_ft is not None:
            ft0, ft_source = user_ft, 'override'
            log.info(f"[*] Free transfers: {ft0} (--ft; rebuilt from history: {ft_api})")
        elif issues:
            raise UserActionError("The rebuilt free-transfer count does not match the hit costs in the API. "
                                  "Pass the number shown in the app with --ft.")
        else:
            ft0, ft_source = ft_api, ('history' if ft_api is not None else 'unlimited')
            log.info(f"[*] Free transfers: {ft0} (rebuilt from history; --ft overrides)")
    if ft0 is None:
        log.info("[*] Transfers are unlimited this GW (first deadline of the team).")

    # Chip sets not played yet (bootstrap-static windows minus the entry history). The main plan
    # has no chip variables: with every chip free, the MILP at lookahead 5 stopped at the time
    # limit with a gap of 117 points and a worse plan than without chips. --chip forces a chip in
    # the current GW.
    chip_windows, chip_rows, chip_warn, chip_src = available_chips(bootstrap, history, current_gw)
    for msg in chip_warn:
        log.warning(f"[WARNING] Chips: {msg}", extra={'code': 'chips'})
    if new_team:
        # Before the team's first deadline transfers are unlimited anyway, so a Wildcard gains
        # nothing and a Free Hit squad would revert to no squad at all. Only BB and TC are
        # computed.
        chip_windows = {cp: w for cp, w in chip_windows.items() if cp not in ('WC', 'FH')}
    # --chip is checked against the sets still available, before any solve.
    active_now = chips_active_now(history, current_gw)
    _check_chip_available(chip_used, current_gw, chip_windows, chip_rows, active_now, new_team)
    if active_now:                      # one chip per GW: the others open one GW later
        chip_windows = {cp: [(max(s, current_gw + 1), e) for s, e in w if e > current_gw]
                        for cp, w in chip_windows.items()}

    explain_names = {n.strip().lower() for n in explain.split(',')} if explain else set()
    explained = []
    players = []
    for p in bootstrap['elements']:
        chance = p['chance_of_playing_next_round']
        available = chance is None or chance >= min_chance  # None = no injury news
        back = None if available else return_date(p.get('news'), p.get('news_added'))

        pos = p['element_type']
        team = p['team']
        ep_next = float(p.get('ep_next') or 0.0)
        f = feats.get(p['id'])
        # Players with no GW yet at their current club (GW1, new signings) use FPL's ep_next per
        # match instead of the model, never in addition to it. A player who has been at the club
        # all season without playing stays in the model (P(appear) near 0).
        source = 'model' if f is not None else 'FPL ep'
        n_next = n_matches.get((team, current_gw), 0)
        # ep_next already contains the chance of playing (measured: with 75% it is 0.75 of the form), so
        # it is taken out here and applied once below, to the next GW only.
        if n_next > 0 and chance != 0:
            fallback_per_match = ep_next / n_next / (1.0 if chance is None else chance / 100.0)
        else:
            fallback_per_match = float(p.get('points_per_game') or 0.0)

        # xp_gw[g] = sum of match_xp over the team's matches in GW g.
        xp_gw = {g: 0.0 for g in ext_gws}
        # P(no appearance in GW g) = product over his matches of (1 - P(appear)); a blank GW
        # gives P(appear) = 0. [assumption] The matches of a double GW are independent.
        # The vice-captain and autosub terms use the same shrunk Papp as the xP.
        p_match = f['Papp'] if f is not None else fallback_papp(fallback_per_match)
        p_none = {g: 1.0 for g in ext_gws}
        comp_now = {}
        for match in fixtures_map.get(team, []):
            g = match['gw']
            share = 1.0
            if not available and g != current_gw:
                # Without a kickoff time (match not scheduled yet) the GW's deadline stands for it
                share = later_share(chance, back, match['kickoff'] or deadlines.get(g))
            p_none[g] *= 1.0 - p_match * share
            if f is not None:
                c = xpm.match_xp(f, pos, team_rating.get(team, xpm.NEUTRAL_TEAM),
                                 team_rating.get(match['opp'], xpm.NEUTRAL_TEAM), match['is_home'], league_xg)
                mx = sum(c.values())
                if g == current_gw:
                    for k_, v_ in c.items():
                        comp_now[k_] = comp_now.get(k_, 0.0) + v_
            else:
                mx = fallback_per_match
            mx *= share
            if g == current_gw and chance is not None:
                # FPL's own probability (e.g. 75) scales the next GW only.
                # [assumption] The percentage is taken at face value.
                mx *= chance / 100.0
            xp_gw[g] += mx

        papp_gw = {g: 1.0 - p_none[g] for g in ext_gws}
        if chance is not None:
            papp_gw[current_gw] *= chance / 100.0
        if not available:
            # Below --min-chance counts as not playing in the next GW, the only one that
            # chance_of_playing_next_round describes; the later ones are scaled above.
            xp_gw[current_gw] = papp_gw[current_gw] = 0.0
            # Out of the pool if he has no xP in the horizon, except the user's own players: their
            # selling price counts in the budget, and the solver can bench or sell them. The
            # players of a decision check also stay (FPL lets an injured player be captain), so
            # that the decision can be solved.
            if not any(xp_gw[g] for g in horizon) and p['id'] not in current_squad \
                    and p['id'] != opts.check_captain and p['id'] not in (opts.check_in or ()) \
                    and p['id'] not in (opts.check_squad or ()):
                continue

        if p['web_name'].lower() in explain_names:
            explained.append(_explain_entry(p, f, comp_now, xp_gw, source, chance, team_name, horizon))

        players.append({
            'id': p['id'], 'name': p['web_name'], 'team': team,
            # 'cost' is what the player costs against the budget: the selling price for an owned
            # player (keeping him means not receiving it), now_cost for the others.
            'position': pos, 'cost': sell_price.get(p['id'], p['now_cost'] / 10.0),
            'xp_gw': {g: round(x, 2) for g, x in xp_gw.items()},
            'papp_gw': papp_gw,             # P(appears at least once) per GW
            'available': available,
            'price': p['now_cost'] / 10.0,  # purchase price (re-buy price for an owned player)
            'ep_next': ep_next, 'source': source,
        })
    found = {e.name.lower() for e in explained}
    explain_not_found = sorted(explain_names - found)

    df = pd.DataFrame(players)

    squad_sell_value = squad_value_high = None
    if new_team:                      # GW1 or a team created during the season
        total_budget = override_budget if override_budget else 100.0
        budget_source = 'override' if override_budget else 'default'
    else:
        # Budget = selling value of the squad + bank. With cost = selling price for owned
        # players, 'sum of costs <= budget' means that each sale returns the selling price and
        # each purchase costs now_cost. Unavailable squad players are in df, so their cost counts.
        squad_sell_value = df[df['id'].isin(current_squad)]['cost'].sum()
        # Upper bound for the summary; not needed with an exact budget from the user
        squad_value_high = None if override_budget else float(sum(sell_hi[i] for i in current_squad))
        if override_budget:
            total_budget, budget_source = override_budget, 'override'
            log.info(f"[*] Budget (--override-budget): £{total_budget:.1f}m "
                     f"(computed: £{squad_sell_value + bank:.1f}m)")
        else:
            total_budget, budget_source = squad_sell_value + bank, 'computed'
            log.info(f"[*] Budget: £{total_budget:.1f}m = squad selling value £{squad_sell_value:.1f}m "
                     f"+ bank £{bank:.1f}m")

    # Plain dicts keyed by player id: the MILP needs fast lookups, not a DataFrame.
    ids = df['id'].tolist()
    pos_dict = dict(zip(df['id'], df['position'], strict=True))
    cost_dict = dict(zip(df['id'], df['cost'], strict=True))
    avail_dict = dict(zip(df['id'], df['available'], strict=True))
    source_dict = dict(zip(df['id'], df['source'], strict=True))
    name_of = dict(zip(df['id'], df['name'], strict=True))
    team_of = dict(zip(df['id'], df['team'], strict=True))
    pool = {
        'ids': ids, 'pos': pos_dict, 'team': team_of, 'avail': avail_dict,
        'price': dict(zip(df['id'], df['price'], strict=True)),
        'sell': {i: cost_dict[i] for i in current_squad if i in cost_dict},
        'xp': {(i, g): x for i, xg in zip(df['id'], df['xp_gw'], strict=True) for g, x in xg.items()},
        'papp': {(i, g): p_ for i, pg in zip(df['id'], df['papp_gw'], strict=True) for g, p_ in pg.items()},
    }
    xp_dict = pool['xp']
    start_squad = [i for i in current_squad if i in cost_dict]
    t_solve = time.time()

    res = plan_squad(pool, horizon, gw_weight, start_squad, total_budget, ft0, chip_used,
                     max_hits, use_vice, use_bench, time_limit, solver)

    # The solver does not raise on failure; it only sets the status.
    if 'plan' not in res:
        raise SolverError(f"Solver status: {res['status']}. No valid plan exists under these constraints.\n"
                          f"        Check --override-budget, --min-chance, --ft and --max-hits.")
    plan = res['plan']
    now = plan[current_gw]
    gap_txt = f"{res['gap']:.2f}" if res['gap'] is not None else "unknown"
    log.info(f"[*] Solved with {res['solver']} in {res['seconds']:.1f} s ({res['passes']} pass(es) for the "
             f"bench weights); proven within {gap_txt} weighted points of the best plan of this model")
    if res.get('beta_change', 0.0) > BENCH_BETA_TOL:
        log.info(f"[*] Bench weights still changed by {res['beta_change']:.2f} after {res['passes']} passes "
                 f"(they depend on the chosen XI); the best plan of these passes is used.", extra={'code': 'bench_not_converged'})
    if not res['proven']:
        log.info(f"[*] Time limit reached before the {MIP_REL_GAP:.2%} target: a longer --time-limit "
                 f"can only improve the plan or tighten the gap.", extra={'code': 'time_limit'})

    def outputs(res):
        """Output rows of a plan result: the main plan, or the plan with the suggested chip."""
        plan, now = res['plan'], res['plan'][current_gw]
        # Squad of the current GW with roles
        n_now = {i: n_matches[(team_of[i], current_gw)] for i in ids}
        squad_rows = []
        for i in now['squad']:
            if i == now['captain']:
                role = 'Captain'
            elif i == now['vice']:
                role = 'Vice'                       # counts as a starter in evaluate
            elif i in now['xi']:
                role = 'Start'
            else:
                role = 'Bench'
            squad_rows.append(SquadRow(
                id=i, name=name_of[i], team=team_of[i], position=POSITION_NAME[pos_dict[i]], pos_id=pos_dict[i],
                cost=cost_dict[i], xp_now=xp_dict[(i, current_gw)], papp_now=pool['papp'][(i, current_gw)],
                xp_horizon=sum(gw_weight[g] * xp_dict[(i, g)] for g in horizon), n_matches_now=n_now[i],
                role=role, bench_slot=now['bench'].index(i) if i in now['bench'] else -1,
                action='KEEP' if i in current_squad else 'BUY', available=bool(avail_dict[i]),
                source=source_dict[i]))
        # XI by position, then the bench in its order (GK first, then outfield slots 1-3)
        squad_rows.sort(key=lambda r: (r.role == 'Bench', r.bench_slot, r.pos_id))

        # The whole plan. Only the current GW is a decision now; later GWs are re-planned every
        # week with new data.
        plan_rows = []
        for g in horizon:
            pg = plan[g]
            by_pos = lambda lst: sorted(lst, key=lambda i: pos_dict[i])   # pair sales and buys by position
            # strict=False: a new team buys 15 players and sells none
            moves = [Transfer(o, name_of[o], n, name_of[n])
                     for o, n in zip(by_pos(pg['out']), by_pos(pg['in']), strict=False)]
            unlimited = (g == current_gw and ft0 is None) or pg['chip'] in ('WC', 'FH')
            plan_rows.append(PlanGW(
                gw=g, chip=pg['chip'], ft=None if unlimited else pg['ft'], ft_unlimited=unlimited, transfers=moves,
                hits=pg['hits'], captain_id=pg['captain'], captain_name=name_of[pg['captain']],
                vice_id=pg['vice'], vice_name=name_of[pg['vice']] if pg['vice'] is not None else None,
                squad=list(pg['squad']), xi=list(pg['xi']), bench=list(pg['bench'])))

        # Each sale of the current GW with the selling price it returns
        sales_now = [(i, name_of[i], cost_dict[i], bool(avail_dict[i])) for i in now['out']] if not new_team else []

        # Expected points of the current GW, split into their parts (chip effects included)
        bb = now['chip'] == 'BB'
        mult = 2.0 if now['chip'] == 'TC' else 1.0
        xi_pts = sum(xp_dict[(i, current_gw)] for i in (now['squad'] if bb else now['xi']))
        cap_pts = mult * xp_dict[(now['captain'], current_gw)]
        vice_pts = 0.0
        if now['vice'] is not None:
            vice_pts = mult * (1.0 - pool['papp'][(now['captain'], current_gw)]) * xp_dict[(now['vice'], current_gw)]
        bench_pts, beta_now = 0.0, None
        if use_bench and not bb:
            gk_start = next(i for i in now['xi'] if pos_dict[i] == 1)
            bench_gk = [i for i in now['bench'] if pos_dict[i] == 1]
            bench_pts += sum((1.0 - pool['papp'][(gk_start, current_gw)]) * xp_dict[(i, current_gw)] for i in bench_gk)
            outs = [i for i in now['bench'] if pos_dict[i] != 1]
            beta_now = res['beta'][current_gw]
            bench_pts += sum(beta_now[k] * xp_dict[(i, current_gw)] for k, i in enumerate(outs))
        hit_pts = HIT_COST * now['hits']
        expected = ExpectedPoints(xi=xi_pts, captain=cap_pts, vice=vice_pts, autosubs=bench_pts, hits=hit_pts,
                                  total=xi_pts + cap_pts + vice_pts + bench_pts - hit_pts,
                                  bench_weights=list(beta_now) if beta_now is not None else None)
        return squad_rows, plan_rows, sales_now, expected

    squad_rows, plan_rows, sales_now, expected = outputs(res)
    n_fb = sum(1 for p in players if p['source'] != 'model')
    if n_fb:
        log.info(f"[*] {n_fb} player(s) with no GW at their current club yet use FPL's ep_next (marked '(FPL ep)').")

    # Gain of this GW's transfers over making none, for the summary. Not with WC/FH (their
    # transfers are free) nor before the first deadline (no squad to keep).
    no_transfer, no_transfer_s = None, 0.0
    solves = {}                                     # the 'no transfer' solve, reused by --check TRANSFERS
    if opts.transfer_gain and now['in'] and not new_team and now['chip'] not in ('WC', 'FH'):
        no_transfer, no_transfer_s = transfer_gain(pool, horizon, gw_weight, start_squad, total_budget, ft0, res,
                                                   chip_used, max_hits, use_vice, use_bench,
                                                   (time_limit or SOLVER_TIME_LIMIT) - res['seconds'], solver,
                                                   solves=solves)
        if no_transfer is not None:
            log.info(f"[*] Transfers vs no transfer: {no_transfer['this_gw']:+.2f} in GW{current_gw}, "
                     f"{no_transfer['next_gws']:+.2f} over the horizon (unweighted); solved in {no_transfer_s:.1f} s")
        else:
            log.info("[*] Transfers vs no transfer: not computed in the time limit.",
                     extra={'code': 'no_transfer_not_computed'})
    # Every formation of the current GW's squad (--details); not with Bench Boost (all 15 score)
    formations, formations_s = [], 0.0
    if opts.formations and now['chip'] != 'BB':
        t_f = time.time()
        left = (time_limit or SOLVER_TIME_LIMIT) - res['seconds'] - no_transfer_s
        formations = formation_values(pool, now['squad'], current_gw, now['chip'] or 'NONE', use_vice, use_bench,
                                      solver, time_limit=min(60.0, left))
        formations_s = time.time() - t_f
        if any(f['points'] is None for f in formations):
            log.info("[*] Formations: not every formation was computed in the time limit.",
                     extra={'code': 'formations_not_computed'})
    spent = res['seconds'] + no_transfer_s + formations_s   # one time limit for the whole run

    # The decision check runs before the chip analysis: the user asked for it.
    decision, decision_s = None, 0.0
    if check_gw is not None:
        decision = _decision_section(opts, check_gw, chip_windows, chip_rows, pool, horizon, gw_weight, start_squad,
                                     total_budget, ft0, res, name_of, avail_dict, spent,
                                     no_transfer_result=solves.get('no_transfer') if chip_used == 'NONE' else None)
        if decision.result is not None:
            decision_s = decision.result['seconds']
            log.info(f"[*] Decision check: {decision.chip} GW{decision.gw}: {decision_s:.1f} s")

    # Chip suggestions (opportunity costs)
    chips = ChipSection(source=chip_src, sets=list(chip_rows), status='computed')
    t_chips = time.time()
    chip_plans = {}
    if not opts.chip_report:
        chips.status = 'skipped_flag'
    elif chip_used != 'NONE':
        chips.status = 'skipped_chip'
    else:
        time_left = (time_limit or SOLVER_TIME_LIMIT) - spent - decision_s
        rep = chip_report(pool, horizon, gw_weight, plan, start_squad, total_budget, ft0, chip_windows,
                          max_hits, use_vice, use_bench, time_left, solver,
                          main_result=res)          # reused when the horizon is at most 3 GWs
        chips.window, chips.exact, chips.error, chips.estimates = rep['window'], rep['exact'], rep['gap'], rep['est']
        chip_plans = rep['plans']
        chips.not_computed = list(rep['skipped'])
        if not rep['window']:
            chips.status = 'no_chip_now'
        else:
            chips.advice = advise(rep, current_gw)
        if rep['skipped']:
            log.info(f"[*] Time limit: not computed: {', '.join(rep['skipped'])} (raise --time-limit).",
                     extra={'code': 'chips_not_computed'})
        chips.seconds = time.time() - t_chips
        log.info(f"[*] Chip analysis: {chips.seconds:.1f} s")
    chips_s = time.time() - t_chips

    # The plan with the suggested chip, so that the user does not have to run again with --chip X:
    # the same solve as such a run, in the time left of the same limit. Only a complete solve is
    # shown.
    chip_plan = None
    pick = (chips.advice or {}).get('pick')
    if opts.chip_plan and pick is not None and chip_used == 'NONE':
        chip_plan = ChipPlan(chip=pick, status='not_computed')
        left = (time_limit or SOLVER_TIME_LIMIT) - spent - decision_s - chips_s
        if left >= MIN_PASS_SECONDS:
            t_cp = time.time()
            cres = plan_squad(pool, horizon, gw_weight, start_squad, total_budget, ft0, pick,
                              max_hits, use_vice, use_bench, left, solver)
            chip_plan.seconds = time.time() - t_cp
            if 'plan' in cres and cres['complete']:
                chip_plan.status = 'computed'
                chip_plan.squad, chip_plan.plan, chip_plan.sales_now, chip_plan.expected_now = outputs(cres)
                chip_plan.solver = SolverInfo(name=cres['solver'], seconds=cres['seconds'], passes=cres['passes'],
                                              proven=cres['proven'], gap=cres['gap'], objective=cres['objective'],
                                              beta_change=cres.get('beta_change', 0.0))
        log.info(f"[*] Plan with {pick}: {chip_plan.status.replace('_', ' ')} ({chip_plan.seconds:.1f} s)")

    log_written = None
    if opts.write_log:
        # Players in the pool only for a later GW are not logged: they are predicted to miss this one
        logged = [p for p in players if p['available'] or p['id'] in current_squad]
        log_predictions(current_gw, logged, {r.id: r.role for r in squad_rows}, opts.log_path,
                        season_of(bootstrap['events']), team_id)
        log_written = opts.log_path
    else:
        log.info(f"[*] Predictions not written to {opts.log_path} (--no-log).")

    return OptimizeResult(
        options=opts, current_gw=current_gw, horizon=horizon, weights=gw_weight, history_gws=history_gws,
        history_rows=len(hist), gw_fixtures=gw_fixtures, ft=ft0, ft_source=ft_source, ft_rebuilt=ft_api,
        budget=total_budget, squad_value=squad_sell_value, bank=bank, budget_source=budget_source,
        squad=squad_rows, plan=plan_rows, sales_now=sales_now, expected_now=expected,
        solver=SolverInfo(name=res['solver'], seconds=res['seconds'], passes=res['passes'], proven=res['proven'],
                          gap=res['gap'], objective=res['objective'], beta_change=res.get('beta_change', 0.0)),
        chips=chips, fallback_players=n_fb, explain=explained, explain_not_found=explain_not_found,
        log_written=log_written, warnings=warnings,
        timings={'data_s': t_solve - t_start, 'solve_s': res['seconds'], 'no_transfer_s': no_transfer_s,
                 'formations_s': formations_s, 'chips_s': chips_s,
                 'chip_plan_s': chip_plan.seconds if chip_plan is not None else 0.0,
                 'total_s': time.time() - t_start},
        api_stats=dict(getattr(client, 'stats', {})),
        state=EngineState(pool=pool, plan_result=res, horizon=horizon, weights=gw_weight, start_squad=start_squad,
                          budget=total_budget, ft0=ft0, players=players, chip_plans=chip_plans),
        decision=decision,
        deadline=next((e.get('deadline_time') for e in bootstrap['events'] if e['id'] == current_gw), None),
        squad_value_high=squad_value_high, no_transfer=no_transfer, formations=formations,
        chip_plan=chip_plan)


def fallback_papp(ep_per_match):
    """P(appears in a match) of a player without a GW at his club; see FALLBACK_PAPP_BASE."""
    return min(FALLBACK_PAPP_MAX, FALLBACK_PAPP_BASE + FALLBACK_PAPP_PER_EP * max(0.0, ep_per_match))


def _chip_unavailable_message(chip, gw, chip_rows):
    """Why `chip` cannot be played in GW`gw`: the state of each of its sets (shared by --chip and --check)."""
    why = "no Free Hit in two gameweeks in a row" if chip == 'FH' and _fh_before(chip_rows, gw) else \
        "one chip per gameweek"
    states = [f"GW{s}-{e} {st}" + (f" from GW{gw + 1} ({why})" if st == 'available' and s <= gw <= e else "")
              for cp, s, e, st in chip_rows if cp == chip]
    return f"{chip} cannot be played in GW{gw}: " + (", ".join(states) or "no set")


def _fh_before(chip_rows, gw):
    """True if a Free Hit was played in the GW before `gw`."""
    return any(cp == 'FH' and st == f"played GW{gw - 1}" for cp, _, _, st in chip_rows)


def _check_chip_available(chip, gw, chip_windows, chip_rows, active_now, new_team):
    """Require --chip to be playable in GW`gw`.

    Playable means a set of the chip that is open and not played, or the chip already active for
    this GW (before its deadline). Otherwise the plan could not be played."""
    if chip == 'NONE' or chip in active_now:
        return
    if active_now:
        raise InputError(f"{', '.join(sorted(active_now))} is already active in GW{gw}: one chip per gameweek")
    if new_team and chip in ('WC', 'FH'):
        raise InputError(f"{chip} cannot be played before the team's first deadline: transfers are unlimited, "
                         f"so it changes nothing")
    if not any(s <= gw <= e for s, e in chip_windows.get(chip, [])):
        raise InputError(_chip_unavailable_message(chip, gw, chip_rows))


def _decision_section(opts, gw, chip_windows, chip_rows, pool, horizon, gw_weight, start_squad, budget, ft0, res,
                      name_of, avail_dict, spent, no_transfer_result=None):
    """Decision check: rules of the game that need the team's data, then decision.check_decision."""
    chip, cap = opts.check, opts.check_captain
    sec = DecisionSection(chip=chip, gw=gw, captain_id=cap, captain_name=name_of.get(cap), status='invalid')
    if chip in SQUAD_CHIPS:
        # The user's squad is part of the decision, so it is shown even when a rule stops the check.
        sec.squad = list(opts.check_squad)
        for i in sec.squad:
            sec.names[i] = name_of[i]             # every id is in the pool (kept by the filter above)
    if chip == 'TRANSFERS':
        return _transfers_section(sec, opts, pool, horizon, gw_weight, start_squad, budget, ft0, res, name_of,
                                  avail_dict, spent, no_transfer_result)
    if chip in SQUAD_CHIPS and not start_squad:
        # Before the team's first deadline transfers are unlimited and there is no squad to return to
        sec.violations.append({'code': 'chip_unavailable', 'message': f"{chip} cannot be checked before the team's "
                               f"first deadline: transfers are unlimited, so it changes nothing"})
        log.warning(f"[WARNING] Decision check: {sec.violations[0]['message']}", extra={'code': 'decision_invalid'})
        return sec
    window_end = next((e for s, e in chip_windows.get(chip, []) if s <= gw <= e), None)
    if chip == 'FH' and window_end is None and _fh_before(chip_rows, gw):
        window_end = next((e for cp, s, e, st in chip_rows if cp == 'FH' and st == 'available' and s <= gw <= e),
                          None)                       # _squad_chip_section gives the exact rule
    if window_end is None:
        # Played already, its window ended, or no unplayed set covers this GW
        sec.violations.append({'code': 'chip_unavailable', 'message': _chip_unavailable_message(chip, gw, chip_rows)})
        log.warning(f"[WARNING] Decision check: {sec.violations[0]['message']}", extra={'code': 'decision_invalid'})
        return sec
    if chip in SQUAD_CHIPS:
        return _squad_chip_section(sec, opts, window_end, chip_rows, pool, horizon, gw_weight, start_squad, budget,
                                   ft0, res, name_of, avail_dict, spent)
    if cap is not None and not avail_dict.get(cap, False) and pool['xp'][(cap, gw)] == 0:
        sec.notes.append({'code': 'captain_unavailable',
                          'message': f"{sec.captain_name} is below --min-chance: his xP is 0 (the armband "
                                     f"may pass to the vice-captain)"})
    # The check gets what is left of the run's time limit; at least 1 ms, because 0 means
    # "the default" to check_decision.
    time_left = max((opts.time_limit or SOLVER_TIME_LIMIT) - spent, 0.001)
    sec.result = check_decision(pool, horizon, gw_weight, start_squad, budget, ft0, res, chip, gw, cap,
                                opts.max_hits, opts.use_vice, opts.use_bench, time_left, opts.solver,
                                window_end=window_end)
    _finish_section(sec, name_of)
    bought = sec.result.get('captain_bought')
    if cap is not None and bought is not None:
        sec.notes.append({'code': 'captain_bought',
                          'message': f"{sec.captain_name} is not in your squad: the plan of the decision buys "
                                     f"him in GW{bought} (the transfer counts in the decision)"})
    return sec


def _finish_section(sec, name_of):
    """Status, verdict and the names of the players of the two plans of a solved check."""
    sec.status = sec.result['status']
    sec.verdict = verdict(sec.result)
    for key in ('plan_best', 'plan_decision'):
        pg = sec.result.get(key)
        if pg is not None:
            for i in set(pg['squad']) | set(pg['in']) | set(pg['out']):
                sec.names[i] = name_of[i]


def _transfers_section(sec, opts, pool, horizon, gw_weight, start_squad, budget, ft0, res, name_of, avail_dict,
                       spent, no_transfer_result=None):
    """Check the user's transfers of the current GW.

    The rules of the game come first (the new squad must be a valid FPL squad within the budget);
    a broken rule makes the check 'invalid' with no solve."""
    outs, ins = list(opts.check_out), list(opts.check_in)
    sec.transfers_out, sec.transfers_in = outs, ins
    for i in outs + ins:
        sec.names[i] = name_of.get(i, str(i))     # an unavailable player you do not own is not in the pool
    owned = set(start_squad)
    bad = [sec.names[i] for i in outs if i not in owned]
    if bad:
        sec.violations.append({'code': 'not_owned', 'message': f"not in your squad, so they cannot be sold: "
                                                                f"{', '.join(bad)}"})
    bad = [name_of[i] for i in ins if i in owned]
    if bad:
        sec.violations.append({'code': 'already_owned', 'message': f"already in your squad: {', '.join(bad)}"})
    if not sec.violations:
        squad = [i for i in start_squad if i not in outs] + ins
        sec.violations += _squad_violations(squad, start_squad, pool, name_of, budget,
                                            ": sell and buy the same positions")
        if ft0 is not None and opts.max_hits is not None and len(ins) - ft0 > opts.max_hits:
            # Not a rule of the game but the user's own cap, under which the decision has no plan
            sec.violations.append({'code': 'max_hits', 'message': f"{len(ins) - ft0} hit(s) needed, above "
                                                                   f"--max-hits {opts.max_hits}"})
    if sec.violations:
        for v in sec.violations:
            log.warning(f"[WARNING] Decision check: {v['message']}", extra={'code': 'decision_invalid'})
        return sec
    for i in ins:
        if not avail_dict.get(i, False):
            zero = [g for g in horizon if pool['xp'][(i, g)] == 0]
            where = "for the whole horizon" if zero == horizon else "in " + ", ".join(f"GW{g}" for g in zero)
            sec.notes.append({'code': 'player_unavailable',
                              'message': f"{name_of[i]} is below --min-chance: his xP is 0 {where}"})
    if ft0 is not None and len(ins) > ft0:
        k = len(ins) - ft0
        sec.notes.append({'code': 'hits', 'message': f"{len(ins)} transfers with {ft0} free: {k} hit(s), "
                                                       f"-{4 * k} points (counted in G)"})
    time_left = max((opts.time_limit or SOLVER_TIME_LIMIT) - spent, 0.001)
    sec.result = check_decision(pool, horizon, gw_weight, start_squad, budget, ft0, res, 'TRANSFERS', sec.gw, None,
                                opts.max_hits, opts.use_vice, opts.use_bench, time_left, opts.solver, squad=squad,
                                z0_result=no_transfer_result)       # Z0 = the 'no transfer' solve
    _finish_section(sec, name_of)
    return sec


def _squad_violations(squad, start_squad, pool, name_of, budget, hint=""):
    """Rules of the game for a new 15-man squad (transfers, WC, FH).

    2/5/5/3, at most 3 per club, and the budget. Returns [{'code', 'message'}], [] = valid."""
    out, owned = [], set(start_squad)
    pos, team = pool['pos'], pool['team']
    counts = {p_: sum(1 for i in squad if pos[i] == p_) for p_ in (1, 2, 3, 4)}
    if counts != {1: 2, 2: 5, 3: 5, 4: 3}:
        out.append({'code': 'positions', 'message': "the new squad needs 2 GK, 5 DEF, 5 MID, 3 FWD "
                    f"(it would have {counts[1]}, {counts[2]}, {counts[3]}, {counts[4]}){hint}"})
    over = sorted({team[i] for i in squad if sum(1 for j in squad if team[j] == team[i]) > 3})
    if over:
        out.append({'code': 'club_limit', 'message': "more than 3 players from one club: "
                    + ", ".join(", ".join(name_of[i] for i in squad if team[i] == t) for t in over)})
    # Budget in whole tenths of GBPm, as the game counts it (no float rounding at the limit): a kept
    # player costs his selling price, a bought one his current price. With constant prices this is
    # the cheapest the squad can cost in any plan, so the squad fits the budget in some plan if and
    # only if it passes.
    cost = sum(round(10 * pool['sell'][i]) if i in owned else round(10 * pool['price'][i]) for i in squad)
    if cost > round(10 * budget):
        out.append({'code': 'over_budget', 'message': f"the new squad costs £{cost / 10:.1f}m, "
                    f"£{(cost - round(10 * budget)) / 10:.1f}m over the budget of £{budget:.1f}m"})
    return out


def _squad_chip_section(sec, opts, window_end, chip_rows, pool, horizon, gw_weight, start_squad, budget, ft0, res,
                        name_of, avail_dict, spent):
    """Check a Wildcard or Free Hit with the user's squad in GW sec.gw.

    The caller has checked the chip's window and set the squad and its names. The rules of the game
    come first (positions, clubs, budget, a Free Hit in two GWs in a row); a broken rule makes the
    check 'invalid' with no solve."""
    chip, gw, squad = sec.chip, sec.gw, sec.squad
    sec.violations += _squad_violations(squad, start_squad, pool, name_of, budget)
    if chip == 'FH' and gw == horizon[0] and _fh_before(chip_rows, gw):
        # No Free Hit in two GWs in a row; for a later GW the plans play no other chip
        sec.violations.append({'code': 'fh_consecutive', 'message': f"a Free Hit was played in GW{gw - 1}: "
                               f"no Free Hit in GW{gw}"})
    if sec.violations:
        for v in sec.violations:
            log.warning(f"[WARNING] Decision check: {v['message']}", extra={'code': 'decision_invalid'})
        return sec
    if gw == horizon[0]:
        k = len(set(squad) - set(start_squad))
        sec.notes.append({'code': 'changes', 'message': f"{k} change(s) to your squad, free with the {chip}"})
    else:
        sec.notes.append({'code': 'budget_today', 'message': f"budget at today's prices (GW{gw} is "
                          f"{gw - horizon[0]} GW(s) ahead)"})
    out = [name_of[i] for i in squad if not avail_dict.get(i, False) and pool['xp'][(i, gw)] == 0]
    if out:
        sec.notes.append({'code': 'player_unavailable', 'message': f"below --min-chance, xP 0 in GW{gw}: "
                          f"{', '.join(out)}"})
    if chip == 'WC':
        n = horizon[-1] - gw + 1
        sec.notes.append({'code': 'wc_horizon', 'message': f"the Wildcard is measured over {n} GW(s) "
                          f"(GW{gw}-GW{horizon[-1]}), not the rest of the season: raise --lookahead to measure "
                          f"it over more"})
        sec.notes.append({'code': 'wc_no_timing', 'message': "the GW of a Wildcard is not checked: there is "
                          "no one-GW estimate for it"})
    time_left = max((opts.time_limit or SOLVER_TIME_LIMIT) - spent, 0.001)
    sec.result = check_decision(pool, horizon, gw_weight, start_squad, budget, ft0, res, chip, gw, None,
                                opts.max_hits, opts.use_vice, opts.use_bench, time_left, opts.solver,
                                window_end=window_end if chip == 'FH' else None, squad=squad)   # timing: FH only
    _finish_section(sec, name_of)
    return sec


def _check_decision_inputs(opts, horizon, bootstrap):
    """Validate the decision-check arguments right after bootstrap-static.

    Argument errors raise InputError (exit 2) before the other downloads and any solve. Returns
    the GW of the decision, or None without a check. The rules of the game that need the team's
    data (is the chip still available?) are checked later and make the check 'invalid'."""
    if opts.check is None:
        return None
    if opts.check not in CHECK_KINDS:
        raise InputError(f"--check {opts.check}: only {', '.join(CHECK_KINDS)} can be checked.")
    if opts.chip != 'NONE':
        raise InputError("--check cannot be combined with --chip: the check compares the chip with the plan "
                         "without it.")
    gw = horizon[0] if opts.check_gw is None else opts.check_gw
    if gw not in horizon:
        raise InputError(f"--check-gw {gw} is outside the horizon GW{horizon[0]}-GW{horizon[-1]}; "
                         f"raise --lookahead to reach it.")
    if opts.check == 'TC' and opts.check_captain is None:
        raise InputError("--check TC needs --captain (the FPL id of your captain).")
    if opts.check != 'TC' and opts.check_captain is not None:
        raise InputError(f"--captain is used only with --check TC (not with --check {opts.check}).")
    ids = {p['id'] for p in bootstrap['elements']}
    if opts.check_captain is not None and opts.check_captain not in ids:
        raise InputError(f"--captain {opts.check_captain}: no player with this id.")
    squad = opts.check_squad
    if (opts.check in SQUAD_CHIPS) != (squad is not None):
        raise InputError(f"--squad is used with --check WC or FH, and they need it (the 15 ids of your squad "
                         f"in the chip's GW), not with --check {opts.check}." if squad is not None else
                         f"--check {opts.check} needs --squad: the 15 ids of your squad in the chip's GW.")
    if squad is not None:
        if len(squad) != 15 or len(set(squad)) != 15:
            raise InputError(f"--squad needs 15 different players ({len(squad)} given, "
                             f"{len(set(squad))} different).")
        unknown = [i for i in squad if i not in ids]
        if unknown:
            raise InputError(f"--squad: no player with id {', '.join(map(str, unknown))}.")
    outs, ins = opts.check_out or [], opts.check_in or []
    if opts.check != 'TRANSFERS':
        if outs or ins:
            raise InputError(f"--out and --in are used only with --check TRANSFERS (not with --check {opts.check}).")
        return gw
    if gw != horizon[0]:
        raise InputError(f"--check TRANSFERS is for the current GW (GW{horizon[0]}), not GW{gw}.")
    if not outs or len(outs) != len(ins):
        raise InputError("--check TRANSFERS needs --out and --in with the same number of players.")
    if len(set(outs)) != len(outs) or len(set(ins)) != len(ins) or set(outs) & set(ins):
        raise InputError("--out and --in: each player once, and no player in both.")
    unknown = [i for i in outs + ins if i not in ids]
    if unknown:
        raise InputError(f"--out/--in: no player with id {', '.join(map(str, unknown))}.")
    return gw


def _explain_entry(p, f, comp_now, xp_gw, source, chance, team_name, horizon):
    """The data behind one --explain block (printed by report.py)."""
    mm = None
    if f is not None:
        mm = {k: f[k] for k in ('Papp', 'raw_Papp', 'P60', 'raw_P60', 'Emin', 'raw_Emin', 'Wapp',
                                'minutes_total', 'price_factor')}
    return ExplainEntry(
        id=p['id'], name=p['web_name'], team_name=team_name[p['team']], pos_id=p['element_type'],
        price=p['now_cost'] / 10, source=source, chance=chance, minutes_model=mm,
        per90=[(k[:-2], f[k]) for k in f if k.endswith('90')] if f is not None else [],
        components=dict(comp_now), ep_next=float(p.get('ep_next') or 0),
        xp_by_gw=[(g, xp_gw[g]) for g in horizon])
