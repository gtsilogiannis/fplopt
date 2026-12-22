"""Gameweeks, fixtures and the per-(player, GW) history that the xP model learns from."""
import logging

import pandas as pd

from .errors import ApiError, UserActionError
from .xp_model import HIST_COLS, HIST_STATS

# Without these the model has no attack and no defense: the run stops instead of using 0.
REQUIRED_STATS = ('minutes', 'expected_goals', 'expected_assists', 'expected_goals_conceded')

log = logging.getLogger(__name__)


def get_current_gw(events):
    """The next gameweek (the one whose deadline is ahead); 1 before the season.

    UserActionError after the last deadline of the season: there is nothing left to plan."""
    for event in events:
        if event['is_next']:
            return event['id']
    if any(event['finished'] for event in events):
        raise UserActionError("The season is over: no gameweek is left to plan. Run again when FPL opens the "
                              "new season.")
    return 1


def build_fixture_map(current_gw, max_gw_lookahead, all_fixtures):
    """{team id: [{'opp', 'is_home', 'gw'}, ...]} for the unfinished fixtures of the horizon.

    The horizon is GW current_gw to current_gw + max_gw_lookahead - 1, capped at GW38. The full
    fixture list is one request to /fixtures/, and the same list gives the past match counts."""
    team_fixtures = {i: [] for i in range(1, 21)}
    horizon_gws = set(range(current_gw, min(current_gw + max_gw_lookahead, 39)))
    for f in all_fixtures:
        gw = f['event']
        if gw not in horizon_gws or f['finished']:  # event is None for unscheduled fixtures
            continue
        team_fixtures[f['team_h']].append({'opp': f['team_a'], 'is_home': True, 'gw': gw})
        team_fixtures[f['team_a']].append({'opp': f['team_h'], 'is_home': False, 'gw': gw})
    return team_fixtures


def appearances(entry, minutes, n_matches):
    """(matches he appeared in, matches with 60+ minutes) of one player in one GW.

    entry is his element of the live reply; its 'explain' lists the minutes of each match. Without it
    the minutes of a double gameweek are taken as split evenly."""
    per_match = [st['value'] for match in entry.get('explain') or [] for st in match['stats']
                 if st['identifier'] == 'minutes']
    if sum(per_match) != minutes:
        per_match = [minutes / n_matches] * n_matches if n_matches else []
    return sum(m > 0 for m in per_match), sum(m >= 60 for m in per_match)


def fetch_history(client, bootstrap, all_fixtures, current_gw):
    """Per-(player, GW) stats of every finished gameweek before current_gw.

    One request to /event/{gw}/live/ per gameweek. Returns (DataFrame with HIST_COLS, list of the
    finished GWs)."""
    team_of = {p['id']: p['team'] for p in bootstrap['elements']}
    event_of = {e['id']: e for e in bootstrap['events']}
    gws = [e['id'] for e in bootstrap['events'] if e['finished'] and e['id'] < current_gw]
    n_matches = {}
    for f in all_fixtures:
        if f['event'] in gws:
            for t in (f['team_h'], f['team_a']):
                n_matches[(t, f['event'])] = n_matches.get((t, f['event']), 0) + 1
    rows = []
    missing = set()
    stats = getattr(client, 'stats', {})
    hits_before = stats.get('cache_hits', 0)
    for gw in gws:
        live = client.event_live(gw, event_of.get(gw))
        for el in live['elements']:
            pid = el['id']
            if pid not in team_of:
                continue
            s = el['stats']
            lacking = [f for f in REQUIRED_STATS if f not in s]
            if lacking:
                raise ApiError(f"FPL API: /event/{gw}/live/ lacks {', '.join(lacking)} (has the API changed?)")
            # A player who moved between PL clubs this season is assigned to his current club for
            # all past GWs: the live endpoint has no team field.
            row = {'element': pid, 'gw': gw, 'team': team_of[pid],
                   'n_matches': n_matches.get((team_of[pid], gw), 0),
                   'minutes': int(s.get('minutes') or 0)}
            row['apps'], row['n60'] = appearances(el, row['minutes'], row['n_matches'])
            for api_name, short in HIST_STATS.items():
                if api_name not in s:
                    missing.add(api_name)
                row[short] = float(s.get(api_name) or 0.0)   # xG fields are strings in the API
            rows.append(row)
    if missing:
        log.warning(f"[WARNING] Live endpoint lacks fields {sorted(missing)}; treated as 0.",
                    extra={'code': 'live_fields_missing'})
    if sum(r['minutes'] for r in rows) > 0 and sum(r['xg'] for r in rows) == 0:
        raise ApiError("FPL API: expected_goals is 0 for every player of every finished gameweek; "
                       "the data are not usable")
    log.info(f"[*] History: {len(gws)} finished GWs, {len(rows)} player-GW rows")
    hits = stats.get('cache_hits', 0) - hits_before
    if hits:
        log.info(f"[*] Live data of {hits} final GW(s) read from the cache (--refresh-cache downloads them again)")
    return pd.DataFrame(rows, columns=HIST_COLS), gws
