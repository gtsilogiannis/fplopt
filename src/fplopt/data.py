"""Gameweeks, fixtures and the per-(player, GW) history that the xP model learns from."""
import logging
import re
from datetime import date

import pandas as pd

from .errors import ApiError, UserActionError
from .predictions import season_of
from .xp_model import HIST_COLS, HIST_STATS

# Without these the model has no attack and no defense: the run stops instead of using 0.
REQUIRED_STATS = ('minutes', 'expected_goals', 'expected_assists', 'expected_goals_conceded')

log = logging.getLogger(__name__)

# "Suspended until 30 Dec", "Thigh injury - Expected back 16 Jan". The day is the one of the first
# match he can play (checked against the fixtures of every dated absence on 2026-12-23).
RETURN_DAY = re.compile(r'\b(?:until|back) (\d{1,2}) ([A-Z][a-z]{2})\b')
MONTHS = {m: k for k, m in enumerate(('Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct',
                                      'Nov', 'Dec'), start=1)}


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
    """{team id: [{'opp', 'is_home', 'gw', 'kickoff'}, ...]} for the unfinished fixtures of the horizon.

    The horizon is GW current_gw to current_gw + max_gw_lookahead - 1, capped at GW38. The full
    fixture list is one request to /fixtures/, and the same list gives the past match counts."""
    team_fixtures = {i: [] for i in range(1, 21)}
    horizon_gws = set(range(current_gw, min(current_gw + max_gw_lookahead, 39)))
    for f in all_fixtures:
        gw = f['event']
        if gw not in horizon_gws or f['finished']:  # event is None for unscheduled fixtures
            continue
        kickoff = f.get('kickoff_time')
        kickoff = pd.Timestamp(kickoff) if kickoff else None          # not set yet: None
        team_fixtures[f['team_h']].append({'opp': f['team_a'], 'is_home': True, 'gw': gw, 'kickoff': kickoff})
        team_fixtures[f['team_a']].append({'opp': f['team_h'], 'is_home': False, 'gw': gw, 'kickoff': kickoff})
    return team_fixtures


def previous_season(events):
    """'2025-26' during 2026/27, from the deadline of the first gameweek; None if it is missing."""
    season = season_of(events)
    if season is None:
        return None
    year = int(season[:4])
    return f"{year - 1}-{year % 100:02d}"


def fetch_last_season(client, bootstrap):
    """{player id: {'minutes', 'xg', 'xa'}} of the previous season, or None (no codes, no dates, no file)."""
    season = previous_season(bootstrap['events'])
    codes = {p['id']: p['code'] for p in bootstrap['elements'] if 'code' in p}
    if season is None or not codes:
        return None
    totals = client.season_totals(season)
    if totals is None:
        return None
    return {pid: totals[code] for pid, code in codes.items() if code in totals}


def appearances(entry, minutes, n_matches):
    """(matches he appeared in, matches with 60+ minutes) of one player in one GW.

    entry is his element of the live reply; its 'explain' lists the minutes of each match. Without it
    the minutes of a double gameweek are taken as split evenly."""
    per_match = [st['value'] for match in entry.get('explain') or [] for st in match['stats']
                 if st['identifier'] == 'minutes']
    if sum(per_match) != minutes:
        per_match = [minutes / n_matches] * n_matches if n_matches else []
    return sum(m > 0 for m in per_match), sum(m >= 60 for m in per_match)


def return_date(news, news_added):
    """The day an absent player is back, from the bootstrap fields news and news_added; None = not given.

    The news has no year: it is the first such day on or after the day the news was added."""
    m = RETURN_DAY.search(news or '')
    if m is None or not news_added or m[2] not in MONTHS:
        return None
    added = pd.Timestamp(news_added).date()
    for year in (added.year, added.year + 1):
        try:
            day = date(year, MONTHS[m[2]], int(m[1]))
        except ValueError:                          # no such day in that year
            continue
        if day >= added:
            return day
    return None


def later_share(chance, back, kickoff):
    """Share of his xP an unavailable player keeps in a match after the next GW.

    With a return date: 0 before it, 1 from it on. Without one: FPL's percentage, which is 0 for an
    injury with no known return.
    [measured] on weekly snapshots of the FPL news, 2024/25 and 2025/26, matches 1-4 GWs later:
    dated suspensions played 3% of the matches before the date and 85% from it on (the minutes
    model says 75%). Regulars at 25-50% scored 1.2 points per match against 2.3 xP; RMSE with the
    percentage / 0 / full xP: 1.88 / 2.14 / 2.30 in 2024/25, 2.54 / 2.99 / 2.59 in 2025/26."""
    if back is not None:
        return 1.0 if kickoff is not None and kickoff.date() >= back else 0.0
    return chance / 100.0


def correct_past_clubs(client, hist, start_gw_of, all_fixtures):
    """hist with the real club in the GWs a player played before he joined his current one.

    The live endpoint has no club, so fetch_history gives every past GW to the current club. The
    history of each player who moved within the league (one request each) says which match he
    played; his minutes, xG and xGC then count for the club he played for."""
    if hist.empty or not start_gw_of:
        return hist
    before = (hist['minutes'] > 0) & (hist['gw'] < hist['element'].map(start_gw_of).fillna(0))
    match_of = {f['id']: f for f in all_fixtures if 'id' in f}
    hist = hist.copy()
    for pid in hist.loc[before, 'element'].unique():
        club = {}
        for h in client.element_summary(int(pid))['history']:
            f = match_of.get(h['fixture'])
            if f is not None:
                club[h['round']] = f['team_h'] if h['was_home'] else f['team_a']
        for i in hist.index[before & (hist['element'] == pid)]:
            gw = hist.at[i, 'gw']
            if gw in club:
                hist.at[i, 'team'] = club[gw]
                hist.at[i, 'n_matches'] = sum(f['event'] == gw and club[gw] in (f['team_h'], f['team_a'])
                                              for f in all_fixtures)
    return hist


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
