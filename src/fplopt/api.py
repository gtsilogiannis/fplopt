"""HTTP access to the public FPL API (no login needed).

FplClient is the only place that talks to the network. The rest of the package receives a
client object as an argument, so tests pass a fake client that answers from a synthetic
season, and nothing has to be patched globally.

Transient failures are retried with a growing wait (backoff): timeouts, connection errors,
HTTP 5xx (server errors) and HTTP 429 (too many requests, whose Retry-After header is
respected). A 404 or any other 4xx is not retried: asking again gives the same answer.

The per-gameweek live data (/event/{gw}/live/, the input of the xP model) of FINAL gameweeks
can be kept on disk (cache_dir) and read from there in later runs; see event_live().
"""
import csv
import io
import json
import logging
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from .errors import ApiError, NotFoundError

log = logging.getLogger(__name__)

FPL_API = "https://fantasy.premierleague.com/api"
# Season totals of every player of a past season, one CSV file per season
SEASON_TOTALS_URL = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/{season}/players_raw.csv"
SEASON_TOTALS_FIELDS = {'minutes': 'minutes', 'xg': 'expected_goals', 'xa': 'expected_assists'}
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}
TIMEOUT = 12  # seconds per request [assumption]
# [assumption] retry policy: 4 attempts, waiting 1, 2 and 4 s before attempts 2-4 (at most 7 s
# plus the timeouts). Enough for a short server hiccup; not tuned to measured FPL outages.
MAX_ATTEMPTS = 4
BACKOFF_SECONDS = (1.0, 2.0, 4.0)
MAX_RETRY_AFTER = 60.0   # [assumption] longest wait accepted from a Retry-After header (seconds)
# Fields of /bootstrap-static/ without which no plan can be made, checked on every entry. Fields with
# a fallback (ep_next, news, team_join_date, deadline_time, chips) are not listed.
BOOTSTRAP_FIELDS = {
    'events': ('id', 'is_next', 'finished'),
    'teams': ('id',),
    'elements': ('id', 'web_name', 'team', 'element_type', 'now_cost', 'cost_change_start',
                 'chance_of_playing_next_round'),
}
CACHE_VERSION = 1        # format of a cache file; a file with another version is ignored and replaced


def _retry_after(response):
    """Seconds asked by a Retry-After header (the number form), or None."""
    try:
        return max(0.0, float(response.headers.get("Retry-After", "")))
    except ValueError:
        return None          # missing, or the HTTP-date form (not used by the FPL API as far as known)


class FplClient:
    """GET requests to the FPL API, returning the decoded JSON.

    Endpoints used (paths relative to FPL_API):
      /bootstrap-static/           players, teams, gameweeks, chip windows
      /fixtures/                   every fixture of the season
      /event/{gw}/live/            per-player stats of one gameweek
      /entry/{id}/                 manager (team) details
      /entry/{id}/history/         per-GW history and chips played
      /entry/{id}/event/{gw}/picks/  squad and bank of one gameweek
      /entry/{id}/transfers/       every transfer of the manager
      /element-summary/{id}/       per-match history of one player
    """

    def __init__(self, base_url=FPL_API, session=None, sleep=time.sleep, cache_dir=None, refresh_cache=False):
        """Create a client.

        cache_dir: folder for the live data of final gameweeks (None = no cache).
        refresh_cache: download again and overwrite the cached files of this run."""
        self.base_url = base_url.rstrip('/')
        self.session = session or requests.Session()   # one connection reused for all requests
        self.session.headers.update(HEADERS)
        self.sleep = sleep                             # replaced in tests, so they do not wait
        self.cache_dir = Path(cache_dir) / "fpl_live" if cache_dir else None
        self.refresh_cache = refresh_cache
        self.stats = {'requests': 0, 'retries': 0, 'cache_hits': 0, 'cache_writes': 0}

    def get(self, path):
        """JSON of one endpoint.

        Raises NotFoundError for 404 and ApiError for any other failure (after MAX_ATTEMPTS
        attempts for the transient ones)."""
        url = self.base_url + path
        for attempt in range(1, MAX_ATTEMPTS + 1):
            retry_after = None
            self.stats['requests'] += 1
            try:
                response = self.session.get(url, timeout=TIMEOUT)
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
                reason, cause = type(e).__name__, e            # transient: retry
            except requests.exceptions.RequestException as e:  # invalid URL, too many redirects, ...
                raise ApiError(f"Network/FPL API Handshake Failure: {e}") from e
            else:
                status = response.status_code
                if status == 404:
                    raise NotFoundError(f"404 Not Found: Verify Team ID or Target Gameweek.\nEndpoint: {url}")
                if status == 429 or status >= 500:
                    reason, cause = f"HTTP {status}", None     # transient: retry
                    retry_after = _retry_after(response) if status == 429 else None
                elif status >= 400:
                    raise ApiError(f"FPL API answered HTTP {status} for {url}")
                else:
                    try:
                        return response.json()
                    except ValueError as e:                    # not JSON (e.g. a maintenance page)
                        raise ApiError(f"FPL API returned invalid JSON for {url}: {e}") from e
            if attempt == MAX_ATTEMPTS:
                raise ApiError(f"Network/FPL API Handshake Failure after {MAX_ATTEMPTS} attempts "
                               f"({reason}): {url}") from cause
            wait = BACKOFF_SECONDS[attempt - 1]
            if retry_after is not None:
                wait = max(wait, min(retry_after, MAX_RETRY_AFTER))
            log.warning(f"[WARNING] FPL API: {reason} for {path}; retry {attempt}/{MAX_ATTEMPTS - 1} "
                        f"in {wait:.0f} s", extra={'code': 'api_retry'})
            self.stats['retries'] += 1
            self.sleep(wait)

    # Endpoints
    def bootstrap(self):
        """Players, teams and gameweeks; ApiError if a field the program needs is missing."""
        data = self.get("/bootstrap-static/")
        for name, fields in BOOTSTRAP_FIELDS.items():
            rows = data.get(name) if isinstance(data, dict) else None
            if not isinstance(rows, list) or not rows:
                raise ApiError(f"FPL API: /bootstrap-static/ has no '{name}' list (has the API changed?)")
            missing = [f for f in fields if any(f not in row for row in rows)]
            if missing:
                raise ApiError(f"FPL API: '{name}' of /bootstrap-static/ lacks {', '.join(missing)} "
                               f"(has the API changed?)")
        return data

    def fixtures(self):
        return self.get("/fixtures/")

    def event_live(self, gw, event=None):
        """Live stats of gameweek gw.

        event is its entry of bootstrap-static; when it says the gameweek is final (is_final),
        the reply is cached and later runs read it from disk."""
        path = self._cache_path(gw, event)
        if path is not None and not self.refresh_cache:
            data = self._read_cache(path, gw)
            if data is not None:
                self.stats['cache_hits'] += 1
                return data
        data = self.get(f"/event/{gw}/live/")
        if not has_players(data):
            raise ApiError(f"FPL API: /event/{gw}/live/ has no player data")
        if path is not None:
            self._write_cache(path, gw, event, data)
        return data

    def season_totals(self, season):
        """{player code: {'minutes', 'xg', 'xa'}} of a completed season ('2025-26'); None if not available.

        The code is the player's number across seasons. The file is kept in the cache folder. The
        plan can be made without it, so a failure is a warning."""
        path = self.cache_dir.parent / f"season_totals_{season}.csv" if self.cache_dir else None
        url = SEASON_TOTALS_URL.format(season=season)
        try:
            if path is not None and path.is_file() and not self.refresh_cache:
                return parse_season_totals(path.read_text(encoding='utf-8'))
            response = self.session.get(url, timeout=TIMEOUT)
            response.raise_for_status()
            response.encoding = 'utf-8'
            totals = parse_season_totals(response.text)
        except (requests.exceptions.RequestException, OSError, ValueError, KeyError) as e:
            log.warning(f"[WARNING] No statistics of season {season} ({type(e).__name__}: {e}); the xP uses "
                        f"this season only", extra={'code': 'last_season_missing'})
            return None
        if path is not None:
            self._write_file(path, response.text)
        return totals

    # Cache of the live data of final gameweeks
    def _cache_path(self, gw, event):
        """data_cache/fpl_live/event_<gw>_<deadline date>.json, or None if not cacheable.

        The deadline date is part of the name, so GW8 of another season is another file."""
        if self.cache_dir is None or not is_final(event):
            return None
        return self.cache_dir / f"event_{gw:02d}_{event['deadline_time'][:10]}.json"

    def _read_cache(self, path, gw):
        """The cached reply, or None (missing, unreadable, other format or other gameweek)."""
        try:
            with open(path, encoding='utf-8') as fh:
                doc = json.load(fh)
            if doc.get('cache_version') == CACHE_VERSION and doc.get('event_id') == gw \
                    and has_players(doc['data']):
                return doc['data']
        except FileNotFoundError:
            return None
        except (OSError, ValueError, KeyError, AttributeError) as e:
            log.warning(f"[WARNING] Ignoring unreadable cache file {path}: {e}", extra={'code': 'cache_unreadable'})
            return None
        log.warning(f"[WARNING] Ignoring cache file {path}: other format or gameweek, or no players", extra={'code': 'cache_unreadable'})
        return None

    def _write_cache(self, path, gw, event, data):
        """Write the live data of a final gameweek."""
        self._write_file(path, json.dumps({
            'cache_version': CACHE_VERSION, 'event_id': gw, 'deadline_time': event['deadline_time'],
            'fetched_at': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'data': data},
            ensure_ascii=False))

    def _write_file(self, path, text):
        """Write a cache file atomically.

        The data go to a temporary file in the same folder, then os.replace() (atomic on Linux and
        Windows), so an interrupted run never leaves a half-written file. A cache that cannot be
        written only costs time, so failures are warnings."""
        tmp = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.stem, suffix='.tmp')
            with os.fdopen(fd, 'w', encoding='utf-8') as fh:
                fh.write(text)
            os.replace(tmp, path)
            self.stats['cache_writes'] += 1
        except OSError as e:
            log.warning(f"[WARNING] Could not write cache file {path}: {e}", extra={'code': 'cache_write_failed'})
            if tmp is not None and os.path.exists(tmp):
                os.remove(tmp)

    def entry(self, team_id):
        return self.get(f"/entry/{team_id}/")

    def entry_history(self, team_id):
        return self.get(f"/entry/{team_id}/history/")

    def picks(self, team_id, gw):
        return self.get(f"/entry/{team_id}/event/{gw}/picks/")

    def transfers(self, team_id):
        return self.get(f"/entry/{team_id}/transfers/")

    def element_summary(self, player_id):
        return self.get(f"/element-summary/{player_id}/")


def has_players(data):
    """True if a /event/{gw}/live/ reply lists players (it always does, also before the matches)."""
    return isinstance(data, dict) and isinstance(data.get('elements'), list) and bool(data['elements'])


def parse_season_totals(text):
    """{code: {'minutes', 'xg', 'xa'}} from the text of a players_raw.csv; players with 0 minutes are left out."""
    totals = {int(row['code']): {k: float(row[f]) for k, f in SEASON_TOTALS_FIELDS.items()}
              for row in csv.DictReader(io.StringIO(text))}
    totals = {code: t for code, t in totals.items() if t['minutes'] > 0}
    if not totals:
        raise ValueError("the file has no players")
    return totals


def is_final(event):
    """True if bootstrap-static marks the gameweek as final.

    Final means 'finished' (all its matches played) and 'data_checked' (FPL has checked the data;
    after that the points and stats no longer change, premierleague.com "Why players' Fantasy
    points could change within a Gameweek"). A missing field counts as not final, so nothing is
    cached that could still change.
    [assumption] The meaning of data_checked is taken from library type definitions and the
    behavior above; it was checked on real data (2026-10-21)."""
    return (isinstance(event, dict) and event.get('finished') is True and event.get('data_checked') is True
            and bool(event.get('deadline_time')))
