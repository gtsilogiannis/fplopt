"""Absences: xP 0 only in the gameweeks a player misses, and his return date from FPL's news.

Synthetic season, GW8 next (deadline Sat 3 Oct 2026, one gameweek per week, no kickoff times: the
deadline day stands for the match day)."""
from datetime import date
from functools import lru_cache

import pandas as pd
import pytest

from fplopt.data import later_share, return_date
from fplopt.engine import Options, optimize
from fpl_fake import FakeApi, Season, build_manager
from conftest import FakeClient

# The pool holds the xP of every remaining GW whatever the lookahead, so one planned GW is enough.
OPTS = dict(team_id=1, lookahead=1, use_vice=False, use_bench=False, chip_report=False,
            write_log=False, transfer_gain=False, formations=False, chip_plan=False)


@pytest.mark.parametrize("news, added, expected", [
    ("Suspended until 30 Dec", "2026-12-19T13:30:06Z", date(2026, 12, 30)),
    ("Suspended until 2 Jan", "2026-12-21T21:30:05Z", date(2027, 1, 2)),            # next year
    ("Hamstring injury - Expected back 16 Jan", "2026-12-13T17:00:05Z", date(2027, 1, 16)),
    ("Foot injury - Expected back 26 Dec", "2026-12-26T09:00:00Z", date(2026, 12, 26)),   # the same day
    ("Knee injury - Unknown return date", "2026-07-23T12:01:23Z", None),
    ("Knee injury - 25% chance of playing", "2026-12-03T17:00:06Z", None),
    ("Has joined Oxford United on loan until January", "2026-09-04T12:35:39Z", None),
    ("Suspended until 30 Dec", None, None),                                          # year unknown
    ("Suspended until 31 Feb", "2026-12-19T13:30:06Z", None),                        # no such day
    ("", None, None), (None, None, None),
])
def test_return_date(news, added, expected):
    assert return_date(news, added) == expected


def test_later_share():
    match = pd.Timestamp("2026-12-30T19:30:00Z")
    assert later_share(0, date(2026, 12, 30), match) == 1.0        # back on the day of the match
    assert later_share(0, date(2026, 12, 31), match) == 0.0
    assert later_share(0, None, match) == 0.0                      # no return date: out
    assert later_share(50, None, match) == 0.5                     # a doubt: FPL's percentage


@lru_cache
def plain_run():
    """The run without any news."""
    season = Season()
    return optimize(FakeClient(FakeApi(season, build_manager(season))), Options(**OPTS))


OWNED = build_manager(Season())['truth'][0][7]                     # an owned midfielder


def xp_of(r, pid):
    return {g: r.state.pool['xp'].get((pid, g)) for g in range(8, 13)}


def run(news, chance, status='i', pid=None, **kw):
    """xP per GW of one player without news and with the given news; also the result with it."""
    season = Season()
    manager = build_manager(season)
    pid = pid or OWNED
    next(e for e in season.elements if e['id'] == pid).update(
        chance_of_playing_next_round=chance, news=news, news_added='2026-09-28T10:00:00Z', status=status)
    r = optimize(FakeClient(FakeApi(season, manager)), Options(**dict(OPTS, **kw)))
    return pid, xp_of(plain_run(), pid), xp_of(r, pid), r


def test_suspension_of_one_match_costs_one_gameweek():
    pid, plain, xp, r = run("Suspended until 10 Oct", 0, 's')      # GW9 is on 10 Oct
    assert plain[9] > 0
    assert xp == {**plain, 8: 0.0}
    assert r.state.pool['papp'][(pid, 8)] == 0.0 and r.state.pool['papp'][(pid, 9)] > 0


def test_injury_until_a_later_gameweek():
    _, plain, xp, _ = run("Thigh injury - Expected back 20 Oct", 0)    # GW10 is on 17 Oct, GW11 on 24 Oct
    assert xp == {**plain, 8: 0.0, 9: 0.0, 10: 0.0}


def test_unknown_return_stays_out():
    _, _, xp, _ = run("Knee injury - Unknown return date", 0)
    assert set(xp.values()) == {0.0}


def test_doubt_scales_the_later_gameweeks():
    pid, plain, xp, r = run("Knock - 50% chance of playing", 50, 'd')
    assert xp[8] == 0.0                                            # below --min-chance now
    for g in range(9, 13):
        assert xp[g] == pytest.approx(plain[g] / 2, abs=0.011)     # both rounded to 0.01
    assert not r.state.pool['avail'][pid]


@pytest.mark.parametrize("news, in_pool", [("Suspended until 10 Oct", True),
                                           ("Suspended until 28 Nov", False),   # after the horizon (GW8-GW10)
                                           ("Knee injury - Unknown return date", False)])
def test_player_not_owned_is_in_the_pool_only_if_he_returns(news, in_pool, tmp_path):
    """The log keeps the same population as before: players available now, and the user's own."""
    log = tmp_path / "log.csv"
    pid, _, _, r = run(news, 0, 's', pid=100, lookahead=3, write_log=True, log_path=str(log))
    assert (pid in r.state.pool['ids']) is in_pool
    assert pid not in set(pd.read_csv(log)['Player_ID'])


def test_kickoff_time_decides_when_the_api_gives_it():
    """Suspended until 11 Oct: the GW9 deadline is on 10 Oct, but his match is on 11 Oct."""
    season = Season()
    manager = build_manager(season)
    pid = manager['truth'][0][7]
    el = next(e for e in season.elements if e['id'] == pid)
    el.update(chance_of_playing_next_round=0, news="Suspended until 11 Oct", news_added='2026-09-28T10:00:00Z')
    for f in season.fixtures:
        if f['event'] == 9:
            f['kickoff_time'] = '2026-10-11T14:00:00Z'
    r = optimize(FakeClient(FakeApi(season, manager)), Options(**OPTS))
    assert r.state.pool['xp'][(pid, 8)] == 0.0 and r.state.pool['xp'][(pid, 9)] > 0
