"""The previous season as part of the prior: where it comes from and how it enters the rates."""
import pandas as pd
import pytest
import requests

from fplopt import xp_model as xpm
from fplopt.api import FplClient
from fplopt.data import fetch_last_season, previous_season

CSV = ("code,web_name,minutes,expected_goals,expected_assists\n"
       "11,A,1800,10.0,2.0\n12,\u00d8degaard,900,3.0,4.0\n13,C,0,0.0,0.0\n")
BOOT = {'events': [{'id': 1, 'deadline_time': '2026-08-21T17:30:00Z'}],
        'elements': [{'id': 1, 'code': 11}, {'id': 2, 'code': 12}, {'id': 3, 'code': 13}, {'id': 4, 'code': 99}]}


class Session:
    """Answers every GET with one text, or raises."""

    def __init__(self, text=CSV, status=200, error=None):
        self.text, self.status, self.error, self.urls, self.headers = text, status, error, [], {}

    def get(self, url, timeout=None):
        self.urls.append(url)
        if self.error:
            raise self.error
        r = requests.Response()
        r.status_code, r._content, r.url = self.status, self.text.encode('utf-8'), url
        return r


def test_previous_season():
    assert previous_season(BOOT['events']) == '2025-26'
    assert previous_season([{'id': 1}]) is None


def test_download_once_then_cache(tmp_path):
    first = Session()
    want = {1: {'minutes': 1800.0, 'xg': 10.0, 'xa': 2.0}, 2: {'minutes': 900.0, 'xg': 3.0, 'xa': 4.0}}
    assert fetch_last_season(FplClient(session=first, cache_dir=tmp_path), BOOT) == want
    assert len(first.urls) == 1 and first.urls[0].endswith('/data/2025-26/players_raw.csv')
    offline = Session(error=AssertionError("asked again"))
    assert fetch_last_season(FplClient(session=offline, cache_dir=tmp_path), BOOT) == want
    again = Session()
    fetch_last_season(FplClient(session=again, cache_dir=tmp_path, refresh_cache=True), BOOT)
    assert len(again.urls) == 1


@pytest.mark.parametrize("session", [Session(status=404), Session(error=requests.exceptions.ConnectionError("down")),
                                     Session(text="<html>"), Session(text="code,minutes\n1,90\n")])
def test_not_available_is_a_warning(session, tmp_path, messages):
    assert fetch_last_season(FplClient(session=session, cache_dir=tmp_path), BOOT) is None
    assert any("No statistics of season 2025-26" in m for m in messages())
    assert list(tmp_path.iterdir()) == []                          # nothing unusable is cached


def history():
    row = dict.fromkeys(xpm.HIST_COLS, 0.0)
    return pd.DataFrame([dict(row, element=i, gw=1, team=1, n_matches=1, minutes=90, apps=1, n60=1, xg=0.3, xa=0.2,
                              bonus=1.0) for i in (1, 2)])


def test_rates_use_it_for_xg_and_xa_only():
    pos = {1: 4, 2: 4}
    plain, _, _ = xpm.build_features(history(), pos, 2)
    f, _, _ = xpm.build_features(history(), pos, 2, last_season={1: {'minutes': 1800.0, 'xg': 20.0, 'xa': 2.0}})
    assert f[2] == plain[2]                                        # no previous season: the same as before
    assert {k: v for k, v in f[1].items() if k not in ('xg90', 'xa90')} == \
           {k: v for k, v in plain[1].items() if k not in ('xg90', 'xa90')}
    k, k_last, mean = xpm.PLAYER_PRIOR_MINUTES, xpm.LAST_SEASON_PRIOR_MINUTES, 0.3 / 90
    target = (20.0 + k_last * mean) / (1800 + k_last)
    assert f[1]['xg90'] == pytest.approx(90 * (0.3 + k * target) / (90 + k))
