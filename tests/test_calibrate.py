"""Loading of a past season (scripts/calibrate_xp.py) and restart of a backtest, on hand-made files."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import backtest_season as B            # noqa: E402
import calibrate_xp as C               # noqa: E402
import check_acceptance as A           # noqa: E402

TEAMS = pd.DataFrame({'id': [1, 2, 3], 'name': ['Ars', 'Bou', 'Che']})


def row(element, gw, team='Ars', **kw):
    base = dict(name=f'P{element}', position='MID', team=team, element=element, GW=gw, fixture=gw, xP=1.0,
                kickoff_time=f'2023-08-{10 + gw:02d}T14:00:00Z', value=50, was_home=True, opponent_team=3,
                minutes=90, total_points=2, goals_scored=0, assists=0, clean_sheets=0, goals_conceded=0,
                expected_goals=0.1, expected_assists=0.1, expected_goals_conceded=1.0, saves=0, bonus=0,
                yellow_cards=0, red_cards=0)
    return {**base, **kw}


def season(monkeypatch, tmp_path, rows, raw):
    """Files of a season in which calibrate_xp.download() finds these tables."""
    for name, df in (('gws/merged_gw.csv', pd.DataFrame(rows)), ('teams.csv', TEAMS),
                     ('players_raw.csv', pd.DataFrame(raw))):
        df.to_csv(tmp_path / name.replace('/', '_'), index=False)
    monkeypatch.setattr(C, 'download', lambda season, path: tmp_path / path.replace('/', '_'))


def test_a_match_listed_twice_counts_once(monkeypatch, tmp_path):
    rows = [row(1, 1), row(1, 2, total_points=12), row(1, 2, total_points=12)]
    season(monkeypatch, tmp_path, rows, {'id': [1], 'team_join_date': ['2020-07-01']})
    _, hist, _ = C.load('x')
    gw2 = hist[hist['gw'] == 2].iloc[0]
    assert (gw2['n_matches'], gw2['minutes'], gw2['pts']) == (1, 90, 12)


def test_a_double_gameweek_keeps_both_matches(monkeypatch, tmp_path):
    rows = [row(1, 1), row(1, 2, fixture=20), row(1, 2, fixture=21)]
    season(monkeypatch, tmp_path, rows, {'id': [1], 'team_join_date': ['2020-07-01']})
    _, hist, _ = C.load('x')
    assert hist[hist['gw'] == 2].iloc[0]['n_matches'] == 2


def test_club_start_from_the_rows_without_join_dates(monkeypatch, tmp_path):
    rows = ([row(1, g) for g in (1, 2, 3)]                                          # never moved
            + [row(2, 1), row(2, 2, team='Bou'), row(2, 3, team='Bou')]             # moved in GW2
            + [row(3, 3)]                                                           # added in GW3
            + [row(4, 1), row(4, 2, team='Bou'), row(4, 3)])                        # left and came back
    season(monkeypatch, tmp_path, rows, {'id': [1, 2, 3, 4]})
    _, hist, _ = C.load('x')
    assert hist.attrs['start_gw_of'] == {1: 1, 2: 2, 3: 3, 4: 3}


def test_join_dates_are_used_where_they_exist(monkeypatch, tmp_path):
    rows = [row(1, g) for g in (1, 2, 3)]
    season(monkeypatch, tmp_path, rows, {'id': [1], 'team_join_date': ['2023-08-12']})
    _, hist, _ = C.load('x')
    assert hist.attrs['start_gw_of'] == {1: 2}


def test_blind_season_only_on_request():
    assert A.seasons(None, blind=False) == ('2024-25', '2025-26')
    assert A.seasons(None, blind=True) == ('2024-25', '2025-26', '2023-24')
    assert A.seasons('2024-25', blind=False) == ('2024-25',)


@pytest.fixture
def fake_run(monkeypatch):
    """simulate() without the data and the solver: GW t scores 10 * t + the number of GWs applied so far."""
    calls = []

    class Data:
        def __init__(self, season):
            ids = range(1, 16)
            self.price = pd.DataFrame(50, index=ids, columns=range(1, 39))
            self.pos = {i: B_POS[i] for i in ids}
            self.name = {i: f'P{i}' for i in ids}
            self.minutes = {(i, t): 90 for i in ids for t in range(1, 39)}
            self.points = {(i, t): t for i in ids for t in range(1, 39)}
            self.deadline = {t: pd.Timestamp('2023-08-01', tz='UTC') + pd.Timedelta(days=7 * t) for t in range(1, 39)}

    def optimize(client, opts):
        t, m = client.api.t, client.api.m
        calls.append((t, sorted(m.picks)))
        pg = SimpleNamespace(squad=list(range(1, 16)), xi=[1, 3, 4, 5, 8, 9, 10, 11, 13, 14, 15], bench=[2, 12, 6, 7],
                             captain_id=15, vice_id=14, chip=None, hits=0, transfers=[])
        return SimpleNamespace(plan=[pg], ft=1, budget=100.0,
                               expected_now=SimpleNamespace(total=1.0, autosubs=0.0, bench_weights=[.5, .2, .1]),
                               solver=SimpleNamespace(objective=1.0, gap=None, proven=True, passes=1))
    monkeypatch.setattr(B, 'SeasonData', Data)
    monkeypatch.setattr(B, 'optimize', optimize)
    monkeypatch.setattr(B.time, 'time', lambda: 0.0)
    return calls


B_POS = {i: 1 if i <= 2 else 2 if i <= 7 else 3 if i <= 12 else 4 for i in range(1, 16)}


def test_a_resumed_backtest_equals_an_unbroken_one(fake_run, tmp_path):
    gws = set(range(2, 8))
    whole, broken = tmp_path / 'whole.csv', tmp_path / 'broken.csv'
    for d in ('w', 'b'):
        (tmp_path / d).mkdir()
    B.simulate('s', 3, 2, 7, 'none', 1, whole, gws, tmp_path / 'w')
    # Stopped while GW5 was being solved: its state is saved, its row is not written
    B.simulate('s', 3, 2, 5, 'none', 1, broken, gws, tmp_path / 'b')
    broken.write_text(''.join(broken.read_text().splitlines(keepends=True)[:-1]))
    fake_run.clear()
    B.simulate('s', 3, 2, 7, 'none', 1, broken, gws, tmp_path / 'b', resume=True)
    assert [t for t, _ in fake_run] == [5, 6, 7]                    # GW2-4 are not solved again
    assert fake_run[0] == (5, [2, 3, 4])                            # and their squads are known
    assert broken.read_text() == whole.read_text()
    assert json.loads((tmp_path / 'b' / 'state_s_gw7.json').read_text()) == \
        json.loads((tmp_path / 'w' / 'state_s_gw7.json').read_text())


def test_resume_without_a_file_starts_from_the_first_gw(fake_run, tmp_path):
    B.simulate('s', 3, 2, 3, 'none', 1, tmp_path / 'new.csv', set(), tmp_path, resume=True)
    assert [t for t, _ in fake_run] == [2, 3]
