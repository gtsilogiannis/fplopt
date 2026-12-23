"""Loading of a past season (scripts/calibrate_xp.py), on hand-made files."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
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
