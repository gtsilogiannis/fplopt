"""Minutes model in a double gameweek: the two matches are counted one by one."""
import pandas as pd
import pytest

from fplopt import xp_model as xpm
from fplopt.data import appearances


def entry(*minutes):
    return {'explain': [{'fixture': k, 'stats': [{'identifier': 'minutes', 'value': m},
                                                 {'identifier': 'bonus', 'value': 90}]}
                        for k, m in enumerate(minutes)]}


@pytest.mark.parametrize("minutes, expected", [((90, 0), (1, 1)), ((90, 90), (2, 2)), ((70, 20), (2, 1)),
                                               ((0, 0), (0, 0)), ((59,), (1, 0)), ((60,), (1, 1))])
def test_appearances_from_the_live_reply(minutes, expected):
    assert appearances(entry(*minutes), sum(minutes), len(minutes)) == expected


@pytest.mark.parametrize("explain", [{}, {'explain': []}, {'explain': None}, entry(30)])
def test_without_the_matches_the_minutes_are_split(explain):
    """No list, or one that does not add up to the minutes of the GW."""
    assert appearances(explain, 130, 2) == (2, 2)
    assert appearances(explain, 0, 0) == (0, 0)


def test_one_match_of_two_is_half_an_appearance():
    row = dict.fromkeys(xpm.HIST_COLS, 0.0)
    hist = pd.DataFrame([dict(row, element=1, gw=1, team=1, n_matches=2, minutes=90, apps=1, n60=1),
                         dict(row, element=2, gw=1, team=1, n_matches=2, minutes=180, apps=2, n60=2)])
    s = xpm.minutes_sums(hist, 2)
    assert s.loc[1].tolist() == pytest.approx([1.0, 0.5, 0.5, 45.0])
    assert s.loc[2].tolist() == pytest.approx([1.0, 1.0, 1.0, 90.0])
