"""A player who moved within the league: his old minutes count for the club he played for."""
import pandas as pd

from fplopt import xp_model as xpm
from fplopt.data import correct_past_clubs

FIXTURES = [{'id': 1, 'event': 1, 'team_h': 1, 'team_a': 2}, {'id': 2, 'event': 2, 'team_h': 3, 'team_a': 1},
            {'id': 3, 'event': 2, 'team_h': 1, 'team_a': 4}, {'id': 4, 'event': 3, 'team_h': 2, 'team_a': 3}]


class Client:
    def __init__(self):
        self.asked = []

    def element_summary(self, pid):
        self.asked.append(pid)
        return {'history': [{'round': 1, 'fixture': 1, 'was_home': True}, {'round': 2, 'fixture': 2, 'was_home': False},
                            {'round': 2, 'fixture': 3, 'was_home': True}, {'round': 3, 'fixture': 4, 'was_home': True}]}


def hist():
    """Player 10 played GW1-2 for team 1 and moved to team 2 for GW3; players 11, 12 did not play for another club."""
    row = dict.fromkeys(xpm.HIST_COLS, 0.0)
    return pd.DataFrame(
        [dict(row, element=10, gw=g, team=2, n_matches=n, minutes=90) for g, n in ((1, 1), (2, 0), (3, 1))] +
        [dict(row, element=11, gw=g, team=2, n_matches=1, minutes=90) for g in (1, 3)] +
        [dict(row, element=12, gw=1, team=2, n_matches=1, minutes=0)])


def test_old_club_and_its_matches():
    c = Client()
    h = correct_past_clubs(c, hist(), {10: 3, 12: 3}, FIXTURES)
    assert h[h['element'] == 10][['gw', 'team', 'n_matches']].values.tolist() == [[1, 1, 1], [2, 1, 2], [3, 2, 1]]
    assert h[h['element'] != 10].equals(hist()[hist()['element'] != 10])
    assert c.asked == [10]                       # one request, only for the player who played before moving


def test_nothing_to_correct():
    c = Client()
    assert correct_past_clubs(c, hist(), None, FIXTURES).equals(hist())
    assert correct_past_clubs(c, hist(), {10: 1}, FIXTURES).equals(hist())
    assert c.asked == []
