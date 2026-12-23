"""Team ratings from another source (Options.team_prior): the starting point of the model's own ratings."""
import pandas as pd
import pytest

from fplopt import xp_model as xpm
from fplopt.engine import Options, optimize


def history(n_gws):
    row = dict.fromkeys(xpm.HIST_COLS, 0.0)
    return pd.DataFrame([dict(row, element=10 * t + i, gw=g, team=t, n_matches=1, minutes=90, apps=1, n60=1, xg=0.1,
                              xgc=1.1) for g in range(1, n_gws + 1) for t in (1, 2) for i in range(11)])


def test_the_prior_counts_like_its_pseudo_matches():
    pos = {10 * t + i: 3 for t in (1, 2) for i in range(11)}
    _, plain, _ = xpm.build_features(history(3), pos, 4)
    _, teams, _ = xpm.build_features(history(3), pos, 4, team_prior={1: (1.5, 0.6)})
    k = xpm.TEAM_PRIOR_MATCHES
    assert plain[1] == pytest.approx({'att': 1.0, 'def': 1.0})
    assert teams[1] == pytest.approx({'att': (3 + 1.5 * k) / (3 + k), 'def': (3 + 0.6 * k) / (3 + k)})
    assert teams[2] == plain[2]


def test_it_reaches_the_plan(fake_client, season):
    """A weak defense of team 1 helps the attackers of its GW8 opponents, and nobody else's."""
    base = dict(team_id=1, lookahead=1, use_vice=False, use_bench=False, chip_report=False, write_log=False,
                transfer_gain=False, formations=False, chip_plan=False)
    plain = optimize(fake_client(), Options(**base)).state.players
    weak = optimize(fake_client(), Options(team_prior={1: (1.0, 3.0)}, **base)).state.players
    opponents = {f['team_a'] if f['team_h'] == 1 else f['team_h']
                 for f in season.fixtures if f['event'] == 8 and 1 in (f['team_h'], f['team_a'])}
    team = {e['id']: e['team'] for e in season.elements}
    better = {team[p['id']] for p, q in zip(plain, weak)  # noqa: B905  (same player pool)
              if p['position'] == 4 and q['xp_gw'][8] > p['xp_gw'][8] + 1e-9}
    assert better == opponents and opponents
