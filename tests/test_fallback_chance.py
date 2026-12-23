"""xP of a player on FPL's ep_next (no GW at his club yet) who has a chance_of_playing below 100."""
import pytest

from fplopt.engine import Options, optimize
from fpl_fake import FakeApi, Season, build_manager
from conftest import FakeClient


@pytest.mark.parametrize("chance, ep, now, later", [(None, '3.0', 3.0, 3.0), (100, '3.0', 3.0, 3.0),
                                                    (75, '3.0', 3.0, 4.0), (0, '0.0', 0.0, 0.0)])
def test_the_chance_counts_once(chance, ep, now, later):
    season = Season()
    m = build_manager(season)
    pid = m['truth'][0][7]
    el = next(e for e in season.elements if e['id'] == pid)
    el.update(team_join_date='2026-10-01', ep_next=ep, points_per_game='4.0', chance_of_playing_next_round=chance)
    r = optimize(FakeClient(FakeApi(season, m)), Options(
        team_id=1, lookahead=2, use_vice=False, use_bench=False, chip_report=False, write_log=False,
        transfer_gain=False, formations=False, chip_plan=False))
    p = next(p for p in r.state.players if p['id'] == pid)
    assert p['source'] == 'FPL ep'
    assert (p['xp_gw'][8], p['xp_gw'][9]) == (now, later)
