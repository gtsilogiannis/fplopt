"""P(appears) of players with no gameweek at their club yet: it follows FPL's ep_next."""
import pytest

from conftest import FakeClient
from fpl_fake import FakeApi, Season, build_manager
from fplopt.engine import Options, optimize


@pytest.mark.parametrize("ep, expected", [('0.0', 0.42), ('2.0', 0.62), ('4.5', 0.87), ('9.0', 0.90), ('-0.5', 0.42)])
def test_new_signing(ep, expected):
    season = Season()
    m = build_manager(season)
    pid = m['truth'][0][7]
    el = next(e for e in season.elements if e['id'] == pid)
    el.update(team_join_date='2026-10-01', ep_next=ep)          # joined before the GW8 deadline
    r = optimize(FakeClient(FakeApi(season, m)), Options(
        team_id=1, lookahead=1, use_vice=False, use_bench=False, chip_report=False, write_log=False,
        transfer_gain=False, formations=False, chip_plan=False))
    p = next(p for p in r.state.players if p['id'] == pid)
    assert p['source'] == 'FPL ep' and p['papp_gw'][8] == pytest.approx(expected)
    assert p['xp_gw'][8] == float(ep)                           # the xP itself does not change
