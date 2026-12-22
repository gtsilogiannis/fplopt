"""Chip rules across gameweeks and chips: no Free Hit in two gameweeks in a row (also GW19 and GW20),
one chip per gameweek."""
import pytest

from fplopt.engine import Options, _check_chip_available, optimize
from fplopt.errors import InputError
from fplopt.squad import available_chips
from fpl_fake import FakeApi, build_manager
from conftest import FakeClient

BASE = dict(team_id=1, lookahead=1, use_vice=False, use_bench=False, write_log=False, transfer_gain=False,
            formations=False, chip_plan=False)


def fh(gw):
    return {'chips': [{'name': 'freehit', 'event': gw}]}


def test_free_hit_not_in_the_gameweek_after_one():
    windows, rows, _, _ = available_chips({}, fh(19), 20)
    assert windows['FH'] == [(21, 38)] and windows['WC'] == [(20, 38)]
    assert ('FH', 20, 38, 'available') in rows                    # the set itself is still there
    assert available_chips({}, fh(18), 20)[0]['FH'] == [(20, 38)]


def test_free_hit_flag_after_a_free_hit():
    windows, rows, _, _ = available_chips({}, fh(19), 20)
    with pytest.raises(InputError, match="FH cannot be played in GW20: .* GW20-38 available from GW21"):
        _check_chip_available('FH', 20, windows, rows, set(), False)


def test_last_gameweek_of_a_window():
    """GW38 after a Free Hit in GW37 (possible only with other windows): nothing left to open."""
    api = {'chips': [{'name': 'freehit', 'start_event': 2, 'stop_event': 37},
                     {'name': 'freehit', 'start_event': 38, 'stop_event': 38}]}
    assert 'FH' not in available_chips(api, fh(37), 38)[0]


def test_second_chip_in_the_same_gameweek(season):
    m = build_manager(season)
    m['chips'] = m['chips'] + [{'name': '3xc', 'event': 8}]
    with pytest.raises(InputError, match="TC is already active in GW8: one chip per gameweek"):
        optimize(FakeClient(FakeApi(season, m)), Options(chip='BB', **BASE))


def test_no_suggestion_beside_an_active_chip(season):
    """TC active in GW8, run without --chip: Bench Boost cannot be suggested for GW8."""
    m = build_manager(season)
    m['chips'] = m['chips'] + [{'name': '3xc', 'event': 8}]
    r = optimize(FakeClient(FakeApi(season, m)), Options(**BASE))
    assert r.chips.status == 'no_chip_now'


def test_check_of_a_second_chip(season):
    m = build_manager(season)
    m['chips'] = m['chips'] + [{'name': '3xc', 'event': 8}]
    d = optimize(FakeClient(FakeApi(season, m)), Options(check='BB', **BASE)).decision
    assert d.status == 'invalid' and "available from GW9 (one chip per gameweek)" in d.violations[0]['message']


def test_check_of_a_free_hit_after_a_free_hit(season):
    """The reason stays the rule itself (fh_consecutive), as for a squad that breaks another rule."""
    m = build_manager(season)
    m['chips'] = [{'name': 'freehit', 'event': 7}]
    season_api = FakeApi(season, m)
    boot = dict(season.bootstrap())
    boot['chips'] = [{'name': 'freehit', 'start_event': 2, 'stop_event': 7},
                     {'name': 'freehit', 'start_event': 8, 'stop_event': 38}]
    respond = season_api.respond
    season_api.respond = lambda path: boot if path == '/bootstrap-static/' else respond(path)
    r = optimize(FakeClient(season_api), Options(check='FH', check_squad=list(m['truth'][0]), ft=1, **BASE))
    assert r.decision.status == 'invalid'
    assert [v['code'] for v in r.decision.violations] == ['fh_consecutive']
