"""Replies of the FPL API with missing or empty data: a clear ApiError (exit 3), never a plan made of
zeros or a traceback."""
import copy
import json
from types import SimpleNamespace

import pytest

from fplopt.data import fetch_history
from fplopt.errors import ApiError
from fpl_fake import FakeApi, Season, build_manager
from conftest import FakeClient


def client(season, change=None, **kw):
    """A client whose replies pass through change(path, reply)."""
    api = FakeApi(season, build_manager(season))
    if change is not None:
        real = api.respond
        api.respond = lambda path: change(path, copy.deepcopy(real(path)))
    return FakeClient(api, **kw)


def history(c, season):
    return fetch_history(c, season.bootstrap(), season.fixtures, 8)


@pytest.mark.parametrize("bad", [{}, [], {'elements': []}])
def test_empty_live_reply(bad, tmp_path):
    """An empty reply for a finished gameweek stops the run and is not cached."""
    season = Season(data_checked=True)
    with pytest.raises(ApiError, match="/event/1/live/ has no player data"):
        history(client(season, lambda path, d: bad if '/live/' in path else d, cache_dir=tmp_path), season)
    assert not (tmp_path / "fpl_live").exists()


@pytest.mark.parametrize("bad", [{}, [], {'elements': []}])
def test_empty_cache_file_is_downloaded_again(bad, tmp_path):
    season = Season(data_checked=True)
    event = season.events[0]
    data = client(season, cache_dir=tmp_path).event_live(1, event)
    path = tmp_path / "fpl_live" / "event_01_2026-08-15.json"
    path.write_text(json.dumps(dict(json.loads(path.read_text(encoding='utf-8')), data=bad)), encoding='utf-8')
    c = client(season, cache_dir=tmp_path)
    assert c.event_live(1, event) == data and c.api.calls == ['/event/1/live/']


def stats(change):
    def apply(path, d):
        if '/live/' in path:
            for el in d['elements']:
                change(el['stats'])
        return d
    return apply


def test_xg_is_zero_everywhere(season):
    with pytest.raises(ApiError, match="expected_goals is 0 for every player"):
        history(client(season, stats(lambda s: s.update(expected_goals='0.00'))), season)


@pytest.mark.parametrize("field", ['expected_goals', 'expected_assists', 'expected_goals_conceded', 'minutes'])
def test_a_needed_live_field_is_missing(season, field):
    with pytest.raises(ApiError, match=f"lacks {field}"):
        history(client(season, stats(lambda s: s.pop(field))), season)


def test_another_missing_field_is_shown_in_the_summary(season, messages):
    """bonus is missing: the plan is made, with a warning that also reaches BEFORE YOU DECIDE."""
    from fplopt.summary import _alerts
    hist, _ = history(client(season, stats(lambda s: s.pop('bonus'))), season)
    assert (hist['bonus'] == 0).all() and any("lacks fields ['bonus']" in m for m in messages())
    r = SimpleNamespace(warnings=[{'code': 'live_fields_missing', 'message': 'x'}], solver=SimpleNamespace(proven=True),
                        chips=SimpleNamespace(advice=None), squad=[], squad_value_high=None, squad_value=None,
                        current_gw=8)
    assert [a['code'] for a in _alerts(r)] == ['live_fields_missing']


@pytest.mark.parametrize("name, field", [('events', 'is_next'), ('elements', 'chance_of_playing_next_round'),
                                         ('elements', 'now_cost'), ('teams', 'id')])
def test_bootstrap_field_missing(season, name, field):
    def drop(path, d):
        del d[name][-1][field]
        return d
    with pytest.raises(ApiError, match=f"'{name}' of /bootstrap-static/ lacks {field}"):
        client(season, drop).bootstrap()


@pytest.mark.parametrize("reply", [{}, [], {'events': []}])
def test_bootstrap_list_missing(season, reply):
    with pytest.raises(ApiError, match="has no 'events' list"):
        client(season, lambda path, d: reply).bootstrap()
