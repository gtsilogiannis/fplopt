"""An unknown team id stops the run before the season is downloaded."""
import pytest

from fplopt.engine import Options, optimize
from fplopt.errors import NotFoundError
from fpl_fake import FakeApi, build_manager
from conftest import FakeClient


def test_unknown_team_stops_before_the_other_downloads(season):
    api = FakeApi(season, build_manager(season))
    real = api.respond

    def respond(path):
        if path.startswith('/entry/'):
            api.calls.append(path)
            raise NotFoundError("404 Not Found")
        return real(path)
    api.respond = respond
    with pytest.raises(NotFoundError):
        optimize(FakeClient(api), Options(team_id=999, lookahead=1))
    assert api.calls == ['/bootstrap-static/', '/entry/999/history/']
