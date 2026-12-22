"""After the last deadline of the season."""
import pytest

from fplopt.data import get_current_gw
from fplopt.errors import UserActionError


def events(next_gw, finished):
    return [{'id': g, 'is_next': g == next_gw, 'finished': g <= finished} for g in range(1, 39)]


def test_season_over():
    with pytest.raises(UserActionError, match="season is over"):
        get_current_gw(events(None, 38))
    with pytest.raises(UserActionError, match="season is over"):      # GW38 still being played
        get_current_gw(events(None, 37))


def test_before_the_season():
    assert get_current_gw(events(None, 0)) == 1 and get_current_gw(events(8, 7)) == 8
