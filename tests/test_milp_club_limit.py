"""More than 3 players of one club after a real transfer between clubs: the game lets the squad stay
as it is, and asks for at most 3 per club again with the first transfer."""
import pytest

from fplopt.milp import solve_plan
from toy_pools import add, base_squad, fill, toy_pool, weights

H = [8, 9]


def crowded(n):
    """The base squad with n of its players at club 99; every player has the same xP but the captain."""
    pool = toy_pool()
    fill(pool, H)
    sq = base_squad(pool)
    for i in sq[2:2 + n]:
        pool['team'][i] = 99
    return pool, sq


@pytest.mark.parametrize("n", [4, 5])
def test_squad_may_stay_as_it_is(n):
    pool, sq = crowded(n)
    res = solve_plan(pool, H, weights(H), sq, 75.0, 1)
    for g in H:
        assert set(res['plan'][g]['squad']) == set(sq) and res['plan'][g]['hits'] == 0


def test_no_transfer_plan_exists():
    pool, sq = crowded(4)
    res = solve_plan(pool, H, weights(H), sq, 75.0, 1, force_squad={8: sq})
    assert res['status'] == 'Optimal' and res['plan'][8]['in'] == []


@pytest.mark.parametrize("n, sold_from_club", [(4, 1), (5, 2)])
def test_a_transfer_brings_the_limit_back(n, sold_from_club):
    """A forward worth +10 a week is bought: the club must be back to 3 players in the same GW. With
    5 players that takes a second transfer (one free: a hit of 4)."""
    pool, sq = crowded(n)
    add(pool, 50, 4, 5.0, {8: 12.0, 9: 12.0})
    plan = solve_plan(pool, H, weights(H), sq, 75.0, 1)['plan']
    assert 50 in plan[8]['squad']
    for g in H:
        assert sum(1 for i in plan[g]['squad'] if pool['team'][i] == 99) <= 3
    assert plan[8]['hits'] == sold_from_club        # the forward and the players of the club, 1 free


def test_limit_after_a_free_hit():
    """The Free Hit squad has at most 3; the squad it reverts to may stay as it was."""
    pool, sq = crowded(4)
    plan = solve_plan(pool, H, weights(H), sq, 75.0, 1, chip='FH')['plan']
    assert set(plan[9]['squad']) == set(sq) and plan[9]['in'] == []


def test_selling_and_buying_back_does_not_restore_the_exemption():
    """The 4 defenders of the club are bad in GW8 and good in GW9: sold in GW8, all 4 cannot come back."""
    pool, sq = crowded(4)
    for i in sq[2:6]:
        pool['xp'][(i, 8)], pool['xp'][(i, 9)] = -20.0, 15.0
    plan = solve_plan(pool, H, weights(H), sq, 75.0, 5)['plan']
    assert set(plan[8]['squad']) != set(sq)
    assert sum(1 for i in plan[9]['squad'] if pool['team'][i] == 99) == 3
