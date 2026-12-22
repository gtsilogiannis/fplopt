"""--max-hits: a hit is only a paid transfer, never a way to buy a free one for later."""
import pytest

from fplopt.milp import solve_plan
from toy_pools import add, base_squad, fill, toy_pool, weights

H = [8, 9]


def pool_with_gw9_targets(n):
    """n midfielders worth +10 from GW9 on; the tests fix the GW8 squad, so every transfer is in GW9."""
    pool = toy_pool()
    fill(pool, H)
    sq = base_squad(pool)
    for k in range(n):
        add(pool, 50 + k, 3, 5.0, {8: 0.0, 9: 12.0})
    return pool, sq


@pytest.mark.parametrize("max_hits", [1, 2])
def test_no_hit_without_a_paid_transfer(max_hits):
    pool, sq = pool_with_gw9_targets(4)
    res = solve_plan(pool, H, weights(H), sq, 75.0, 1, max_hits=max_hits, force_squad={8: sq})
    assert len(res['plan'][9]['in']) == 2 + max_hits             # 2 free in GW9 and the paid ones
    for g in H:
        pg = res['plan'][g]
        assert res['values'][f"hits_{g}"] == pytest.approx(pg['hits'], abs=1e-6)     # as the game counts them
        assert pg['hits'] <= max_hits


def test_cap_of_zero_and_no_cap():
    pool, sq = pool_with_gw9_targets(4)
    assert sum(p['hits'] for p in solve_plan(pool, H, weights(H), sq, 75.0, 1, max_hits=0)['plan'].values()) == 0
    free = solve_plan(pool, H, weights(H), sq, 75.0, 1)
    assert sum(len(p['in']) for p in free['plan'].values()) == 4
