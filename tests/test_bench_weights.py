"""The bench weights depend on the starting XI, so the MILP is solved in passes (synthetic season, GW8 next).

The plan that comes back is valued with the weights of its own XI, and no other pass was better."""
import pytest

from conftest import FakeClient
from fpl_fake import FakeApi, build_manager
from fplopt import milp
from fplopt.decision import plan_value
from fplopt.engine import Options, optimize


@pytest.fixture(scope="module")
def state(season):
    client = FakeClient(FakeApi(season, build_manager(season)))
    return optimize(client, Options(team_id=1, lookahead=2, chip_report=False, write_log=False,
                                    time_limit=600)).state


def own_weights(res, st):
    return {g: milp.bench_weights(res['plan'][g]['xi'], st.pool['pos'], {i: st.pool['papp'][(i, g)]
                                                                        for i in st.pool['ids']}) for g in st.horizon}


@pytest.mark.parametrize("chip", ['FH', 'WC'])
def test_best_pass_with_its_own_weights(state, chip, monkeypatch):
    st, passes = state, []
    solve = milp.solve_plan

    def spy(*args, **kwargs):
        res = solve(*args, **kwargs)
        passes.append(plan_value(dict(res, beta=own_weights(res, st)), st.pool, st.horizon, st.weights))
        return res
    monkeypatch.setattr(milp, 'solve_plan', spy)
    res = milp.plan_squad(st.pool, st.horizon, st.weights, st.start_squad, st.budget, st.ft0,
                          chip_fix={(chip, 8): 1}, time_limit=600)
    own = own_weights(res, st)
    for g in st.horizon:
        assert res['beta'][g] == pytest.approx(own[g], abs=1e-12)
    assert len(passes) == res['passes'] > 1
    assert res['beta_change'] <= milp.BENCH_BETA_TOL or res['passes'] == milp.BENCH_MAX_PASSES
    value = plan_value(res, st.pool, st.horizon, st.weights)
    assert value == pytest.approx(max(passes), abs=1e-9)
    transfers = sum(len(res['plan'][g]['in']) for g in st.horizon)
    assert res['objective'] == pytest.approx(value - milp.TRANSFER_TIEBREAK * transfers, abs=1e-6)
