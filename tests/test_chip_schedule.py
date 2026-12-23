"""Several chips, one per gameweek: the suggestion comes from the best schedule of all of them."""
from itertools import product

import pytest

from fplopt.chips import advise


def rep(est, exact=None):
    now = 8
    return {'window': {cp: max(e) for cp, e in est.items()},
            'exact': exact or {cp: e[now] for cp, e in est.items()}, 'est': est}


def test_two_chips_that_share_their_best_gameweek():
    """GW8 now, both best in GW9, the last GW of the window. Playing TC now and
    BB in GW9 gives 7.3 + 8.7 = 16.0; BB now and TC in GW9 gives 15.5; waiting with both loses one."""
    adv = advise(rep({'BB': {8: 2.6, 9: 8.7}, 'TC': {8: 7.3, 9: 12.9}}), 8)
    assert adv['pick'] == 'TC'
    assert adv['holds'] == [('BB', 2.6, 9, 8.7, 9)]
    assert adv['shared'] == ('TC', 9, 12.9, ['BB'])


def test_the_reason_is_shown():
    """Summary, --details and JSON say why TC is played now although GW9 is estimated higher."""
    import io
    from types import SimpleNamespace

    from fplopt import report, summary
    from fplopt.engine import ChipSection
    r8 = rep({'BB': {8: 2.6, 9: 8.7}, 'TC': {8: 7.3, 9: 12.9}})
    c = ChipSection(source='x', sets=[('BB', 1, 9, 'available'), ('TC', 1, 9, 'available')], status='computed',
                    window=r8['window'], exact=r8['exact'], error={'BB': 0.1, 'TC': 0.1}, estimates=r8['est'],
                    advice=advise(r8, 8))
    r = SimpleNamespace(chips=c, current_gw=8, horizon=[8, 9], chip_plan=None, options=None)
    states = {s['chip']: s['text'] for s in summary._with_states(r, summary._chips(r))['by_chip']}
    assert states['TC'] == ("Play it this gameweek (+7.3 points); its best gameweek, GW9, goes to Bench Boost "
                            "(one chip per gameweek)")
    assert states['BB'] == "Keep it (now +2.6, best GW9: +8.7)"
    out = io.StringIO()
    report.print_chips(r, out)
    assert "TC is estimated higher in GW9 (+12.9), but only one chip can be played there and the best schedule " \
           "gives it to BB." in out.getvalue()


def test_enough_gameweeks_left_waits():
    """Both best in GW10; the second best place of BB is GW9: nothing is lost by waiting."""
    adv = advise(rep({'BB': {8: 2.0, 9: 8.0, 10: 8.7}, 'TC': {8: 7.3, 9: 7.0, 10: 12.9}}), 8)
    assert adv['pick'] is None and adv['shared'] is None
    assert [(h[0], h[2]) for h in adv['holds']] == [('BB', 9), ('TC', 10)]    # the GW of the schedule


def test_different_best_gameweeks_keep_the_old_rule():
    adv = advise(rep({'BB': {8: 5.0, 9: 3.0, 10: 4.0}, 'TC': {8: 7.0, 9: 7.5, 10: 6.0}}), 8)
    assert adv['pick'] == 'BB' and adv['also'] == [] and adv['shared'] is None
    assert adv['holds'] == [('TC', 7.0, 9, 7.5, 10)]


def test_both_best_now():
    """Both best now: the one that loses more by waiting is played (BB 6 -> 2, TC 7 -> 6.5)."""
    adv = advise(rep({'BB': {8: 6.0, 9: 2.0}, 'TC': {8: 7.0, 9: 6.5}}), 8)
    assert adv['pick'] == 'BB' and adv['also'] == ['TC']


def test_no_gain_now_is_not_played():
    adv = advise(rep({'BB': {8: 2.6, 9: 8.7}, 'TC': {8: 7.3, 9: 12.9}}, exact={'BB': 1.0, 'TC': -0.5}), 8)
    assert adv['pick'] == 'BB'                      # TC loses points in the exact solve


@pytest.mark.parametrize("seed", range(20))
def test_schedule_is_the_best_of_all(seed):
    """Against every assignment of 3 chips to 5 GWs: the pick is on a best schedule, or none plays now."""
    import random
    rng = random.Random(seed)
    est = {cp: {g: round(rng.uniform(0.1, 9), 2) for g in range(8, 13)} for cp in ('FH', 'BB', 'TC')}
    value = {}
    for gws in product(range(8, 13), repeat=3):
        if len(set(gws)) == 3:
            now = next((cp for cp, g in zip(est, gws) if g == 8), None)  # noqa: B905  (3 chips, 3 GWs)
            v = sum(est[cp][g] for cp, g in zip(est, gws))  # noqa: B905  (3 chips, 3 GWs)
            value[now] = max(value.get(now, 0), v)
    assert value[advise(rep(est), 8)['pick']] == pytest.approx(max(value.values()))
