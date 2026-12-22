"""Prediction log and evaluation with hand-computed errors."""
import pandas as pd
import pytest

from fplopt.errors import DataError, InputError, UserActionError
from fplopt.predictions import evaluate, log_predictions, season_of


def player(pid, xp, ep_next, gw=8):
    return {'id': pid, 'name': f"P{pid}", 'position': 3, 'xp_gw': {gw: xp}, 'ep_next': ep_next, 'source': 'model'}


class LiveClient:
    """Answers /event/{gw}/live/ with the given actual points."""

    def __init__(self, points):
        self.points = points

    def bootstrap(self):
        """GW1-9 finished and final, GW10 finished but not checked, GW11 in progress."""
        return {'events': [{'id': g, 'finished': g <= 10, 'data_checked': g <= 9,
                            'deadline_time': f"2026-{8 + g // 5:02d}-15T10:00:00Z"} for g in range(1, 12)]}

    def event_live(self, gw, event=None):
        return {'elements': [{'id': i, 'stats': {'total_points': p}} for i, p in self.points.items()]}


def test_log_replaces_the_same_gameweek(tmp_path, messages):
    path = tmp_path / "log.csv"
    log_predictions(8, [player(1, 2.0, 1.0), player(2, 3.0, 2.0)], {1: 'Captain'}, str(path))
    log_predictions(8, [player(1, 5.0, 1.0)], {}, str(path))            # re-run of GW8
    log_predictions(9, [player(1, 4.0, 1.0, gw=9)], {}, str(path))
    df = pd.read_csv(path)
    assert df[['Gameweek', 'Player_ID', 'Model_xP', 'Role']].values.tolist() == [[8, 1, 5.0, 'Pool'], [9, 1, 4.0, 'Pool']]
    assert messages()[-1] == f"[*] 1 predictions for GW9 written to {path}"


def test_evaluate(tmp_path):
    path = tmp_path / "log.csv"
    players = [player(1, 6.0, 4.0), player(2, 2.0, 3.0), player(3, 1.0, 1.0)]
    log_predictions(8, players, {1: 'Captain', 2: 'Start'}, str(path))
    r = evaluate(LiveClient({1: 10, 2: 1}), 8, str(path))        # player 3 missing: 0 points
    rows = {row.label: row for row in r.rows}
    # Model errors: 6-10 = -4, 2-1 = 1, 1-0 = 1: MAE 2, bias -2/3. FPL: -6, 2, 1: MAE 3, bias -1.
    allr = rows["All logged"]
    assert (allr.n, allr.mae, allr.mae_fpl) == (3, pytest.approx(2.0), pytest.approx(3.0))
    assert (allr.bias, allr.bias_fpl) == (pytest.approx(-2 / 3), pytest.approx(-1.0))
    assert rows["Relevant (model or FPL >= 2)"].n == 2
    assert rows["Your starting XI"].n == 2
    assert (r.xi_predicted, r.xi_actual) == (pytest.approx(6 + 2 + 6), pytest.approx(10 + 1 + 10))   # captain twice


def test_evaluate_without_log(tmp_path):
    with pytest.raises(DataError, match="not found"):
        evaluate(LiveClient({}), 8, str(tmp_path / "missing.csv"))


def test_evaluate_gameweek_not_logged(tmp_path, messages):
    path = tmp_path / "log.csv"
    log_predictions(8, [player(1, 2.0, 1.0)], {}, str(path))
    r = evaluate(LiveClient({1: 3}), 9, str(path))
    assert r.rows == []
    assert messages()[-1] == f"[WARNING] {path} has no predictions for GW9."


def test_evaluate_a_gameweek_not_finished(tmp_path):
    path = tmp_path / "log.csv"
    log_predictions(11, [player(1, 2.0, 1.0, gw=11)], {}, str(path))
    with pytest.raises(UserActionError, match="GW11 is not finished yet"):
        evaluate(LiveClient({1: 0}), 11, str(path))


def test_evaluate_a_gameweek_not_final_warns(tmp_path, messages):
    path = tmp_path / "log.csv"
    log_predictions(10, [player(1, 2.0, 1.0, gw=10)], {}, str(path))
    assert evaluate(LiveClient({1: 3}), 10, str(path)).rows[0].n == 1
    assert "[WARNING] GW10 is not final yet: its points can still change (bonus, corrections)." in messages()


def test_other_teams_and_seasons_stay_in_the_log(tmp_path):
    path = tmp_path / "log.csv"
    for season, team, xp in (("2026-27", 5, 1.0), ("2026-27", 6, 2.0), ("2025-26", 5, 3.0), ("2026-27", 5, 4.0)):
        log_predictions(8, [player(1, xp, 1.0)], {}, str(path), season, team)
    df = pd.read_csv(path)
    assert df[['Season', 'Team_ID', 'Model_xP']].values.tolist() == [
        ["2026-27", 6, 2.0], ["2025-26", 5, 3.0], ["2026-27", 5, 4.0]]
    live = LiveClient({1: 0})
    with pytest.raises(InputError, match=r"2 teams \(5, 6\): choose one with --team"):
        evaluate(live, 8, str(path))
    assert evaluate(live, 8, str(path), team=6).rows[0].mae == pytest.approx(2.0)
    assert evaluate(live, 8, str(path), team=5).rows[0].mae == pytest.approx(4.0)       # this season's row


def test_log_written_before_the_new_columns(tmp_path):
    """An old log has no season or team: its rows are kept, and evaluated when the GW has no newer ones."""
    path = tmp_path / "log.csv"
    old = "Gameweek,Player_ID,Name,Position,Model_xP,FPL_ep_next,Role,Source\n8,1,P1,3,6.0,4.0,Captain,model\n"
    path.write_text(old, encoding='utf-8')
    live = LiveClient({1: 1})
    assert evaluate(live, 8, str(path), team=5).rows[0].mae == pytest.approx(5.0)
    log_predictions(9, [player(1, 2.0, 1.0, gw=9)], {}, str(path), "2026-27", 5)
    log_predictions(8, [player(1, 3.0, 1.0)], {}, str(path), "2026-27", 5)
    lines = path.read_text(encoding='utf-8').splitlines()
    assert lines[1] == "8,1,P1,3,6.0,4.0,Captain,model,,"
    assert evaluate(live, 8, str(path)).rows[0].mae == pytest.approx(2.0)


def test_a_failed_write_leaves_the_old_log(tmp_path, monkeypatch):
    path = tmp_path / "log.csv"
    log_predictions(8, [player(1, 2.0, 1.0)], {}, str(path))
    before = path.read_bytes()

    def broken(self, fh, **kw):
        (fh.write if hasattr(fh, 'write') else open(fh, 'w').write)("Gameweek,")
        raise OSError("disk full")
    monkeypatch.setattr(pd.DataFrame, 'to_csv', broken)
    with pytest.raises(OSError, match="disk full"):
        log_predictions(9, [player(1, 2.0, 1.0, gw=9)], {}, str(path))
    assert path.read_bytes() == before and [p.name for p in tmp_path.iterdir()] == ["log.csv"]


def test_season_of():
    assert season_of([{'id': 2, 'deadline_time': '2027-01-01T10:00:00Z'},
                      {'id': 1, 'deadline_time': '2026-08-15T10:00:00Z'}]) == "2026-27"
    assert season_of([{'id': 1}]) is None
