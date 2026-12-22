"""Saved teams of the backtest (JSON) and the timing script on a team whose chip is already played."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import backtest_season as B    # noqa: E402
import bench_chip_solve as T   # noqa: E402
from fplopt.errors import InputError   # noqa: E402


def test_state_round_trip(tmp_path):
    m = B.Manager()
    m.squad, m.purchase, m.bank = [3, 4], {3: np.int64(55), 4: 60}, np.int64(12)
    m.picks, m.banks = {2: [3, 4]}, {2: 12}
    m.saved = ([3, 5], {3: 55, 5: 70}, 2)
    m.chips = [{'name': 'freehit', 'event': 2}]
    B.save_state(m, tmp_path / "s.json")
    assert vars(B.read_state(tmp_path / "s.json")) == vars(m)


def test_a_played_chip_is_skipped(monkeypatch, capsys, tmp_path):
    def run_case(states, case, chip, la, limit, passes):
        if chip == 'WC':
            raise InputError("WC cannot be played in GW8: GW2-19 played GW5")
        return {k: chip if k == 'chip' else 0 for k in T.FIELDS}
    monkeypatch.setattr(T, 'run_case', run_case)
    monkeypatch.setattr(T, 'record_passes', list)
    out = tmp_path / "b.csv"
    monkeypatch.setattr(sys, 'argv', ['x', '--states', 'st', '--cases', '2025-26:8', '--lookahead', '3', '--out', str(out)])
    T.main()
    text = capsys.readouterr().out
    assert "case 2025-26:8 | chip WC | lookahead 3 | skipped: WC cannot be played in GW8" in text
    assert "chip FH" in text and len(out.read_text().splitlines()) == 2
