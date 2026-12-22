"""The timing script on a team whose chip is already played."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_chip_solve as T   # noqa: E402
from fplopt.errors import InputError   # noqa: E402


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
