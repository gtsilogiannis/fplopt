"""Prediction log and its evaluation against the actual points.

Before each deadline the optimizer appends one row per player of the pool to
predictions_log.csv; after the gameweek, `--mode evaluate --gw N` compares them with the
actual points and with FPL's own ep_next."""
import logging
import os
import tempfile
from dataclasses import dataclass, field

import pandas as pd

from .errors import DataError, InputError, UserActionError

log = logging.getLogger(__name__)

PREDICTIONS_FILE = "predictions_log.csv"
XI_ROLES = ['Start', 'Captain', 'Vice']   # logged roles of the starting XI


def season_of(events):
    """'2026-27' from the deadline of the first gameweek of bootstrap-static; None if it is missing."""
    first = min(events, key=lambda e: e['id']).get('deadline_time')
    if not first:
        return None
    year = int(first[:4])
    return f"{year}-{(year + 1) % 100:02d}"


def _same(column, value):
    """Rows whose value equals `value`; None matches the empty cells (logs written before the column existed)."""
    return column.isna() if value is None else column == value


def _read_log(path):
    df = pd.read_csv(path)
    for col, kind in (('Season', 'object'), ('Team_ID', 'Int64')):
        df[col] = (df[col] if col in df else pd.Series(pd.NA, index=df.index)).astype(kind)
    return df


def log_predictions(gw, players, roles, path=PREDICTIONS_FILE, season=None, team_id=None):
    """Append one row per player in the pool for this GW.

    Every player of the pool is logged, not only the XI, so the evaluation is not limited to the
    players the optimizer already liked. Re-running for the same GW, season and team replaces those rows; other
    teams and seasons stay. The file is replaced atomically, so a stopped run cannot damage it.
    roles: {player id: 'Captain' / 'Vice' / 'Start' / 'Bench'} of the chosen squad."""
    new = pd.DataFrame([{
        'Gameweek': gw, 'Player_ID': p['id'], 'Name': p['name'], 'Position': p['position'],
        'Model_xP': p['xp_gw'][gw], 'FPL_ep_next': p['ep_next'],
        'Role': roles.get(p['id'], 'Pool'),  # 'Pool' = not in the chosen squad ('None' reads back as NaN)
        'Source': p['source'], 'Season': season, 'Team_ID': team_id,
    } for p in players if gw in p['xp_gw']]).astype({'Season': 'object', 'Team_ID': 'Int64'})
    if os.path.isfile(path):
        old = _read_log(path)
        old = old[~((old['Gameweek'] == gw) & _same(old['Season'], season) & _same(old['Team_ID'], team_id))]
        new = pd.concat([old, new], ignore_index=True)
    folder = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=folder, prefix=os.path.basename(path), suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as fh:
            new.to_csv(fh, index=False)
        os.replace(tmp, path)
    except BaseException:
        os.remove(tmp)
        raise
    log.info(f"[*] {len(players)} predictions for GW{gw} written to {path}")


@dataclass
class EvalRow:
    """Errors of one group of players: model vs FPL's ep_next."""
    label: str
    n: int
    mae: float
    mae_fpl: float
    bias: float
    bias_fpl: float


@dataclass
class EvaluateResult:
    gw: int
    log_path: str
    rows: list = field(default_factory=list)       # [EvalRow]; empty if the log has no row for gw
    xi_predicted: float = None                      # XI + captain (captain counted twice)
    xi_actual: float = None


def _rows_of(df, gw, season, team):
    """The rows of one GW, season and team. Rows without a season (older logs) are used only if none has it."""
    df = df[df['Gameweek'] == gw]
    tagged = df[_same(df['Season'], season)]
    df = tagged if not tagged.empty else df[df['Season'].isna()]
    if team is not None:
        return df[(df['Team_ID'] == team).fillna(False) | df['Team_ID'].isna()]
    teams = sorted(df['Team_ID'].dropna().unique())
    if len(teams) > 1:
        raise InputError(f"The log has GW{gw} predictions of {len(teams)} teams "
                         f"({', '.join(map(str, teams))}): choose one with --team.")
    return df


def evaluate(client, gw, path=PREDICTIONS_FILE, team=None):
    """Compare the logged predictions of one GW with the actual points.

    The GW must be finished; while FPL has not checked its data the points can still change, so a
    warning is given.

    Per-player errors use unmultiplied points (the captain is not doubled), and FPL's own ep_next
    for the same players is the baseline."""
    if not os.path.isfile(path):
        raise DataError(f"{path} not found. Run an optimization before the GW deadline first.")
    result = EvaluateResult(gw=gw, log_path=path)
    events = client.bootstrap()['events']
    event = next((e for e in events if e['id'] == gw), {})
    if not event.get('finished'):
        raise UserActionError(f"GW{gw} is not finished yet: evaluate it after its last match.")
    if not event.get('data_checked'):
        log.warning(f"[WARNING] GW{gw} is not final yet: its points can still change (bonus, corrections).",
                    extra={'code': 'gw_not_final'})
    df = _rows_of(_read_log(path), gw, season_of(events), team)
    if df.empty:
        log.warning(f"[WARNING] {path} has no predictions for GW{gw}.", extra={'code': 'no_predictions'})
        return result

    live_data = client.event_live(gw)
    actual = {el['id']: el['stats']['total_points'] for el in live_data['elements']}
    df = df.assign(Actual=df['Player_ID'].map(actual).fillna(0.0))

    def group(label, d):
        if d.empty:
            return
        e_m = d['Model_xP'] - d['Actual']
        e_f = d['FPL_ep_next'] - d['Actual']
        result.rows.append(EvalRow(label, len(d), float(e_m.abs().mean()), float(e_f.abs().mean()),
                                   float(e_m.mean()), float(e_f.mean())))

    group("All logged", df)
    group("Relevant (model or FPL >= 2)", df[(df['Model_xP'] >= 2) | (df['FPL_ep_next'] >= 2)])
    group("Your starting XI", df[df['Role'].isin(XI_ROLES)])

    # Team total, captain counted twice on both sides. Autosubs are ignored.
    xi = df[df['Role'].isin(XI_ROLES)]
    if not xi.empty:
        cap = xi[xi['Role'] == 'Captain']
        result.xi_predicted = float(xi['Model_xP'].sum() + cap['Model_xP'].sum())
        result.xi_actual = float(xi['Actual'].sum() + cap['Actual'].sum())
    return result
