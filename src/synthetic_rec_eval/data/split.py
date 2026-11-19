from __future__ import annotations

from dataclasses import dataclass
import pandas as pd


@dataclass(frozen=True)
class TemporalSplit:
    history: pd.DataFrame
    followup: pd.DataFrame
    outside: pd.DataFrame


def temporal_split(frame: pd.DataFrame, split: dict) -> TemporalSplit:
    """Inclusive, explicit time windows; no future event enters history."""
    ts = pd.to_datetime(frame["timestamp"], utc=True)
    history_end = pd.to_datetime(split["history_end"], utc=True)
    followup_start = pd.to_datetime(split["followup_start"], utc=True)
    followup_end = pd.to_datetime(split["followup_end"], utc=True)
    if not history_end < followup_start <= followup_end:
        raise ValueError("Expected history_end < followup_start <= followup_end")
    history_mask = ts <= history_end
    followup_mask = (ts >= followup_start) & (ts <= followup_end)
    outside_mask = ~(history_mask | followup_mask)
    return TemporalSplit(
        frame.loc[history_mask].copy(), frame.loc[followup_mask].copy(),
        frame.loc[outside_mask].copy(),
    )

