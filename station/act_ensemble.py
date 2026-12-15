"""Temporal ensembling for ACT, indexed by executed actions, not wall time."""
import numpy as np

DEFAULT_INTERVAL = 10
DECAY = 0.01


def ensemble_window(horizon, interval):
    window = min(100, horizon)
    if not 1 <= interval < window:
        raise ValueError(f"时间集成需要预测重叠，请将重算间隔设为 1–{window - 1} 步。")
    return window


class ActEnsemble:
    """Merge predictions for the same future step. Keep no past trial data."""

    def __init__(self, interval):
        self.interval = interval
        self.history = []
        self.merged_steps = 0

    def clear(self):
        self.history.clear()

    def accept(self, start, chunk):
        chunk = np.asarray(chunk, dtype=float)
        if chunk.ndim != 2 or chunk.shape[1] != 6 or not np.isfinite(chunk).all():
            raise ValueError("ACT 需要有限的六维关节预测。")
        ensemble_window(len(chunk), self.interval)
        if self.history and start != self.history[-1][0] + self.interval:
            self.clear()
        self.history = [(i, seq) for i, seq in self.history if i + len(seq) > start]
        self.history.append((start, chunk))
        # As in ACT, give the earliest prediction slightly more weight.
        total = np.zeros((self.interval, 6))
        weights = np.zeros((self.interval, 1))
        for index, (origin, seq) in enumerate(self.history):
            offset = start - origin
            aligned = seq[offset:offset+self.interval]
            weight = np.exp(-DECAY * index)
            total[:len(aligned)] += weight * aligned
            weights[:len(aligned)] += weight
        self.merged_steps += int((weights[:, 0] > 1).sum())
        return total / weights
