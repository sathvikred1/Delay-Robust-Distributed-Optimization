"""Analysis helpers for deferred checkpoints; never combine protocol strata."""
import numpy as np


def step_estimates(frame, x, y, points=201):
    """Carry the last measured state over common support, with sample SD."""
    traces = [g.sort_values("elapsed_seconds").drop_duplicates(x, keep="last").sort_values(x)
              for _, g in frame.groupby("run_id")]
    if not traces:
        return None
    low = max(t[x].min() for t in traces)
    high = min(t[x].max() for t in traces)
    if high <= low:
        return None
    if points is None:
        grid = np.unique(np.concatenate([t[x].to_numpy() for t in traces]+[np.array([low,high])]))
        grid = grid[(grid >= low) & (grid <= high)]
    else:
        grid = np.linspace(low, high, points)
    values = np.array([t[y].to_numpy()[np.searchsorted(t[x].to_numpy(), grid, side="right")-1]
                       for t in traces])
    return grid, values.mean(axis=0), values.std(axis=0, ddof=1) if len(values) > 1 else None


def protocol_selection(raw, phase="primary", regime="matched", rate=0.05):
    """A single phase/regime/rate is required before method comparisons."""
    return raw[(raw.study_phase == phase) & (raw.batch_regime == regime)
               & np.isclose(raw.learning_rate, rate)].copy()
