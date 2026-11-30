"""Spike-triggered average of software reservoir activity on hardware spikes.

Shared by plot_sta.py and sta_bootstrap.py. Each recording is one row per
1 ms reservoir step: step, hw_spike (0/1), soft_spikes (software spikes in
that step), trace.

The excess at each lag is the mean software activity at that lag from a
hardware spike, minus the baseline: the mean activity at every step lying
outside [-8, 24] ms of all hardware spikes. The integrated excess sums the
lags 0..6 ms.
"""
import numpy as np

LAGS = np.arange(-8, 25)
BAND = (LAGS >= 0) & (LAGS <= 6)


def load(path):
    """Hardware spike steps (those with a full lag window) and software counts."""
    d = np.loadtxt(path, delimiter=",", skiprows=1)
    hw, soft = d[:, 1], d[:, 2]
    t = np.nonzero(hw > 0)[0]
    t = t[(t + LAGS[0] >= 0) & (t + LAGS[-1] < len(soft))]
    return t, soft


def away_from_spikes(t, n):
    """Mask of steps outside the lag window of every hardware spike."""
    near = np.zeros(n, bool)
    for k in LAGS:
        near[t + k] = True
    return ~near


def sta(path):
    """Excess per lag and its standard error, treating spikes as independent."""
    t, soft = load(path)
    m = soft[t[:, None] + LAGS[None, :]]
    base = soft[away_from_spikes(t, len(soft))].mean()
    return m.mean(0) - base, m.std(0, ddof=1) / np.sqrt(len(t))
