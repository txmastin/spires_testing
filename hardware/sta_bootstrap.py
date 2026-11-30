"""Integrated spike-triggered excess (lags 0..6 ms) with a block bootstrap.

Each 600 s recording is cut into 10 s blocks, which are resampled with
replacement together with the hardware spikes falling in them; the baseline
and the integrated excess are recomputed in each replicate. Resampling whole
blocks keeps the correlation between lags and between successive spikes.

Usage: python sta_bootstrap.py data/day4b_live_600s.csv.xz data/day4b_mute.csv.xz
       [--block-ms 10000] [--reps 5000] [--seed 1]
"""
import argparse
import numpy as np
from sta import LAGS, BAND, load, away_from_spikes

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--block-ms", type=int, default=10000)
ap.add_argument("--reps", type=int, default=5000)
ap.add_argument("--seed", type=int, default=1)
args = ap.parse_args()
rng = np.random.default_rng(args.seed)

for path in args.files:
    t, soft = load(path)
    nb = len(soft) // args.block_ms
    block = np.arange(len(soft)) // args.block_ms
    # per-block sums, so a replicate is a weighted sum over resampled blocks
    band_raw = soft[t[:, None] + LAGS[BAND][None, :]].sum(1)
    spike_sum = np.bincount(t // args.block_ms, band_raw, nb)
    spike_n = np.bincount(t // args.block_ms, None, nb)
    keep = away_from_spikes(t, len(soft)) & (block < nb)
    base_sum = np.bincount(block[keep], soft[keep], nb)
    base_n = np.bincount(block[keep], None, nb)

    def excess(i):
        return (spike_sum[i].sum() / spike_n[i].sum()
                - BAND.sum() * base_sum[i].sum() / base_n[i].sum())

    est = excess(np.arange(nb))
    reps = np.array([excess(rng.integers(0, nb, nb)) for _ in range(args.reps)])
    se = reps.std(ddof=1)
    print(f"{path}: {len(t)} hardware spikes, excess {est:+.3f} "
          f"+/- {se:.3f} ({est / se:+.1f} sigma)")
