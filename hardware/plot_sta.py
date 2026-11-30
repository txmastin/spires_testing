"""Regenerate Fig. 4: spike-triggered average, live against muted.

Usage: python plot_sta.py data/day4b_live_600s.csv.xz data/day4b_mute.csv.xz Figure4.pdf
"""
import sys
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
from sta import LAGS, sta

live, mute, out = sys.argv[1:4]
fig, ax = plt.subplots(figsize=(7.4, 3.6))
ax.axvspan(-0.5, 6.5, color="#e8a89c", alpha=0.35, lw=0)
ax.text(3, -0.228, "integration band", color="#b5483a", ha="center", fontsize=9)
ax.axhline(0, color="k", lw=1.2)
ax.axvline(0, color="k", lw=0.8, ls=":")
for path, colour, label in [(live, "#c0392b", "live (afferent column intact)"),
                            (mute, "#2471a3", "muted (column zeroed)")]:
    excess, se = sta(path)
    ax.errorbar(LAGS, excess, se, color=colour, marker="o", ms=4, lw=1.6,
                capsize=2.5, label=label)
ax.set_xlim(-8.7, 24.7)
ax.set_ylim(-0.26, 0.5)
ax.set_xlabel("lag from hardware spike, ms")
ax.set_ylabel("excess software spikes per ms")
ax.grid(alpha=0.3)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(loc="upper right", fontsize=9)
fig.tight_layout()
fig.savefig(out)
