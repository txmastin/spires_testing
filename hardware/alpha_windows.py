"""Usage  : python alpha_windows.py data/CaptureA_FullBand40sec.csv.xz data/CaptureA_FullBand80sec.csv.xz
             [--tcol 0] [--vcol 1] [--vs 30] [--rs 47000] [--fit log|all]

Order of operations:
  1. REPRODUCE the published 0.03-3 s numbers first (baseline-subtracted
     0.543 / 0.542; droop-corrected 0.556 / 0.555; no baseline 0.486 / 0.521).
     Both sampling schemes are printed. If neither reproduces, stop: the onset,
     baseline or file is not what the August refit used.
  2. Window sweep INSIDE the band (one-decade and half-decade sliding windows
     within 0.03-3 s). This is the window dependence to report.
  3. Window sweep OUTSIDE the band, for comparison with the reviewer's
     0.16-0.70, and the local slope d lnV / d ln t versus t.
"""
import sys, os, argparse, lzma
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--tcol", type=int, default=0)
ap.add_argument("--vcol", type=int, default=1)
ap.add_argument("--vs", type=float, default=30.0)
ap.add_argument("--rs", type=float, default=47e3)
ap.add_argument("--t0-shift-ms", type=float, default=0.0,
                help="shift the detected onset (ms, negative = earlier) for sensitivity checks")
ap.add_argument("--fit", choices=["log", "all"], default="log",
                help="sampling used for the sweep: log-spaced resample or every sample")
ap.add_argument("--out", default="alpha_windows")
ap.add_argument("--band", type=float, nargs=2, default=(0.03, 3.0),
                help="fit window (s) for sections 1 and 1b; the revised manuscript uses 0.1 3")
args = ap.parse_args()

PUB = {"raw": (0.486, 0.521), "base": (0.543, 0.542), "droop": (0.556, 0.555)}
BAND = tuple(args.band)


def read_scope_csv(path):
    """Skip header lines until the time and voltage columns both parse."""
    skip = 0
    opener = lzma.open if path.endswith(".xz") else open
    with opener(path, "rt", errors="replace") as f:
        for skip, line in enumerate(f):
            p = line.strip().split(",")
            try:
                float(p[args.tcol]); float(p[args.vcol]); break
            except (ValueError, IndexError):
                continue
    d = np.loadtxt(path, delimiter=",", skiprows=skip, usecols=(args.tcol, args.vcol))
    return d[:, 0], d[:, 1], skip


_cache = {}


def prepare(path, shift_ms=None):
    if path not in _cache:
        _cache[path] = read_scope_csv(path)
    t, v, skip = _cache[path]
    shift_ms = args.t0_shift_ms if shift_ms is None else shift_ms
    dt = np.median(np.diff(t[:1000]))
    # Onset on 0.5 ms block means, not single samples: MSO24 captures at
    # 1.5 V/div have a 60 mV LSB and ~30 mV noise, so single-sample thresholds
    # fire on noise or tens of ms late. Rule (fixed before the sweep):
    # onset = first 0.5 ms block more than 3 sigma(block) above the pre-step
    # baseline that stays above it for the next 10 ms.
    nb = max(1, int(round(5e-4 / dt)))
    i_coarse = int(np.argmax(v > 0.3))          # well into the rise
    pre = v[: max(nb * 20, i_coarse - int(0.2 / dt))]
    base = pre.mean()
    bm = pre[: len(pre) // nb * nb].reshape(-1, nb).mean(1)
    sb = bm.std()
    lo = max(0, i_coarse - int(0.3 / dt))
    seg = v[lo: i_coarse + int(0.05 / dt)]
    blk = seg[: len(seg) // nb * nb].reshape(-1, nb).mean(1)
    above = blk > base + 3 * sb
    run = int(round(0.010 / 5e-4))
    j = next((k for k in range(len(blk) - run) if above[k: k + run].all()), None)
    if j is None:
        sys.exit(f"{path}: no sustained rise found -- check --vcol")
    i_on = lo + j * nb + int(round(shift_ms * 1e-3 / dt))
    s0 = sb
    t0 = t[i_on] - dt / 2
    tr, vr = t[i_on:] - t0, v[i_on:]
    vb = vr - base
    I0 = args.vs / args.rs
    I = (args.vs - vb) / args.rs
    Q = np.cumsum(I) * dt               # charge delivered since onset
    vdc = vb * I0 / (Q / tr)            # droop-corrected: nominal / mean delivered current
    info = dict(path=path, header_rows=skip, dt=dt, n=len(t), base=base, base_sd=s0, t_onset_abs=t0,
                t_onset=t0, pre_samples=i_on, v_at_3s=np.interp(3.0, tr, vb), tend=tr[-1])
    return tr, {"raw": vr, "base": vb, "droop": vdc}, info


def slope(t, y, a, b, mode):
    m = (t >= a) & (t <= b) & (y > 0)
    tt, yy = t[m], y[m]
    if len(tt) < 5:
        return np.nan
    if mode == "log":
        g = np.logspace(np.log10(tt[0]), np.log10(tt[-1]), 400)
        yy = np.interp(g, tt, yy); tt = g
    return np.polyfit(np.log(tt), np.log(yy), 1)[0]


out, lines = {}, []
P = lambda s="": (print(s), lines.append(s))
for f in args.files:
    t, Y, info = prepare(f)
    out[f] = (t, Y, info)
    P("=" * 78)
    P(f"{f}")
    P(f"  header rows {info['header_rows']}  dt {info['dt']*1e6:.2f} us  samples {info['n']}"
      f"  baseline {info['base']*1e3:+.2f} mV (0.5 ms block sd {info['base_sd']*1e3:.2f})"
      f"  onset at t = {info['t_onset']:.4f} s in file time")
    P(f"  ladder voltage at t = 3 s: {info['v_at_3s']:.3f} V   (record: 3.06 / 3.08 V; nominal model 3.064 V)")
    P(f"  record length after onset {info['tend']:.1f} s")

P(f"\n1. {BAND[0]:g}-{BAND[1]:g} s fits (40 s file first, 80 s second); "
  "'published' is the submitted 0.03-3 s value")
for mode in ("log", "all"):
    for red in ("raw", "base", "droop"):
        vals = [slope(out[f][0], out[f][1][red], *BAND, mode) for f in args.files]
        P(f"  {mode:3s} {red:5s}: " + "  ".join(f"{x:.3f}" for x in vals)
          + f"     published {PUB[red][0]:.3f} / {PUB[red][1]:.3f}")
P("  -> use the sampling mode that reproduces; set it with --fit for the sweep below")

P(f"\n1b. ONSET SENSITIVITY: {BAND[0]:g}-{BAND[1]:g} s fit vs shift of t0 (ms), sampling = {args.fit}")
for sh in (-5, -2, 0, 2, 5):
    row = []
    for red in ("base", "droop"):
        vals = []
        for f in args.files:
            t_, Y_, _ = prepare(f, sh)
            vals.append(slope(t_, Y_[red], *BAND, args.fit))
        row.append(f"{red} " + "/".join(f"{x:.3f}" for x in vals))
    P(f"  shift {sh:+d} ms:  " + "   ".join(row))

wins_in = [(a, a * 10) for a in np.logspace(np.log10(0.03), np.log10(0.3), 6)]
wins_half = [(a, a * 10 ** 0.5) for a in np.logspace(np.log10(0.03), np.log10(3 / 10 ** 0.5), 7)]
wins_out = [(1e-3, 1e-2), (3e-3, 3e-2), (1e-3, 0.1), (1, 10), (3, 30), (1, 40), (5, 40),
            (0.01, 40), (1e-3, 40)]

for red in ("base", "droop"):
    P(f"\n2. INSIDE the band, reduction = {red}, sampling = {args.fit}")
    for name, W in (("one-decade", wins_in), ("half-decade", wins_half)):
        rows = []
        for a, b in W:
            vals = [slope(out[f][0], out[f][1][red], a, b, args.fit) for f in args.files]
            rows.append(vals)
            P(f"  {name:11s} {a:6.3f}-{b:6.3f} s: " + "  ".join(f"{x:.3f}" for x in vals))
        r = np.array(rows)
        P(f"  {name:11s} range across windows and files: {np.nanmin(r):.3f} - {np.nanmax(r):.3f}"
          f"   mean {np.nanmean(r):.3f}  sd {np.nanstd(r):.3f}")

P(f"\n3. OUTSIDE the band (comparison with the reviewer's 0.16-0.70), reduction = base")
for a, b in wins_out:
    vals = [slope(out[f][0], out[f][1]["base"], a, b, args.fit) for f in args.files]
    P(f"  {a:7.3g}-{b:<5g} s: " + "  ".join(f"{x:.3f}" for x in vals))

P("\n   local slope d lnV/d ln t (base reduction), smoothed over +/-0.1 decade:")
tq = np.array([1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1, 3, 10, 30])
for f in args.files:
    t, Y, _ = out[f]
    ls = [slope(t, Y["base"], q / 10 ** 0.1, q * 10 ** 0.1, "log") for q in tq]
    P(f"  {os.path.basename(f)[:26]:26s} " + " ".join(f"{q:g}s:{x:.2f}" for q, x in zip(tq, ls)))

open(args.out + ".txt", "w").write("\n".join(lines) + "\n")
print(f"\nwrote {args.out}.txt")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed: figure skipped"); sys.exit(0)
fig, ax = plt.subplots(figsize=(7, 4.2))
grid = np.logspace(-3, np.log10(40), 60)
for f in args.files:
    t, Y, _ = out[f]
    ls = [slope(t, Y["base"], q / 10 ** 0.1, q * 10 ** 0.1, "log") for q in grid]
    ax.semilogx(grid, ls, "o-", ms=3, label=os.path.basename(f))
ax.axvspan(*BAND, color="0.9", zorder=0, label=f"fit window {BAND[0]:g}-{BAND[1]:g} s")
ax.axvline(5.94e-3, color="0.5", ls=":", lw=0.8); ax.axvline(4.7, color="0.5", ls=":", lw=0.8)
ax.set(xlabel="time since step, s", ylabel="local log-log slope", ylim=(0, 1.05),
       title="Isolated-ladder step: local slope vs time\n(dotted: fastest and slowest branch tau)")
ax.grid(alpha=0.3); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(args.out + ".png", dpi=150)
print(f"wrote {args.out}.png")
