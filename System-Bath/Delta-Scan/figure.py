"""
The final figure of the Delta scan: log10(beta*hbar*k) vs log10(beta*Delta) at fixed epsilon, for both
frictions -- Low-Friction/ in the top panel, High-Friction/ in the bottom one -- on a shared x axis
and ONE common y range:

    lines           BOMD-Classical (BOMD), MASH-Classical (MASH), HEOM-Libra (HEOM), the Zusman rate
    points + error  MASH-Quantum (MASH-RPMD), error bar = the block-analysis SE of the rate

    python3 figure.py                          # -> figure.png
    python3 figure.py --xlim -0.6 0.6          # fixed x window
    python3 figure.py --ylim -3.5 -0.5         # fixed y window (default: spans both panels' data)
    python3 figure.py --no-theory --out scan.png

It only reads each method's scan_rates.txt (the `log10_delta`, `rate`, `rate_err` arrays), so make
those first, in each friction dir:

    HEOM-Libra/                                    python3 2_collect.py
    BOMD-Classical/ MASH-Classical/ MASH-Quantum/  python ../../../scan_rates.py */ --ncores 16

A method directory without a scan_rates.txt is skipped with a warning. The Zusman curve of a panel
takes Omega, Gamma, Lambda, epsilon from that friction's HEOM-Libra/config.yaml (Marcus and the
quantum nonadiabatic rate are computed but left out of the plot).
"""

import os
import re
import argparse
import importlib.util

import numpy as np
from scipy.special import iv
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

script_dir = os.path.dirname(os.path.abspath(__file__))

# panels, top to bottom: (directory, label)
FRICTIONS = [("Low-Friction", "Low friction"), ("High-Friction", "High friction")]
HEOM_DIR = "HEOM-Libra"
# (directory, legend label, colour): drawn as lines, no error bars
LINES = [("BOMD-Classical", "BOMD", "g"),
         ("MASH-Classical", "MASH", "b"),
         (HEOM_DIR,         "HEOM", "k")]
# (directory, legend label, colour, marker): drawn as points with error bars
POINTS = [("BOMD-Quantum", "BOMD-RPMD", "g", "o"),
          ("MASH-Quantum", "MASH-RPMD", "b", "o")]
THEORY = ("Zusman", "darkorange")

ap = argparse.ArgumentParser()
ap.add_argument("--xlim", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                help="x range in log10(beta*Delta) (default: spans all the data)")
ap.add_argument("--ylim", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                help="common y range in log10(k beta hbar) (default: spans both panels' data)")
ap.add_argument("--rates", default="scan_rates.txt", help="summary file name in each method dir")
ap.add_argument("--no-theory", action="store_true", help="leave out the Zusman curve")
ap.add_argument("--out", default="figure.png", help="output png (relative to this directory)")
args = ap.parse_args()


def read_scan(path):
    """The `name = [...]` / `name = value` lines of a scan_rates.txt -> {name: array or float}."""
    out = {}
    with open(path) as f:
        for line in f:
            m = re.match(r"^(\w+)\s*=\s*(.+)$", line.strip())
            if not m:
                continue
            name, val = m.group(1), m.group(2).strip()
            if val.startswith("["):
                out[name] = np.array([float(x) for x in val.strip("[]").split(",") if x.strip()])
            else:
                out[name] = float(val)
    return out


def load_scan(rel):
    """scan_rates.txt of one method dir (relative to this script), or None with a warning."""
    path = os.path.join(script_dir, rel, args.rates)
    if not os.path.isfile(path):
        print(f"WARNING: {os.path.join(rel, args.rates)} not found - skipping {rel}")
        return None
    s = read_scan(path)
    if "log10_delta" not in s or "rate" not in s:
        print(f"WARNING: no log10_delta / rate arrays in {path} - skipping {rel}")
        return None
    if "rate_err" not in s:
        s["rate_err"] = np.zeros_like(s["rate"])
    return s


def load_config(rel):
    """CONFIG of an RP_MASH method dir (its config.py), or None."""
    path = os.path.join(script_dir, rel, "config.py")
    if not os.path.isfile(path):
        return None
    spec = importlib.util.spec_from_file_location("_figure_cfg_" + re.sub(r"\W", "_", rel), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.CONFIG


def curve(friction, method, label):
    """(x, y, yerr) of one method of one friction, or None: x = log10(beta*Delta), y = log10(k beta),
    yerr = SE(k) / (k ln 10).  HEOM's scan_rates.txt carries its own beta and log10(beta*Delta)."""
    rel = os.path.join(friction, method)
    s = load_scan(rel)
    if s is None:
        return None
    if method == HEOM_DIR:
        beta, xshift = float(s.get("beta", 1.0)), 0.0
    else:
        cfg = load_config(rel)
        beta = float(cfg["beta"]) if cfg else 1.0
        xshift = np.log10(beta)
    k, sk = s["rate"], s["rate_err"]
    ok = np.isfinite(k) & (k > 0)
    if not ok.all():
        print(f"WARNING: {rel}: dropping {int((~ok).sum())} point(s) with no positive rate")
    if not ok.any():
        print(f"WARNING: {rel}: no positive rate at all - skipping")
        return None
    return s["log10_delta"][ok] + xshift, np.log10(k[ok] * beta), sk[ok] / (k[ok] * np.log(10))


def zusman(friction, x):
    """log10(k_Zusman beta) on x = log10(beta*Delta), from that friction's HEOM-Libra/config.yaml."""
    path = os.path.join(script_dir, friction, HEOM_DIR, "config.yaml")
    if not os.path.isfile(path):
        print(f"WARNING: {os.path.relpath(path, script_dir)} not found - no theory curve for {friction}")
        return None
    with open(path) as f:
        cfg = yaml.safe_load(f)
    beta = 1.0                                     # the configs are in units of 1/beta (beta = 1 a.u.)
    Omega, Gamma = cfg["system"]["Omega"] / beta, cfg["system"]["Gamma"] / beta
    Lambda, epsilon = cfg["system"]["Lambda"] / beta, cfg["system"]["epsilon"] / beta
    Delta = 10.0 ** x / beta
    kMT = 2 * np.pi * Delta**2 * np.sqrt(beta / (4 * np.pi * Lambda)) \
          * np.exp(-beta * (Lambda - epsilon)**2 / (4 * Lambda))
    kZUS = kMT / (1 + 4 * np.pi * Delta**2 * Gamma / (Lambda * Omega**2))
    # quantum nonadiabatic rate, kept for reference (not plotted)
    _kNAD = 2 * np.pi / Omega * Delta**2 * np.exp(0.5 * beta * epsilon) \
            * np.exp(-Lambda / (Omega * np.tanh(0.5 * beta * Omega))) \
            * iv(epsilon / Omega, 2 * Lambda * np.exp(-0.5 * beta * Omega)
                 / (Omega * (1 - np.exp(-beta * Omega))))
    return np.log10(kZUS * beta)


# ---------------------------------------------------------------- data of both panels
panels = []          # (friction, label, gamma, {method: (x, y, yerr)})
for friction, flabel in FRICTIONS:
    data = {}
    for method, mlabel, *_ in LINES + POINTS:
        c = curve(friction, method, mlabel)
        if c is not None:
            data[method] = c
    mc = load_config(os.path.join(friction, "MASH-Classical"))
    gamma = mc["langevin_params"]["gamma"] if mc and "langevin_params" in mc else None
    panels.append((friction, flabel, gamma, data))
    print(f"{friction}: " + (", ".join(f"{m} ({len(c[0])} pts)" for m, c in data.items()) or "no data"))

xs = [c[0] for *_, data in panels for c in data.values()]
if not xs:
    raise SystemExit(f"no {args.rates} in any method directory under {script_dir} - nothing to plot")
xmin, xmax = min(x.min() for x in xs), max(x.max() for x in xs)
Dx = max(xmax - xmin, 0.1)
xlim = tuple(args.xlim) if args.xlim is not None else (xmin - 0.05 * Dx, xmax + 0.05 * Dx)
x_fine = np.linspace(xlim[0], xlim[1], 400)
theory = {} if args.no_theory else {f: zusman(f, x_fine) for f, *_ in panels}

# common y range: every plotted value of both panels (points with their error bars, the theory
# curve inside the x window), padded 5%
ys = []
for friction, _, _, data in panels:
    for method, (x, y, e) in data.items():
        if method in [p[0] for p in POINTS]:
            ys += [y - e, y + e]
        else:
            ys.append(y)
    if theory.get(friction) is not None:
        ys.append(theory[friction])
ys = np.concatenate([np.ravel(y) for y in ys])
ys = ys[np.isfinite(ys)]
ylo, yhi = ys.min(), ys.max()
Dy = max(yhi - ylo, 0.1)
ylim = tuple(args.ylim) if args.ylim is not None else (ylo - 0.05 * Dy, yhi + 0.05 * Dy)
print(f"x range {xlim[0]:.3f} .. {xlim[1]:.3f},  common y range {ylim[0]:.3f} .. {ylim[1]:.3f}")

# ---------------------------------------------------------------- figure
plt.rcParams.update({
    'figure.dpi': 150,
    'figure.facecolor': 'white',
    'figure.edgecolor': 'white',
    'lines.linewidth': 2,
    'axes.linewidth': 3,
    'axes.labelsize': 18,
    'axes.titlesize': 18,
    'xtick.direction': 'in',
    'xtick.top': True,
    'ytick.direction': 'in',
    'ytick.right': True,
    'xtick.major.width': 1.5,
    'ytick.major.width': 1.5,
    'xtick.major.size': 5,
    'ytick.major.size': 5,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 13,
    'legend.frameon': False,
})

fig, axs = plt.subplots(len(panels), 1, figsize=(8, 9), sharex=True, sharey=True)
axs = np.atleast_1d(axs)
for ax, (friction, flabel, gamma, data) in zip(axs, panels):
    if theory.get(friction) is not None:
        ax.plot(x_fine, theory[friction], color=THEORY[1], lw=1.8, zorder=1)
    for method, mlabel, color in LINES:
        if method in data:
            x, y, _ = data[method]
            ax.plot(x, y, color=color, lw=2.0, zorder=2)
    for method, mlabel, color, mk in POINTS:
        if method in data:
            x, y, e = data[method]
            ax.errorbar(x, y, e, fmt=mk, color=color, markersize=6, linewidth=1.5, capsize=3, zorder=3)
    if not data:
        ax.text(0.5, 0.5, f"no {flabel.lower()} data", ha="center", va="center", transform=ax.transAxes,
                fontsize=14, color="0.4")
    ax.text(0.03, 0.93, flabel + (rf" ($\gamma$ = {gamma:g})" if gamma is not None else ""),
            transform=ax.transAxes, ha="left", va="top", fontsize=15,
            bbox=dict(facecolor="white", edgecolor="0.6", boxstyle="round,pad=0.3"))
    ax.set_ylabel(r"$\log_{10}(k\beta\hbar)$")
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
axs[-1].set_xlabel(r"$\log_{10}(\beta\Delta)$")

# one method legend above the top panel
handles = []
if not args.no_theory and any(t is not None for t in theory.values()):
    handles.append(Line2D([], [], color=THEORY[1], lw=1.8, label=THEORY[0]))
for method, mlabel, color in LINES:
    if any(method in d for *_, d in panels):
        handles.append(Line2D([], [], color=color, lw=2.0, label=mlabel))
for method, mlabel, color, mk in POINTS:
    if any(method in d for *_, d in panels):
        handles.append(axs[0].errorbar([], [], [], fmt=mk, color=color, markersize=6, linewidth=1.5,
                                       capsize=3, label=mlabel))
axs[0].legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles),
              borderaxespad=0.2, handletextpad=0.4, columnspacing=1.2)

fig.tight_layout()
fig.subplots_adjust(hspace=0.06)        # panels nearly touching, shared x axis
png = args.out if os.path.isabs(args.out) else os.path.join(script_dir, args.out)
fig.savefig(png)
print(f"wrote {png}")
