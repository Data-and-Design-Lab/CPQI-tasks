"""Shared helpers for all figure/table scripts: loaders, styling, savers."""

import os
import sys

_OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(_OUT, ".mplcache"))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
# numba (used by umap) cannot locate a cache dir for packages on this volume
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(_OUT, ".numba_cache"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
os.makedirs(os.environ["NUMBA_CACHE_DIR"], exist_ok=True)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm


def _bangla_font():
    """Return name of an installed Bengali-capable font, else None."""
    for cand in ("Bangla MN", "Kohinoor Bangla", "Bangla Sangam MN",
                 "Noto Sans Bengali", "Nirmala UI", "Vrinda"):
        try:
            if any(f.name == cand for f in _fm.fontManager.ttflist):
                return cand
        except Exception:
            pass
    return None


BANGLA = _bangla_font()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

# keep a Latin font primary but add the Bengali font as a per-glyph fallback so
# Bangla complaint text renders instead of tofu boxes
_family = ["DejaVu Sans"] + ([BANGLA] if BANGLA else [])
plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
    "font.size": 10,
    "font.family": _family,
    "axes.unicode_minus": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "figure.autolayout": False,
})

PALETTE = ["#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed", "#0891b2"]


# ------------------------------------------------------------------
# Loaders
# ------------------------------------------------------------------
def features():
    return pd.read_csv(os.path.join(C.BASE_DIR, "feeder_features.csv"))


def monthly():
    return pd.read_csv(os.path.join(C.BASE_DIR, "monthly_panel.csv"))


def daily():
    df = pd.read_csv(os.path.join(C.BASE_DIR, "daily_panel.csv"))
    df["Date_only"] = pd.to_datetime(df["Date_only"], errors="coerce")
    return df


def complaints():
    return pd.read_csv(os.path.join(C.BASE_DIR, "complaints_clean.csv"), low_memory=False)


def feeder_colors(short_names):
    return {s: PALETTE[i % len(PALETTE)] for i, s in enumerate(sorted(short_names))}


# ------------------------------------------------------------------
# Savers
# ------------------------------------------------------------------
def save_fig(fig, name):
    path = os.path.join(C.FIG_DIR, name)
    fig.savefig(path)
    plt.close(fig)
    print("  fig  ->", name)
    return path


def save_table(df, name, index=False):
    path = os.path.join(C.TBL_DIR, name)
    df.to_csv(path, index=index)
    print("  tbl  ->", name)
    return path


def annotate_points(ax, x, y, labels, dx=0, dy=0, fontsize=8):
    for xi, yi, li in zip(x, y, labels):
        ax.annotate(str(li), (xi, yi), textcoords="offset points",
                    xytext=(4 + dx, 4 + dy), fontsize=fontsize)
