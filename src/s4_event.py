"""
Section D - Event study.
Figures 10.C.31 - 10.C.35 ; Tables 10.C.17 - 10.C.19.

Measures how daily complaints respond in a +/-window around operational
events (voltage violation / sag, outage, PF collapse) detected from the logger.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as Q

WINDOW = 3  # days before / after


def event_days(d, col, mode):
    """Return set of (feeder, date) event days."""
    days = []
    for f, g in d.groupby("Feeder Name"):
        g = g.sort_values("Date_only")
        if mode == "any":
            mask = g[col] >= 1
        else:  # percentile
            thr = g[g[col] > 0][col].quantile(0.90) if (g[col] > 0).any() else np.inf
            mask = (g[col] >= thr) & (g[col] > 0)
        for dt in g.loc[mask, "Date_only"]:
            days.append((f, dt))
    return days


def complaint_profile(d, events):
    """Mean complaints by relative day across all events."""
    idx = {(f, dt): comp for f, dt, comp in
           zip(d["Feeder Name"], d["Date_only"], d["Complaints"])}
    rel = {r: [] for r in range(-WINDOW, WINDOW + 1)}
    for f, dt in events:
        for r in range(-WINDOW, WINDOW + 1):
            val = idx.get((f, dt + pd.Timedelta(days=r)))
            if val is not None:
                rel[r].append(val)
    return {r: (np.mean(v) if v else np.nan) for r, v in rel.items()}


def plot_profile(prof, title, fname):
    xs = sorted(prof.keys())
    ys = [prof[x] for x in xs]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.axvspan(-0.4, 0.4, color="orange", alpha=0.2, label="event day")
    ax.plot(xs, ys, marker="o", color=Q.PALETTE[1])
    ax.set_xlabel("Days relative to event"); ax.set_ylabel("Mean complaints")
    ax.set_title(title); ax.legend()
    Q.save_fig(fig, fname)


def main():
    d = Q.daily()

    defs = [
        ("Outage", "Outage_events", "any", "Fig. 10.C.32 Complaint Response Around Outage", "Fig_10C32_Event_Outage.png"),
        ("Voltage Violation", "Sag_events", "pct", "Fig. 10.C.31 Complaint Response Around Voltage Violation", "Fig_10C31_Event_VoltageViolation.png"),
        ("PF Collapse", "LowPF_events", "pct", "Fig. 10.C.33 Complaint Response Around PF Collapse", "Fig_10C33_Event_PFCollapse.png"),
    ]

    summary, increase, profiles = [], [], {}
    defn_rows = [
        {"Event": "Outage", "Definition": "Day with >=1 logger interval at V < 10% of nominal (63.5 V)"},
        {"Event": "Voltage Violation", "Definition": "Day with sag intervals (Vmin < -10% band) above feeder 90th pct"},
        {"Event": "PF Collapse", "Definition": "Day with PF<0.85 intervals above feeder 90th pct"},
    ]
    Q.save_table(pd.DataFrame(defn_rows), "Table_10C17_Event_Definition.csv")

    for name, col, mode, title, fname in defs:
        evs = event_days(d, col, mode)
        prof = complaint_profile(d, evs)
        profiles[name] = prof
        plot_profile(prof, title, fname)

        before = np.nanmean([prof[r] for r in range(-WINDOW, 0)])
        during = prof[0]
        after = np.nanmean([prof[r] for r in range(1, WINDOW + 1)])
        summary.append({"Event": name, "N_events": len(evs),
                        "Before": before, "During": during, "After": after})
        inc = (during - before) / before * 100 if before and not np.isnan(before) else np.nan
        increase.append({"Event": name, "Complaint_Increase_During_vs_Before_%": inc})

    sumdf = pd.DataFrame(summary)
    Q.save_table(sumdf.round(3), "Table_10C18_Event_Study_Summary.csv")
    Q.save_table(pd.DataFrame(increase).round(2), "Table_10C19_Complaint_Increase_Percentage.csv")

    # ---- Fig 10.C.34 event-based complaint increase bar ----
    incdf = pd.DataFrame(increase)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(incdf["Event"], incdf["Complaint_Increase_During_vs_Before_%"],
           color=Q.PALETTE[:len(incdf)])
    ax.set_ylabel("Complaint increase (%)")
    ax.set_title("Fig. 10.C.34 Event-Based Complaint Increase")
    ax.axhline(0, color="k", lw=0.6)
    Q.save_fig(fig, "Fig_10C34_Event_Increase_Bar.png")

    # ---- Fig 10.C.35 event window heatmap ----
    rels = list(range(-WINDOW, WINDOW + 1))
    mat = np.array([[profiles[name][r] for r in rels] for name, *_ in defs])
    fig, ax = plt.subplots(figsize=(8, 3.5))
    im = ax.imshow(mat, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(rels))); ax.set_xticklabels(rels)
    ax.set_yticks(range(len(defs))); ax.set_yticklabels([n for n, *_ in defs])
    for i in range(len(defs)):
        for j in range(len(rels)):
            ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_xlabel("Days relative to event")
    ax.set_title("Fig. 10.C.35 Event Window Heatmap (mean complaints)")
    Q.save_fig(fig, "Fig_10C35_Event_Window_Heatmap.png")

    print("\nEvent study section done.")
    print(sumdf.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
