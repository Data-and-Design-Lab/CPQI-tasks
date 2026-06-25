"""
Section B - Load / Voltage / PF / THD relationships.
Figures 10.C.16 - 10.C.21 ; Tables 10.C.11 - 10.C.12.

Uses the monthly feeder panel (28 months/feeder) to test how loading affects
voltage, power factor and harmonics, and ranks feeders by sensitivity.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as Q


def _regress(df, xcol, ycol):
    d = df[[xcol, ycol]].dropna()
    if len(d) < 3:
        return np.nan, np.nan, np.nan, np.nan
    sl, ic, r, p, se = stats.linregress(d[xcol], d[ycol])
    return sl, ic, r, p


def main():
    m = Q.monthly()
    feeders = sorted(m["Feeder Name"].unique())
    short = {f: c for f, c in zip(m["Feeder Name"], m["Feeder Name"])}
    from config import FEEDERS
    short = {f: FEEDERS[f]["short"] for f in feeders}
    colors = Q.feeder_colors([short[f] for f in feeders])

    LOAD = "ActivePower_mean"

    # ---- Fig 10.C.16 Load vs Voltage scatter ----
    fig, ax = plt.subplots(figsize=(7, 5))
    for f in feeders:
        d = m[m["Feeder Name"] == f]
        ax.scatter(d[LOAD], d["UAvg_mean"], s=22, color=colors[short[f]], label=short[f], alpha=0.7)
    ax.set_xlabel("Mean Active Power (W)"); ax.set_ylabel("Mean Voltage (V)")
    ax.set_title("Fig. 10.C.16 Load vs Voltage"); ax.legend(fontsize=7)
    Q.save_fig(fig, "Fig_10C16_Load_vs_Voltage.png")

    # ---- Fig 10.C.17 Load vs Voltage regression by feeder ----
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=False)
    volt_rows = []
    for ax, f in zip(axes.ravel(), feeders):
        d = m[m["Feeder Name"] == f].dropna(subset=[LOAD, "UAvg_mean"])
        ax.scatter(d[LOAD], d["UAvg_mean"], s=18, color=colors[short[f]])
        sl, ic, r, p = _regress(d, LOAD, "UAvg_mean")
        if not np.isnan(sl):
            xs = np.linspace(d[LOAD].min(), d[LOAD].max(), 50)
            ax.plot(xs, ic + sl * xs, color="k", lw=1.2)
        ax.set_title(f"{short[f]}\nslope={sl:.2e}, r={r:.2f}", fontsize=9)
        ax.set_xlabel("Active Power (W)"); ax.set_ylabel("Voltage (V)")
        volt_rows.append({"Feeder": short[f], "Slope_V_per_W": sl, "Correlation": r,
                          "p_value": p, "Sensitivity_abs": abs(sl)})
    fig.suptitle("Fig. 10.C.17 Load vs Voltage Regression by Feeder", fontweight="bold")
    fig.tight_layout()
    Q.save_fig(fig, "Fig_10C17_Load_vs_Voltage_byFeeder.png")
    volt = pd.DataFrame(volt_rows)
    Q.save_table(volt.round(6), "Table_10C11_Load_Voltage_Sensitivity.csv")

    # ---- Fig 10.C.18 Load vs PF scatter ----
    fig, ax = plt.subplots(figsize=(7, 5))
    pf_rows = []
    for f in feeders:
        d = m[m["Feeder Name"] == f].dropna(subset=[LOAD, "PF_mean"])
        ax.scatter(d[LOAD], d["PF_mean"], s=22, color=colors[short[f]], label=short[f], alpha=0.7)
        sl, ic, r, p = _regress(d, LOAD, "PF_mean")
        pf_rows.append({"Feeder": short[f], "Slope_PF_per_W": sl, "Correlation": r,
                        "p_value": p, "Sensitivity_abs": abs(sl)})
    ax.set_xlabel("Mean Active Power (W)"); ax.set_ylabel("Power Factor")
    ax.set_title("Fig. 10.C.18 Load vs PF"); ax.legend(fontsize=7)
    Q.save_fig(fig, "Fig_10C18_Load_vs_PF.png")
    pf = pd.DataFrame(pf_rows)
    Q.save_table(pf.round(8), "Table_10C12_Load_PF_Sensitivity.csv")

    # ---- Fig 10.C.19 Load vs THDv scatter ----
    fig, ax = plt.subplots(figsize=(7, 5))
    for f in feeders:
        d = m[m["Feeder Name"] == f].dropna(subset=[LOAD, "THDv_mean"])
        ax.scatter(d[LOAD], d["THDv_mean"], s=22, color=colors[short[f]], label=short[f], alpha=0.7)
    ax.set_xlabel("Mean Active Power (W)"); ax.set_ylabel("Voltage THD (%)")
    ax.set_title("Fig. 10.C.19 Load vs THDv"); ax.legend(fontsize=7)
    Q.save_fig(fig, "Fig_10C19_Load_vs_THDv.png")

    # ---- Fig 10.C.20 Voltage sensitivity ranking ----
    vr = volt.sort_values("Sensitivity_abs", ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(vr["Feeder"], vr["Sensitivity_abs"], color=[colors[s] for s in vr["Feeder"]])
    ax.set_ylabel("|dV/dLoad|"); ax.set_title("Fig. 10.C.20 Voltage Sensitivity Ranking")
    ax.tick_params(axis="x", rotation=30)
    Q.save_fig(fig, "Fig_10C20_Voltage_Sensitivity_Ranking.png")

    # ---- Fig 10.C.21 PF sensitivity ranking ----
    pr = pf.reindex(pf["Sensitivity_abs"].sort_values(ascending=False).index)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(pr["Feeder"], pr["Sensitivity_abs"], color=[colors[s] for s in pr["Feeder"]])
    ax.set_ylabel("|dPF/dLoad|"); ax.set_title("Fig. 10.C.21 PF Sensitivity Ranking")
    ax.tick_params(axis="x", rotation=30)
    Q.save_fig(fig, "Fig_10C21_PF_Sensitivity_Ranking.png")

    print("\nLoad-Voltage-PF section done.")


if __name__ == "__main__":
    main()
