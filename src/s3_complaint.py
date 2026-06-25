"""
Section C - Complaint dataset validation.
Figures 10.C.22 - 10.C.30 ; Tables 10.C.13 - 10.C.16.

Tests whether monthly complaint counts move with the power-quality metrics
(CPQI, voltage, voltage-compliance, SAIFI, SAIDI, PF, THDv).
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as Q


def monthly_reliability(c):
    """Monthly SAIFI/SAIDI per feeder derived from complaints."""
    c = c.copy()
    c["Month"] = pd.to_datetime(c["complaint_dt"], errors="coerce").dt.to_period("M").astype(str)
    out = []
    for (f, mo), g in c.groupby(["Feeder Name", "Month"]):
        mc = g["Affected Consumers"].max() or 1
        saifi = g["Affected Consumers"].sum() / mc
        saidi = (g["Interruption Duration (min)"] * g["Affected Consumers"]).sum() / mc
        out.append({"Feeder Name": f, "Month": mo, "SAIFI_m": saifi, "SAIDI_m": saidi})
    return pd.DataFrame(out)


def scatter_with_fit(x, y, xlabel, title, fname, color="#2563eb"):
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(d["x"], d["y"], s=20, alpha=0.6, color=color)
    if len(d) > 2:
        sl, ic, r, p, se = stats.linregress(d["x"], d["y"])
        xs = np.linspace(d["x"].min(), d["x"].max(), 50)
        ax.plot(xs, ic + sl * xs, color="k", lw=1.3)
        ax.set_title(f"{title}\nr={r:.2f}, p={p:.1e}")
    else:
        ax.set_title(title)
    ax.set_xlabel(xlabel); ax.set_ylabel("Monthly Complaints")
    Q.save_fig(fig, fname)


def main():
    m = Q.monthly()
    c = Q.complaints()
    mr = monthly_reliability(c[c["Feeder Name"].isin(m["Feeder Name"].unique())])
    m = m.merge(mr, on=["Feeder Name", "Month"], how="left")

    y = m["Complaints"]

    specs = [
        ("CPQI_mean", "CPQI (%)", "Fig. 10.C.22 Monthly Complaints vs CPQI", "Fig_10C22_Complaints_vs_CPQI.png"),
        ("UAvg_mean", "Mean Voltage (V)", "Fig. 10.C.23 Monthly Complaints vs UAvg", "Fig_10C23_Complaints_vs_UAvg.png"),
        ("Voltage_Compliance_pct", "Voltage Compliance (%)", "Fig. 10.C.24 Complaints vs Voltage Compliance", "Fig_10C24_Complaints_vs_VoltComp.png"),
        ("SAIFI_m", "Monthly SAIFI", "Fig. 10.C.25 Monthly Complaints vs SAIFI", "Fig_10C25_Complaints_vs_SAIFI.png"),
        ("SAIDI_m", "Monthly SAIDI (min)", "Fig. 10.C.26 Monthly Complaints vs SAIDI", "Fig_10C26_Complaints_vs_SAIDI.png"),
        ("PF_mean", "Power Factor", "Fig. 10.C.27 Monthly Complaints vs PF", "Fig_10C27_Complaints_vs_PF.png"),
        ("THDv_mean", "Voltage THD (%)", "Fig. 10.C.28 Monthly Complaints vs THDv", "Fig_10C28_Complaints_vs_THDv.png"),
    ]
    for col, xlabel, title, fname in specs:
        scatter_with_fit(m[col], y, xlabel, title, fname)

    # ---- Table 10.C.13 monthly validation panel ----
    Q.save_table(m[["Feeder Name", "Month", "Complaints", "CPQI_mean", "UAvg_mean",
                    "Voltage_Compliance_pct", "SAIFI_m", "SAIDI_m", "PF_mean", "THDv_mean",
                    "Outage_events", "Sag_events"]].round(3),
                 "Table_10C13_Monthly_Complaint_Validation.csv")

    # ---- Correlation table + Fig 10.C.29 heatmap ----
    corr_cols = ["Complaints", "CPQI_mean", "UAvg_mean", "Voltage_Compliance_pct",
                 "SAIFI_m", "SAIDI_m", "PF_mean", "THDv_mean", "Outage_events", "Sag_events"]
    corr = m[corr_cols].corr()
    Q.save_table(corr.round(3).reset_index(), "Table_10C14_Complaint_Correlation.csv")

    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr_cols))); ax.set_xticklabels(corr_cols, rotation=45, ha="right")
    ax.set_yticks(range(len(corr_cols))); ax.set_yticklabels(corr_cols)
    for i in range(len(corr_cols)):
        for j in range(len(corr_cols)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="w" if abs(corr.values[i, j]) > 0.5 else "k")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Fig. 10.C.29 Correlation Heatmap: Complaints & PQ Metrics")
    Q.save_fig(fig, "Fig_10C29_Correlation_Heatmap.png")

    # ---- Regression + feature importance ----
    feats = ["CPQI_mean", "UAvg_mean", "Voltage_Compliance_pct", "SAIFI_m", "SAIDI_m",
             "PF_mean", "THDv_mean", "Outage_events", "Sag_events"]
    reg = m[feats + ["Complaints"]].dropna()
    X, yv = reg[feats], reg["Complaints"]

    # OLS-style summary via per-feature linregress
    rows = []
    for f in feats:
        sl, ic, r, p, se = stats.linregress(reg[f], yv)
        rows.append({"Feature": f, "Slope": sl, "Correlation_r": r, "R2": r**2, "p_value": p})
    Q.save_table(pd.DataFrame(rows).round(4), "Table_10C15_Regression_Summary.csv")

    rf = RandomForestRegressor(n_estimators=300, random_state=42).fit(X, yv)
    imp = pd.DataFrame({"Feature": feats, "Importance": rf.feature_importances_}).sort_values(
        "Importance", ascending=False)
    Q.save_table(imp.round(4), "Table_10C16_Feature_Importance.csv")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(imp["Feature"][::-1], imp["Importance"][::-1], color=Q.PALETTE[2])
    ax.set_xlabel("Importance"); ax.set_title("Fig. 10.C.30 Complaint Prediction Feature Importance")
    Q.save_fig(fig, "Fig_10C30_Feature_Importance.png")

    print("\nComplaint validation section done.")


if __name__ == "__main__":
    main()
