"""
Section E - Complaint hotspots.
Figures 10.C.36 - 10.C.40 ; Tables 10.C.20 - 10.C.22.

Classifies feeders into the C1-C4 complaint/PQ quadrants and validates that
CPQI identifies feeders with real customer impact.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import common as Q


def quadrant(cpqi, comp, cpqi_med, comp_med):
    good = cpqi >= cpqi_med
    high = comp >= comp_med
    if high and good:
        return "C1: High complaint, Good PQ", "Investigate non-PQ causes"
    if high and not good:
        return "C2: High complaint, Poor PQ", "Immediate action needed"
    if not high and good:
        return "C3: Low complaint, Good PQ", "Benchmark feeder"
    return "C4: Low complaint, Poor PQ", "Preventive maintenance"


def main():
    f = Q.features()
    clusters = pd.read_csv(os.path.join(C.BASE_DIR, "feeder_clusters.csv"))
    f = f.merge(clusters[["Feeder Name", "Cluster"]], on="Feeder Name", how="left")
    colors = Q.feeder_colors(f["short"])

    cpqi_med = f["Composite_Indicator_Percent"].median()
    comp_med = f["Complaint_Rate_per_Month"].median()

    f[["Quadrant", "Action"]] = f.apply(
        lambda r: pd.Series(quadrant(r["Composite_Indicator_Percent"],
                                     r["Complaint_Rate_per_Month"], cpqi_med, comp_med)), axis=1)

    # ---- Fig 10.C.36 complaint vs CPQI scatter ----
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.scatter(f["Composite_Indicator_Percent"], f["Complaint_Rate_per_Month"],
               s=160, c=[colors[s] for s in f["short"]])
    Q.annotate_points(ax, f["Composite_Indicator_Percent"], f["Complaint_Rate_per_Month"], f["short"])
    ax.set_xlabel("CPQI (%)"); ax.set_ylabel("Complaints / month")
    ax.set_title("Fig. 10.C.36 Complaint vs CPQI")
    Q.save_fig(fig, "Fig_10C36_Complaint_vs_CPQI.png")

    # ---- Fig 10.C.37 hotspot quadrant matrix ----
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.axvline(cpqi_med, color="gray", ls="--"); ax.axhline(comp_med, color="gray", ls="--")
    ax.scatter(f["Composite_Indicator_Percent"], f["Complaint_Rate_per_Month"],
               s=170, c=[colors[s] for s in f["short"]])
    Q.annotate_points(ax, f["Composite_Indicator_Percent"], f["Complaint_Rate_per_Month"], f["short"])
    xmin, xmax = ax.get_xlim(); ymin, ymax = ax.get_ylim()
    ax.text(xmax, ymax, "C1\nGood PQ / High complaint", ha="right", va="top", fontsize=8, color="#b45309")
    ax.text(xmin, ymax, "C2\nPoor PQ / High complaint", ha="left", va="top", fontsize=8, color="#b91c1c")
    ax.text(xmax, ymin, "C3\nGood PQ / Low complaint", ha="right", va="bottom", fontsize=8, color="#15803d")
    ax.text(xmin, ymin, "C4\nPoor PQ / Low complaint", ha="left", va="bottom", fontsize=8, color="#6d28d9")
    ax.set_xlabel("CPQI (%)"); ax.set_ylabel("Complaints / month")
    ax.set_title("Fig. 10.C.37 Complaint Hotspot Matrix")
    Q.save_fig(fig, "Fig_10C37_Hotspot_Matrix.png")

    # ---- Fig 10.C.38 hotspot ranking ----
    # priority score: high complaints + low CPQI
    f["Hotspot_Score"] = f["Complaint_Rate_per_Month"].rank(ascending=True) + \
        (100 - f["Composite_Indicator_Percent"]).rank(ascending=True)
    fr = f.sort_values("Hotspot_Score", ascending=False)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.barh(fr["short"][::-1], fr["Hotspot_Score"][::-1], color=[colors[s] for s in fr["short"][::-1]])
    ax.set_xlabel("Hotspot priority score")
    ax.set_title("Fig. 10.C.38 Feeder Complaint Hotspot Ranking")
    Q.save_fig(fig, "Fig_10C38_Hotspot_Ranking.png")

    # ---- Fig 10.C.39 technical-only PQ (stability) vs complaint count ----
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(f["Stability_Percent"], f["Total_Complaints"], s=160, c=[colors[s] for s in f["short"]])
    Q.annotate_points(ax, f["Stability_Percent"], f["Total_Complaints"], f["short"])
    ax.set_xlabel("Technical PQ (Stability %, complaint-free)"); ax.set_ylabel("Total complaints")
    ax.set_title("Fig. 10.C.39 CPQI Without Complaint vs Complaint Count")
    Q.save_fig(fig, "Fig_10C39_TechnicalPQ_vs_Complaints.png")

    # ---- Fig 10.C.40 complaint category by cluster ----
    c = Q.complaints()
    c = c[c["Feeder Name"].isin(f["Feeder Name"].unique())].merge(
        clusters[["Feeder Name", "Cluster"]], on="Feeder Name", how="left")
    catcol = "Fault Category" if "Fault Category" in c.columns else "Fault Type"
    ct = c.groupby(["Cluster", catcol]).size().unstack(fill_value=0)
    ctpct = ct.div(ct.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(9, 5))
    bottom = np.zeros(len(ctpct))
    for i, col in enumerate(ctpct.columns):
        ax.bar(ctpct.index.astype(str), ctpct[col], bottom=bottom, label=col,
               color=plt.cm.tab20(i / max(len(ctpct.columns), 1)))
        bottom += ctpct[col].values
    ax.set_ylabel("Share of complaints (%)"); ax.set_xlabel("Cluster")
    ax.set_title("Fig. 10.C.40 Complaint Category Distribution by Cluster")
    ax.legend(fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
    Q.save_fig(fig, "Fig_10C40_Category_by_Cluster.png")

    # ---- Tables ----
    Q.save_table(f[["short", "Feeder Name", "pbs", "Composite_Indicator_Percent",
                    "Complaint_Rate_per_Month", "Quadrant", "Action"]].round(2),
                 "Table_10C20_Hotspot_Classification.csv")

    # exceptional cases: C1 (good PQ high complaint) or C4 (poor PQ low complaint)
    exc = f[f["Quadrant"].str.startswith(("C1", "C4"))]
    Q.save_table(exc[["short", "Feeder Name", "Composite_Indicator_Percent",
                      "Complaint_Rate_per_Month", "Quadrant", "Action"]].round(2),
                 "Table_10C21_Exceptional_Feeders.csv")

    # final validation evidence
    corr = np.corrcoef(f["Composite_Indicator_Percent"], f["Complaint_Rate_per_Month"])[0, 1]
    evidence = pd.DataFrame([
        {"Evidence": "CPQI vs Complaint Rate correlation", "Value": round(corr, 3),
         "Interpretation": "Negative => lower CPQI feeders draw more complaints"},
        {"Evidence": "Worst CPQI feeder", "Value": f.loc[f['Composite_Indicator_Percent'].idxmin(), 'short'],
         "Interpretation": "Highest-priority technical feeder"},
        {"Evidence": "Highest complaint feeder", "Value": f.loc[f['Complaint_Rate_per_Month'].idxmax(), 'short'],
         "Interpretation": "Highest customer impact"},
        {"Evidence": "Benchmark (C3) feeders", "Value": ", ".join(f.loc[f['Quadrant'].str.startswith('C3'), 'short']) or "None",
         "Interpretation": "Use as best-practice"},
    ])
    Q.save_table(evidence, "Table_10C22_Final_Validation_Evidence.csv")

    print("\nHotspot section done. CPQI vs complaint-rate corr =", round(corr, 3))
    print(f[["short", "Quadrant"]].to_string(index=False))


if __name__ == "__main__":
    main()
