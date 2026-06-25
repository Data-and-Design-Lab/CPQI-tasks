"""
Extra complaint + cross-sectional analysis.
Figures 1 - 20 ; Tables 1 - 17.

Reuses the base datasets to produce the cross-sectional story: CPQI time series,
feeder ranking, technical-vs-service clustering, complaint quadrants, the
Mawna vs Gazipur PBS-1 ("Kudda") comparison and the final utility decision matrix.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import common as Q

TECH = ["Stability_Percent", "Voltage_Compliance_pct", "PF_mean", "THDv_mean", "UAvg_mean", "IAvg_mean"]
WITH = TECH + ["Reliability_Percent", "Availability_Percent", "Customer_Experience_Percent",
               "Complaint_Rate_per_Month", "SAIFI", "SAIDI_min"]


def kmeans_best(Z, nmax):
    best_k, best_s = 2, -1
    rows = []
    for k in range(2, nmax):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
        s = silhouette_score(Z, km.labels_)
        rows.append({"K": k, "Inertia": km.inertia_, "Silhouette": s})
        if s > best_s:
            best_s, best_k = s, k
    return best_k, pd.DataFrame(rows)


def scatter_feeders(x, y, labels, colors, xlabel, ylabel, title, fname):
    fig, ax = plt.subplots(figsize=(7, 5.2))
    ax.scatter(x, y, s=150, c=[colors[s] for s in labels])
    Q.annotate_points(ax, x, y, labels)
    # fit line
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(d) > 2:
        sl, ic = np.polyfit(d["x"], d["y"], 1)
        r = np.corrcoef(d["x"], d["y"])[0, 1]
        xs = np.linspace(d["x"].min(), d["x"].max(), 50)
        ax.plot(xs, ic + sl * xs, "k--", lw=1)
        title = f"{title} (r={r:.2f})"
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title)
    Q.save_fig(fig, fname)


def main():
    f = Q.features().copy()
    colors = Q.feeder_colors(f["short"])
    daily = Q.daily()
    monthly = Q.monthly()

    # ============ Fig 1 CPQI time series with events ============
    dd = daily.groupby("Date_only").agg(CPQI=("CPQI_mean", "mean"),
                                        Outage=("Outage_events", "sum"),
                                        Sag=("Sag_events", "sum")).reset_index()
    dd = dd.sort_values("Date_only")
    dd["CPQI_30D"] = dd["CPQI"].rolling(30, min_periods=1).mean()
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(dd["Date_only"], dd["CPQI"], lw=0.7, alpha=0.4, label="Daily CPQI")
    ax.plot(dd["Date_only"], dd["CPQI_30D"], lw=2.2, color=Q.PALETTE[1], label="30-day trend")
    big = dd[dd["Outage"] >= dd["Outage"].quantile(0.97)]
    ax.scatter(big["Date_only"], big["CPQI"], s=20, color="red", marker="v", label="High-outage days")
    ax.set_ylabel("CPQI (%)"); ax.set_title("Fig. 1 CPQI Time Series with Major Events"); ax.legend()
    Q.save_fig(fig, "Fig_01_CPQI_TimeSeries.png")

    # ============ Fig 2 feeder CPQI ranking ============
    fr = f.sort_values("Composite_Indicator_Percent", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(fr["short"], fr["Composite_Indicator_Percent"], color=[colors[s] for s in fr["short"]])
    ax.set_ylabel("CPQI (%)"); ax.set_title("Fig. 2 Feeder CPQI Ranking"); ax.tick_params(axis="x", rotation=30)
    Q.save_fig(fig, "Fig_02_Feeder_CPQI_Ranking.png")

    # ============ Clustering: technical vs with-complaints ============
    fi = f.set_index("short")
    n = len(fi)
    results = {}
    for tag, feats, fid in [("technical", TECH, "without"), ("service", WITH, "with")]:
        X = fi[feats]
        Z = StandardScaler().fit_transform(X)
        bk, sel = kmeans_best(Z, n)
        km = KMeans(n_clusters=bk, n_init=10, random_state=42).fit(Z)
        pca = PCA(n_components=2).fit(Z)
        pcs = pca.transform(Z)
        results[tag] = dict(labels=km.labels_, pcs=pcs, evr=pca.explained_variance_ratio_,
                            sel=sel, bk=bk, pca=pca, feats=feats, Z=Z)
        fi[f"Cluster_{fid}"] = km.labels_

    # Fig 3 PCA without complaints
    for tag, fid, fig_no, title in [("technical", "without", "Fig_03", "Fig. 3 PCA Clustering Without Complaints"),
                                    ("service", "with", "Fig_04", "Fig. 4 PCA Clustering With Complaints")]:
        r = results[tag]
        fig, ax = plt.subplots(figsize=(7, 5.2))
        for c in sorted(set(r["labels"])):
            m = r["labels"] == c
            ax.scatter(r["pcs"][m, 0], r["pcs"][m, 1], s=150, label=f"Cluster {c}",
                       color=Q.PALETTE[c % len(Q.PALETTE)])
        Q.annotate_points(ax, r["pcs"][:, 0], r["pcs"][:, 1], fi.index)
        ax.set_xlabel(f"PC1 ({r['evr'][0]*100:.1f}%)"); ax.set_ylabel(f"PC2 ({r['evr'][1]*100:.1f}%)")
        ax.set_title(title); ax.legend()
        Q.save_fig(fig, f"{fig_no}_PCA_{fid}_complaints.png")

    # Fig 5 t-SNE (with-complaints features)
    Zs = results["service"]["Z"]
    ts = TSNE(n_components=2, perplexity=2, random_state=42, init="pca").fit_transform(Zs)
    fig, ax = plt.subplots(figsize=(7, 5.2))
    for c in sorted(set(results["service"]["labels"])):
        m = results["service"]["labels"] == c
        ax.scatter(ts[m, 0], ts[m, 1], s=150, label=f"Cluster {c}", color=Q.PALETTE[c % len(Q.PALETTE)])
    Q.annotate_points(ax, ts[:, 0], ts[:, 1], fi.index)
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
    ax.set_title("Fig. 5 t-SNE Cluster Visualization"); ax.legend()
    Q.save_fig(fig, "Fig_05_tSNE.png")

    # ============ Cross-sectional scatter figures 6-10 ============
    scatter_feeders(f["Voltage_Compliance_pct"], f["Complaint_Rate_per_Month"], f["short"], colors,
                    "Voltage Compliance (%)", "Complaints / month",
                    "Fig. 6 Voltage Compliance vs Complaint Rate", "Fig_06_VoltComp_vs_Complaint.png")
    scatter_feeders(f["Composite_Indicator_Percent"], f["Complaint_Rate_per_Month"], f["short"], colors,
                    "CPQI (%)", "Complaints / month",
                    "Fig. 7 CPQI vs Complaint Rate", "Fig_07_CPQI_vs_Complaint.png")
    scatter_feeders(f["Composite_Indicator_Percent"], f["SAIFI"], f["short"], colors,
                    "CPQI (%)", "SAIFI", "Fig. 8 CPQI vs SAIFI", "Fig_08_CPQI_vs_SAIFI.png")
    scatter_feeders(f["Composite_Indicator_Percent"], f["SAIDI_min"], f["short"], colors,
                    "CPQI (%)", "SAIDI (min)", "Fig. 9 CPQI vs SAIDI", "Fig_09_CPQI_vs_SAIDI.png")
    scatter_feeders(f["Composite_Indicator_Percent"], f["Voltage_Compliance_pct"], f["short"], colors,
                    "CPQI (%)", "Voltage Compliance (%)", "Fig. 10 CPQI vs Voltage Compliance",
                    "Fig_10_CPQI_vs_VoltComp.png")

    # ============ Fig 11 complaint quadrant ============
    cpqi_med = f["Composite_Indicator_Percent"].median()
    comp_med = f["Complaint_Rate_per_Month"].median()
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.axvline(cpqi_med, color="gray", ls="--"); ax.axhline(comp_med, color="gray", ls="--")
    ax.scatter(f["Composite_Indicator_Percent"], f["Complaint_Rate_per_Month"], s=170,
               c=[colors[s] for s in f["short"]])
    Q.annotate_points(ax, f["Composite_Indicator_Percent"], f["Complaint_Rate_per_Month"], f["short"])
    ax.set_xlabel("CPQI (%)"); ax.set_ylabel("Complaints / month")
    ax.set_title("Fig. 11 PQ Complaint Quadrant Analysis")
    Q.save_fig(fig, "Fig_11_Complaint_Quadrant.png")

    # ============ Mawna vs Gazipur PBS-1 (Kudda) ============
    focus = C.FEEDERS[C.COMPARE_FOCUS]["short"]
    zone_feeders = [C.FEEDERS[k]["short"] for k, v in C.FEEDERS.items() if v["pbs"] == C.COMPARE_ZONE]
    mawna = fi.loc[focus]
    kudda = fi.loc[zone_feeders].mean(numeric_only=True)

    tech_metrics = ["Stability_Percent", "Voltage_Compliance_pct", "PF_mean", "THDv_mean"]
    with_metrics = tech_metrics + ["Composite_Indicator_Percent", "Reliability_Percent",
                                   "Availability_Percent", "Customer_Experience_Percent",
                                   "Complaint_Rate_per_Month"]

    def grouped_bar(metrics, title, fname):
        x = np.arange(len(metrics)); w = 0.38
        fig, ax = plt.subplots(figsize=(11, 4.8))
        ax.bar(x - w/2, [mawna[mt] for mt in metrics], w, label=f"Mawna ({focus})", color=Q.PALETTE[1])
        ax.bar(x + w/2, [kudda[mt] for mt in metrics], w, label="Gazipur PBS-1 (Kudda zone)", color=Q.PALETTE[0])
        ax.set_xticks(x); ax.set_xticklabels(metrics, rotation=25, ha="right")
        ax.set_title(title); ax.legend()
        Q.save_fig(fig, fname)

    grouped_bar(tech_metrics, "Fig. 12 Mawna vs Kudda: Without Complaint Clustering", "Fig_12_Mawna_vs_Kudda_technical.png")
    grouped_bar(with_metrics, "Fig. 13 Mawna vs Kudda: With Complaint Clustering", "Fig_13_Mawna_vs_Kudda_with.png")

    # ============ Cluster boxplots / centroid / radar (with-complaints clustering) ============
    fid = "with"
    fi_reset = fi.reset_index()
    clusters = sorted(fi[f"Cluster_{fid}"].unique())

    for col, ylab, title, fname in [
            ("Composite_Indicator_Percent", "CPQI (%)", "Fig. 14 Cluster-wise CPQI", "Fig_14_Cluster_CPQI_Box.png"),
            ("Complaint_Rate_per_Month", "Complaints / month", "Fig. 15 Cluster-wise Complaint Rate", "Fig_15_Cluster_Complaint_Box.png")]:
        fig, ax = plt.subplots(figsize=(6, 4))
        data = [fi.loc[fi[f"Cluster_{fid}"] == c, col].values for c in clusters]
        ax.boxplot(data, labels=[f"C{c}" for c in clusters])
        for i, c in enumerate(clusters):
            yv = fi.loc[fi[f"Cluster_{fid}"] == c, col].values
            ax.scatter(np.full_like(yv, i + 1, dtype=float), yv, color=Q.PALETTE[c % len(Q.PALETTE)], zorder=3)
        ax.set_ylabel(ylab); ax.set_title(title)
        Q.save_fig(fig, fname)

    cent_feats = ["Composite_Indicator_Percent", "Reliability_Percent", "Availability_Percent",
                  "Customer_Experience_Percent", "Stability_Percent", "Voltage_Compliance_pct",
                  "Complaint_Rate_per_Month"]
    centroid = fi.groupby(f"Cluster_{fid}")[cent_feats].mean()
    centroid_z = (centroid - fi[cent_feats].mean()) / fi[cent_feats].std()
    fig, ax = plt.subplots(figsize=(9, 0.8 * len(clusters) + 2))
    im = ax.imshow(centroid_z.values, aspect="auto", cmap="coolwarm", vmin=-2, vmax=2)
    ax.set_xticks(range(len(cent_feats))); ax.set_xticklabels(cent_feats, rotation=30, ha="right")
    ax.set_yticks(range(len(clusters))); ax.set_yticklabels([f"C{c}" for c in clusters])
    for i in range(len(clusters)):
        for j in range(len(cent_feats)):
            ax.text(j, i, f"{centroid_z.values[i, j]:.1f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Fig. 16 Cluster Centroid Heatmap")
    Q.save_fig(fig, "Fig_16_Centroid_Heatmap.png")

    radar_feats = ["Composite_Indicator_Percent", "Reliability_Percent", "Availability_Percent",
                   "Customer_Experience_Percent", "Stability_Percent", "Voltage_Compliance_pct"]
    cr = fi.groupby(f"Cluster_{fid}")[radar_feats].mean()
    ang = np.linspace(0, 2 * np.pi, len(radar_feats), endpoint=False).tolist(); ang += ang[:1]
    fig, ax = plt.subplots(figsize=(6.5, 6.5), subplot_kw=dict(polar=True))
    for c in cr.index:
        vals = cr.loc[c].tolist(); vals += vals[:1]
        ax.plot(ang, vals, marker="o", label=f"Cluster {c}", color=Q.PALETTE[c % len(Q.PALETTE)])
        ax.fill(ang, vals, alpha=0.1, color=Q.PALETTE[c % len(Q.PALETTE)])
    ax.set_xticks(ang[:-1]); ax.set_xticklabels(radar_feats, fontsize=7)
    ax.set_title("Fig. 17 Cluster Profile Radar Chart"); ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    Q.save_fig(fig, "Fig_17_Radar.png")

    # ============ Fig 18 complaint rate ranking ============
    cr2 = f.sort_values("Complaint_Rate_per_Month", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(cr2["short"], cr2["Complaint_Rate_per_Month"], color=[colors[s] for s in cr2["short"]])
    ax.set_ylabel("Complaints / month"); ax.set_title("Fig. 18 Complaint Rate by Feeder")
    ax.tick_params(axis="x", rotation=30)
    Q.save_fig(fig, "Fig_18_Complaint_Rate_Ranking.png")

    # ============ Fig 19 complaint category by cluster ============
    comp = Q.complaints()
    comp = comp[comp["Feeder Name"].isin(f["Feeder Name"].unique())]
    cl_map = fi.reset_index()[["Feeder Name", f"Cluster_{fid}"]] if "Feeder Name" in fi.reset_index().columns else None
    comp = comp.merge(f[["Feeder Name", "short"]], on="Feeder Name", how="left")
    comp = comp.merge(fi.reset_index()[["short", f"Cluster_{fid}"]], on="short", how="left")
    catcol = "Fault Category" if "Fault Category" in comp.columns else "Fault Type"
    ct = comp.groupby([f"Cluster_{fid}", catcol]).size().unstack(fill_value=0)
    ctp = ct.div(ct.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(9, 5)); bottom = np.zeros(len(ctp))
    for i, col in enumerate(ctp.columns):
        ax.bar(ctp.index.astype(str), ctp[col], bottom=bottom, label=col, color=plt.cm.tab20(i / max(len(ctp.columns), 1)))
        bottom += ctp[col].values
    ax.set_xlabel("Cluster"); ax.set_ylabel("Share (%)"); ax.set_title("Fig. 19 Complaint Category by Cluster")
    ax.legend(fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
    Q.save_fig(fig, "Fig_19_Category_by_Cluster.png")

    # ============ Fig 20 final utility decision matrix ============
    fig, ax = plt.subplots(figsize=(9, 0.6 * n + 1.5)); ax.axis("off")
    dec = f.sort_values("Composite_Indicator_Percent").copy()
    def action(r):
        if r["Composite_Indicator_Percent"] < cpqi_med and r["Complaint_Rate_per_Month"] >= comp_med:
            return "Immediate technical action"
        if r["Composite_Indicator_Percent"] >= cpqi_med and r["Complaint_Rate_per_Month"] >= comp_med:
            return "Investigate non-PQ causes"
        if r["Composite_Indicator_Percent"] >= cpqi_med:
            return "Benchmark / maintain"
        return "Preventive maintenance"
    dec["Action"] = dec.apply(action, axis=1)
    tb = dec[["short", "Composite_Indicator_Percent", "Complaint_Rate_per_Month", "Action"]].round(1)
    t = ax.table(cellText=tb.values, colLabels=["Feeder", "CPQI %", "Complaints/mo", "Utility Action"],
                 loc="center", cellLoc="center")
    t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 1.7)
    ax.set_title("Fig. 20 Final Utility Decision Matrix", pad=20)
    Q.save_fig(fig, "Fig_20_Decision_Matrix.png")

    # ================= TABLES 1-17 =================
    cpqi = f["Composite_Indicator_Percent"]
    Q.save_table(pd.DataFrame({"Statistic": ["Mean", "Median", "SD", "CV(%)", "Min", "Max"],
                               "CPQI": [cpqi.mean(), cpqi.median(), cpqi.std(),
                                        cpqi.std() / cpqi.mean() * 100, cpqi.min(), cpqi.max()]}).round(2),
                 "Table_01_CPQI_Summary_Statistics.csv")
    Q.save_table(pd.concat([fr.head(2).assign(Rank="Top"), fr.tail(2).assign(Rank="Bottom")])
                 [["Rank", "short", "Composite_Indicator_Percent", "Complaint_Rate_per_Month"]].round(2),
                 "Table_02_Top_Bottom_Feeders.csv")
    Q.save_table(fi[TECH].round(3).reset_index(), "Table_03_Feature_Without_Complaints.csv")
    Q.save_table(fi[WITH].round(3).reset_index(), "Table_04_Feature_With_Complaints.csv")
    Q.save_table(results["service"]["sel"].round(4), "Table_05_KMeans_Selection.csv")
    Q.save_table(pd.DataFrame({"PC": ["PC1", "PC2"],
                               "Explained_Variance_Ratio": results["service"]["evr"],
                               "Cumulative": np.cumsum(results["service"]["evr"])}).round(4),
                 "Table_06_PCA_Explained_Variance.csv")
    load = pd.DataFrame(results["service"]["pca"].components_.T, index=WITH, columns=["PC1", "PC2"])
    Q.save_table(load.round(4).reset_index().rename(columns={"index": "Feature"}), "Table_07_PCA_Loadings.csv")
    Q.save_table(fi.reset_index()[["short", "Feeder Name", "Cluster_without"]], "Table_08_Cluster_Without_Complaints.csv")
    Q.save_table(fi.reset_index()[["short", "Feeder Name", "Cluster_with"]], "Table_09_Cluster_With_Complaints.csv")
    char_feats = ["Composite_Indicator_Percent", "UAvg_mean", "PF_mean", "SAIFI", "SAIDI_min", "Complaint_Rate_per_Month"]
    Q.save_table(fi.groupby("Cluster_with")[char_feats].mean().round(2).reset_index(), "Table_10_Cluster_Characteristics.csv")
    rng = fi.groupby("Cluster_with")[char_feats].agg(["min", "max"])
    rng.columns = [f"{a}_{b}" for a, b in rng.columns]
    Q.save_table(rng.round(2).reset_index(), "Table_11_Cluster_Range.csv")
    Q.save_table(pd.DataFrame({"Metric": tech_metrics, "Mawna": [mawna[mt] for mt in tech_metrics],
                               "Kudda_zone": [kudda[mt] for mt in tech_metrics]}).round(3),
                 "Table_12_Mawna_vs_Kudda_Without.csv")
    Q.save_table(pd.DataFrame({"Metric": with_metrics, "Mawna": [mawna[mt] for mt in with_metrics],
                               "Kudda_zone": [kudda[mt] for mt in with_metrics]}).round(3),
                 "Table_13_Mawna_vs_Kudda_With.csv")
    f["Quadrant"] = np.where((f["Composite_Indicator_Percent"] >= cpqi_med) & (f["Complaint_Rate_per_Month"] >= comp_med), "C1",
                    np.where((f["Composite_Indicator_Percent"] < cpqi_med) & (f["Complaint_Rate_per_Month"] >= comp_med), "C2",
                    np.where((f["Composite_Indicator_Percent"] >= cpqi_med) & (f["Complaint_Rate_per_Month"] < comp_med), "C3", "C4")))
    Q.save_table(f[["short", "Feeder Name", "Composite_Indicator_Percent", "Complaint_Rate_per_Month", "Quadrant"]].round(2),
                 "Table_14_Complaint_Quadrant.csv")

    cols = ["Composite_Indicator_Percent", "Voltage_Compliance_pct", "SAIFI", "SAIDI_min",
            "PF_mean", "THDv_mean", "Complaint_Rate_per_Month"]
    corr = f[cols].corr()["Complaint_Rate_per_Month"].drop("Complaint_Rate_per_Month")
    Q.save_table(corr.round(3).reset_index().rename(columns={"index": "Metric", "Complaint_Rate_per_Month": "Corr_with_ComplaintRate"}),
                 "Table_15_Correlation_Validation.csv")
    Q.save_table(corr.abs().sort_values(ascending=False).round(3).reset_index().rename(
        columns={"index": "Driver", "Complaint_Rate_per_Month": "Abs_Correlation"}),
        "Table_16_Complaint_Driver_Ranking.csv")
    Q.save_table(dec[["short", "Feeder Name", "pbs", "Composite_Indicator_Percent",
                      "Complaint_Rate_per_Month", "Action"]].round(2), "Table_17_Final_Utility_Action.csv")

    print("\nCross-sectional section done.")


if __name__ == "__main__":
    main()
