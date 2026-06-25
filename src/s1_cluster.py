"""
Section A - Cluster Analysis.
Figures 10.C.1 - 10.C.15 ; Tables 10.C.1 - 10.C.10.

Clusters the six feeders on their technical + service feature matrix and
produces all selection, projection, centroid and profile figures/tables.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import common as Q

# Features used for clustering
FEATURES = ["Composite_Indicator_Percent", "Reliability_Percent", "Availability_Percent",
            "Customer_Experience_Percent", "Stability_Percent", "Voltage_Compliance_pct",
            "PF_mean", "THDv_mean", "SAIFI", "SAIDI_min", "Complaint_Rate_per_Month"]

NICE = {"Composite_Indicator_Percent": "CPQI", "Reliability_Percent": "Reliability",
        "Availability_Percent": "Availability", "Customer_Experience_Percent": "CustExp",
        "Stability_Percent": "Stability", "Voltage_Compliance_pct": "VoltComp",
        "PF_mean": "PF", "THDv_mean": "THDv", "SAIFI": "SAIFI", "SAIDI_min": "SAIDI",
        "Complaint_Rate_per_Month": "ComplaintRate"}


def main():
    feat = Q.features().set_index("short")
    X = feat[FEATURES].copy()
    Xn = X.rename(columns=NICE)
    n = len(X)

    # ---- Table 10.C.1 Feeder feature table ----
    Q.save_table(feat[["Feeder Name", "pbs"] + FEATURES].reset_index(),
                 "Table_10C1_Feeder_Feature_Table.csv")

    # ---- Table 10.C.2 Descriptive statistics ----
    desc = pd.DataFrame({
        "Mean": X.mean(), "SD": X.std(), "Min": X.min(), "Max": X.max(),
        "CV(%)": (X.std() / X.mean() * 100)
    }).round(3)
    Q.save_table(desc.reset_index().rename(columns={"index": "Feature"}),
                 "Table_10C2_Descriptive_Statistics.csv")

    # ---- Standardize ----
    scaler = StandardScaler()
    Z = pd.DataFrame(scaler.fit_transform(X), index=X.index, columns=X.columns)
    Zn = Z.rename(columns=NICE)
    Q.save_table(Z.rename(columns=NICE).round(3).reset_index(),
                 "Table_10C3_Standardized_Dataset.csv")

    # ---- Fig 10.C.1 raw feature matrix heatmap ----
    fig, ax = plt.subplots(figsize=(10, 4.5))
    im = ax.imshow(Xn.T, aspect="auto", cmap="viridis")
    ax.set_xticks(range(n)); ax.set_xticklabels(Xn.index, rotation=30, ha="right")
    ax.set_yticks(range(len(FEATURES))); ax.set_yticklabels(Xn.columns)
    for i in range(len(FEATURES)):
        for j in range(n):
            ax.text(j, i, f"{Xn.T.iloc[i, j]:.0f}", ha="center", va="center", color="w", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Fig. 10.C.1 Feeder Feature Matrix Heatmap")
    Q.save_fig(fig, "Fig_10C1_Feature_Matrix_Heatmap.png")

    # ---- Fig 10.C.2 standardized heatmap ----
    fig, ax = plt.subplots(figsize=(10, 4.5))
    im = ax.imshow(Zn.T, aspect="auto", cmap="coolwarm", vmin=-2, vmax=2)
    ax.set_xticks(range(n)); ax.set_xticklabels(Zn.index, rotation=30, ha="right")
    ax.set_yticks(range(len(FEATURES))); ax.set_yticklabels(Zn.columns)
    for i in range(len(FEATURES)):
        for j in range(n):
            ax.text(j, i, f"{Zn.T.iloc[i, j]:.1f}", ha="center", va="center", color="k", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Fig. 10.C.2 Standardized Feature Heatmap")
    Q.save_fig(fig, "Fig_10C2_Standardized_Heatmap.png")

    # ---- Model selection (k = 2..n-1) ----
    ks = list(range(2, n))
    sel = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
        sil = silhouette_score(Z, km.labels_) if k < n else np.nan
        sel.append({"K": k, "Inertia": km.inertia_, "Silhouette": sil})
    seldf = pd.DataFrame(sel)
    Q.save_table(seldf.round(4), "Table_10C4_KMeans_Model_Selection.csv")

    best_k = int(seldf.loc[seldf["Silhouette"].idxmax(), "K"])

    # ---- Fig 10.C.3 elbow ----
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(seldf["K"], seldf["Inertia"], marker="o")
    ax.set_xlabel("K"); ax.set_ylabel("Inertia (WCSS)")
    ax.set_title("Fig. 10.C.3 Elbow Method for K-Means")
    Q.save_fig(fig, "Fig_10C3_Elbow.png")

    # ---- Fig 10.C.4 silhouette ----
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(seldf["K"], seldf["Silhouette"], marker="o", color=Q.PALETTE[1])
    ax.axvline(best_k, ls="--", color="gray", label=f"best K={best_k}")
    ax.set_xlabel("K"); ax.set_ylabel("Silhouette score")
    ax.set_title("Fig. 10.C.4 Silhouette Score vs K"); ax.legend()
    Q.save_fig(fig, "Fig_10C4_Silhouette.png")

    # ---- Final clustering ----
    km = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit(Z)
    labels = km.labels_
    feat = feat.assign(Cluster=labels)

    # ---- PCA ----
    pca = PCA(n_components=2).fit(Z)
    pcs = pca.transform(Z)
    evr = pca.explained_variance_ratio_

    # ---- Fig 10.C.5 PCA scatter ----
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for c in sorted(set(labels)):
        m = labels == c
        ax.scatter(pcs[m, 0], pcs[m, 1], s=160, label=f"Cluster {c}", color=Q.PALETTE[c % len(Q.PALETTE)])
    Q.annotate_points(ax, pcs[:, 0], pcs[:, 1], X.index)
    ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}%)"); ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}%)")
    ax.set_title("Fig. 10.C.5 PCA Cluster Scatter Plot"); ax.legend()
    Q.save_fig(fig, "Fig_10C5_PCA_Scatter.png")

    # ---- Fig 10.C.6 PCA loadings ----
    load = pd.DataFrame(pca.components_.T, index=[NICE[f] for f in FEATURES], columns=["PC1", "PC2"])
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for f in load.index:
        ax.arrow(0, 0, load.loc[f, "PC1"], load.loc[f, "PC2"], head_width=0.02, color="gray", alpha=0.7)
        ax.text(load.loc[f, "PC1"] * 1.12, load.loc[f, "PC2"] * 1.12, f, fontsize=8, ha="center")
    ax.axhline(0, color="k", lw=0.5); ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("PC1 loading"); ax.set_ylabel("PC2 loading")
    ax.set_title("Fig. 10.C.6 PCA Loading Plot")
    Q.save_fig(fig, "Fig_10C6_PCA_Loadings.png")

    Q.save_table(pd.DataFrame({"PC": ["PC1", "PC2"], "Explained_Variance_Ratio": evr,
                               "Cumulative": np.cumsum(evr)}).round(4),
                 "Table_10C9_PCA_Explained_Variance.csv")
    Q.save_table(load.round(4).reset_index().rename(columns={"index": "Feature"}),
                 "Table_10C10_PCA_Loadings.csv")

    # ---- Cluster boxplots (Figs 10.C.7 - 10.C.12) ----
    boxmap = [("Composite_Indicator_Percent", "CPQI (%)", "Fig_10C7_Cluster_CPQI_Boxplot", "Fig. 10.C.7 Cluster-wise CPQI"),
              ("Voltage_Compliance_pct", "Voltage Compliance (%)", "Fig_10C8_Cluster_Voltage_Boxplot", "Fig. 10.C.8 Cluster-wise Voltage"),
              ("PF_mean", "Power Factor", "Fig_10C9_Cluster_PF_Boxplot", "Fig. 10.C.9 Cluster-wise PF"),
              ("SAIFI", "SAIFI", "Fig_10C10_Cluster_SAIFI_Boxplot", "Fig. 10.C.10 Cluster-wise SAIFI"),
              ("SAIDI_min", "SAIDI (min)", "Fig_10C11_Cluster_SAIDI_Boxplot", "Fig. 10.C.11 Cluster-wise SAIDI"),
              ("Complaint_Rate_per_Month", "Complaints / month", "Fig_10C12_Cluster_Complaint_Boxplot", "Fig. 10.C.12 Cluster-wise Complaint Rate")]
    clusters = sorted(set(labels))
    for col, ylab, fname, title in boxmap:
        fig, ax = plt.subplots(figsize=(6, 4))
        data = [feat.loc[feat["Cluster"] == c, col].values for c in clusters]
        ax.boxplot(data, labels=[f"C{c}" for c in clusters])
        for i, c in enumerate(clusters):
            yv = feat.loc[feat["Cluster"] == c, col].values
            ax.scatter(np.full_like(yv, i + 1, dtype=float), yv, color=Q.PALETTE[c % len(Q.PALETTE)], zorder=3)
        ax.set_ylabel(ylab); ax.set_title(title)
        Q.save_fig(fig, fname + ".png")

    # ---- Fig 10.C.13 radar ----
    radar_feats = ["Composite_Indicator_Percent", "Reliability_Percent", "Availability_Percent",
                   "Customer_Experience_Percent", "Stability_Percent", "Voltage_Compliance_pct"]
    cent = feat.groupby("Cluster")[radar_feats].mean()
    ang = np.linspace(0, 2 * np.pi, len(radar_feats), endpoint=False).tolist()
    ang += ang[:1]
    fig, ax = plt.subplots(figsize=(6.5, 6.5), subplot_kw=dict(polar=True))
    for c in cent.index:
        vals = cent.loc[c].tolist(); vals += vals[:1]
        ax.plot(ang, vals, marker="o", label=f"Cluster {c}", color=Q.PALETTE[c % len(Q.PALETTE)])
        ax.fill(ang, vals, alpha=0.1, color=Q.PALETTE[c % len(Q.PALETTE)])
    ax.set_xticks(ang[:-1]); ax.set_xticklabels([NICE[f] for f in radar_feats])
    ax.set_title("Fig. 10.C.13 Cluster Profile Radar Chart"); ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1))
    Q.save_fig(fig, "Fig_10C13_Radar.png")

    # ---- Fig 10.C.14 centroid heatmap ----
    centroid = feat.groupby("Cluster")[FEATURES].mean()
    centroid_z = (centroid - X.mean()) / X.std()
    fig, ax = plt.subplots(figsize=(9, 0.8 * best_k + 2))
    im = ax.imshow(centroid_z.values, aspect="auto", cmap="coolwarm", vmin=-2, vmax=2)
    ax.set_xticks(range(len(FEATURES))); ax.set_xticklabels([NICE[f] for f in FEATURES], rotation=30, ha="right")
    ax.set_yticks(range(best_k)); ax.set_yticklabels([f"Cluster {c}" for c in centroid.index])
    for i in range(best_k):
        for j in range(len(FEATURES)):
            ax.text(j, i, f"{centroid_z.values[i, j]:.1f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Fig. 10.C.14 Cluster Centroid Heatmap (z-score)")
    Q.save_fig(fig, "Fig_10C14_Centroid_Heatmap.png")

    # ---- Fig 10.C.15 membership map/table ----
    fig, ax = plt.subplots(figsize=(8, 0.5 * n + 1.5))
    ax.axis("off")
    tbl = feat.reset_index()[["short", "Feeder Name", "pbs", "Cluster", "Composite_Indicator_Percent"]].copy()
    tbl["Composite_Indicator_Percent"] = tbl["Composite_Indicator_Percent"].round(1)
    t = ax.table(cellText=tbl.values, colLabels=tbl.columns, loc="center", cellLoc="center")
    t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 1.6)
    for j in range(n):
        cl = feat["Cluster"].iloc[j]
        t[(j + 1, 3)].set_facecolor(Q.PALETTE[cl % len(Q.PALETTE)]); t[(j + 1, 3)].set_text_props(color="w")
    ax.set_title("Fig. 10.C.15 Feeder Cluster Membership", pad=20)
    Q.save_fig(fig, "Fig_10C15_Cluster_Membership.png")

    # ---- Cluster characterization tables ----
    Q.save_table(feat.reset_index()[["short", "Feeder Name", "pbs", "Cluster"]],
                 "Table_10C5_Cluster_Membership.csv")
    Q.save_table(centroid.round(3).reset_index(), "Table_10C6_Cluster_Centroid.csv")

    rng = feat.groupby("Cluster")[FEATURES].agg(["min", "max"])
    rng.columns = [f"{NICE[a]}_{b}" for a, b in rng.columns]
    Q.save_table(rng.round(2).reset_index(), "Table_10C7_Cluster_Range.csv")

    # interpretation
    overall_cpqi = feat["Composite_Indicator_Percent"].mean()
    interp = []
    for c in centroid.index:
        cp = centroid.loc[c, "Composite_Indicator_Percent"]
        cr = centroid.loc[c, "Complaint_Rate_per_Month"]
        if cp >= overall_cpqi and cr <= feat["Complaint_Rate_per_Month"].mean():
            lbl = "Stable / High Quality, Low Complaints"
        elif cp < overall_cpqi and cr > feat["Complaint_Rate_per_Month"].mean():
            lbl = "Weak network / Poor Quality, High Complaints"
        else:
            lbl = "Industrial / Mixed-stress feeder"
        members = ", ".join(feat.index[feat["Cluster"] == c])
        interp.append({"Cluster": c, "Interpretation": lbl, "Mean_CPQI": round(cp, 1),
                       "Mean_ComplaintRate": round(cr, 1), "Members": members})
    Q.save_table(pd.DataFrame(interp), "Table_10C8_Cluster_Interpretation.csv")

    # persist cluster labels for downstream sections
    feat.reset_index()[["Feeder Name", "short", "pbs", "Cluster"]].to_csv(
        os.path.join(C.BASE_DIR, "feeder_clusters.csv"), index=False)

    print(f"\nCluster analysis done. best_k={best_k}; PC1={evr[0]*100:.1f}% PC2={evr[1]*100:.1f}%")


if __name__ == "__main__":
    main()
