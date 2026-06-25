"""
Complaint-level embedding + NLP analysis (all ~52.8k complaints).

Produces:
  - t-SNE / UMAP of complaints on STRUCTURED features (duration, consumers,
    severity, feeder, fault type, ...), coloured by fault category / feeder / severity
  - t-SNE / UMAP on TF-IDF of the complaint TEXT (Bangla + English):
    Reason of Interruption + Action Taken + Fault Type/Subcategory
  - text KMeans clustering with top terms per cluster
  - a set of descriptive complaint figures (time, hour, category, duration,
    affected consumers, feeder x category heatmaps, ...)

Outputs go to output/figures/ (Fig_C*) and output/tables/ (Table_C*).

Run:  python src/s7_complaint_nlp.py
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, SpectralEmbedding
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import common as Q

# NOTE on UMAP: the umap-learn package relies on numba JIT, which deadlocks /
# SIGBUS-crashes in this environment (package lives on a volume numba cannot
# build a cache locator for). We therefore use Spectral Embedding (Laplacian
# Eigenmaps) as a numba-free, UMAP-style manifold projection. Set USE_UMAP=1 to
# attempt the real umap-learn instead (only if your environment supports it).
HAVE_UMAP = False
if os.environ.get("USE_UMAP") == "1":
    try:
        import umap
        HAVE_UMAP = True
    except Exception:
        HAVE_UMAP = False

RNG = 42
EMB_SAMPLE = 15000    # t-SNE / spectral are heavy; project a stratified sample
TEXT_K = 8            # number of text clusters


def umap_style(Xsample, metric="euclidean", n_neighbors=20):
    """Numba-free UMAP-style manifold map (Laplacian Eigenmaps)."""
    if HAVE_UMAP:
        return umap.UMAP(n_neighbors=n_neighbors, min_dist=0.1,
                         metric=metric, random_state=RNG).fit_transform(Xsample)
    se = SpectralEmbedding(n_components=2, affinity="nearest_neighbors",
                           n_neighbors=n_neighbors, random_state=RNG, n_jobs=-1)
    Y = se.fit_transform(Xsample)
    # Laplacian eigenmaps are dominated by a few outlier directions; rank-normalise
    # each axis so the bulk of points spreads evenly across the map (display only).
    Yr = np.empty_like(Y)
    for j in range(Y.shape[1]):
        order = Y[:, j].argsort()
        ranks = np.empty(len(order))
        ranks[order] = np.linspace(0, 1, len(order))
        Yr[:, j] = ranks
    return Yr

CAT_COLS = ["Feeder Name", "Area Type", "Fault Category", "Fault Type",
            "Severity Level", "Priority Level", "Status", "Impact Type",
            "Department Responsible"]
NUM_COLS = ["Interruption Duration (min)", "Resolve Duration", "Affected Consumers",
            "Load Affected (kW)", "Detection_Delay_min", "Severity_Score", "Fault Criticality"]
TEXT_COLS = ["Reason of Interruption", "Action Taken", "Fault Type", "Fault Subcategory"]


# ------------------------------------------------------------------
def scatter_cat(xy, labels, title, fname, max_legend=12, s=4, alpha=0.5):
    cats = pd.Series(labels).astype(str)
    top = cats.value_counts().index[:max_legend]
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    cmap = plt.cm.tab20 if len(top) > 10 else plt.cm.tab10
    for i, c in enumerate(top):
        m = (cats == c).values
        ax.scatter(xy[m, 0], xy[m, 1], s=s, alpha=alpha, color=cmap(i / max(len(top), 1)), label=c)
    other = ~cats.isin(top).values
    if other.any():
        ax.scatter(xy[other, 0], xy[other, 1], s=s, alpha=alpha, color="lightgray", label="other")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title)
    lg = ax.legend(markerscale=3, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    for h in lg.legend_handles:
        h.set_alpha(1)
    Q.save_fig(fig, fname)


def build_structured(df):
    num = df[NUM_COLS].apply(pd.to_numeric, errors="coerce").fillna(0)
    # log-compress heavy-tailed counts
    for c in ["Affected Consumers", "Load Affected (kW)", "Interruption Duration (min)",
              "Resolve Duration", "Detection_Delay_min"]:
        num[c] = np.log1p(num[c].clip(lower=0))
    num["hour"] = pd.to_datetime(df["complaint_dt"], errors="coerce").dt.hour.fillna(0)
    num["dow"] = pd.to_datetime(df["complaint_dt"], errors="coerce").dt.dayofweek.fillna(0)
    cat = pd.get_dummies(df[CAT_COLS].astype(str), prefix_sep="=")
    X = np.hstack([StandardScaler().fit_transform(num), cat.values.astype(float)])
    return X


def main():
    df = Q.complaints()
    df = df[df["Feeder Name"].isin(C.FEEDERS.keys())].reset_index(drop=True)
    n = len(df)
    print(f"complaints: {n}")
    short = df["Feeder Name"].map(lambda f: C.FEEDERS.get(f, {}).get("short", f))

    map_kind = "UMAP" if HAVE_UMAP else "Spectral/Laplacian (UMAP-style)"

    # stratified sample (shared by t-SNE and the manifold map)
    samp = (df.groupby("Fault Category", group_keys=False)
              .apply(lambda g: g.sample(min(len(g), max(1, int(EMB_SAMPLE * len(g) / n))), random_state=RNG)).index)
    samp = np.array(sorted(samp))
    ns = len(samp)

    # =============================================================
    # 1. STRUCTURED EMBEDDINGS  (numeric + one-hot features)
    # =============================================================
    X = build_structured(df)
    Xp = PCA(n_components=30, random_state=RNG).fit_transform(X)

    # t-SNE (sample)
    Ts = TSNE(n_components=2, perplexity=40, init="pca", random_state=RNG, learning_rate="auto").fit_transform(Xp[samp])
    scatter_cat(Ts, df["Fault Category"].iloc[samp].values, f"Fig. C1 t-SNE of Complaints (structured, n={ns}) - by Fault Category", "Fig_C01_tSNE_structured_FaultCategory.png")
    scatter_cat(Ts, short.iloc[samp].values, f"Fig. C2 t-SNE of Complaints (structured, n={ns}) - by Feeder", "Fig_C02_tSNE_structured_Feeder.png")
    scatter_cat(Ts, df["Severity Level"].iloc[samp].values, f"Fig. C3 t-SNE of Complaints (structured, n={ns}) - by Severity", "Fig_C03_tSNE_structured_Severity.png")

    # UMAP-style manifold map (sample)
    U = umap_style(Xp[samp], metric="euclidean", n_neighbors=25)
    scatter_cat(U, df["Fault Category"].iloc[samp].values, f"Fig. C4 {map_kind} Map of Complaints (structured, n={ns}) - by Fault Category", "Fig_C04_UMAP_structured_FaultCategory.png")
    scatter_cat(U, short.iloc[samp].values, f"Fig. C5 {map_kind} Map of Complaints (structured, n={ns}) - by Feeder", "Fig_C05_UMAP_structured_Feeder.png")

    # PCA "normal map" on ALL complaints (linear, scales to 52.8k)
    scatter_cat(Xp[:, :2], df["Fault Category"].values, f"Fig. C6 PCA Map of ALL Complaints (structured, n={n}) - by Fault Category", "Fig_C06_PCA_structured_all_FaultCategory.png", s=3, alpha=0.35)

    # =============================================================
    # 2. TEXT / NLP EMBEDDINGS  (TF-IDF of Bangla+English complaint text)
    # =============================================================
    text = (df[TEXT_COLS].fillna("").astype(str).agg(" ".join, axis=1)
            .str.replace(r"\s+", " ", regex=True).str.strip())
    tfidf = TfidfVectorizer(max_features=3000, min_df=5, ngram_range=(1, 2))
    Xt = tfidf.fit_transform(text)
    vocab = np.array(tfidf.get_feature_names_out())
    print(f"TF-IDF matrix: {Xt.shape}")

    # text KMeans clusters + top terms
    km = KMeans(n_clusters=TEXT_K, n_init=10, random_state=RNG).fit(Xt)
    df["TextCluster"] = km.labels_
    centers = km.cluster_centers_
    top_terms = []
    for c in range(TEXT_K):
        idx = centers[c].argsort()[::-1][:12]
        terms = ", ".join(vocab[idx])
        sub = df[df["TextCluster"] == c]
        dom_cat = sub["Fault Category"].mode().iloc[0] if len(sub) else ""
        top_terms.append({"TextCluster": c, "Size": int((km.labels_ == c).sum()),
                          "Dominant_Fault_Category": dom_cat, "Top_Terms": terms})
    tt = pd.DataFrame(top_terms)
    Q.save_table(tt, "Table_C01_Text_Cluster_Top_Terms.csv")

    # The complaint free-text is auto-generated from a fixed set of ~19 templates
    # (one per Fault Type/Subcategory). A per-row text t-SNE therefore collapses to
    # a handful of points, so we map the UNIQUE TEMPLATES instead: a frequency-
    # weighted "semantic map" + a template frequency ranking.
    df["_tmpl"] = text
    df["_tmpl_label"] = (df["Fault Type"].fillna("?").astype(str) + " | "
                         + df["Fault Subcategory"].fillna("?").astype(str))
    tg = (df.groupby("_tmpl")
            .agg(count=("_tmpl", "size"),
                 label=("_tmpl_label", "first"),
                 cat=("Fault Category", lambda s: s.mode().iloc[0]))
            .reset_index())
    Xtg = tfidf.transform(tg["_tmpl"])
    coords = PCA(n_components=2, random_state=RNG).fit_transform(Xtg.toarray())

    cats = tg["cat"].unique()
    cmap = {c: plt.cm.tab10(i / 10) for i, c in enumerate(cats)}
    fig, ax = plt.subplots(figsize=(11, 7.5))
    ax.scatter(coords[:, 0], coords[:, 1],
               s=np.sqrt(tg["count"]) * 9, alpha=0.7,
               c=[cmap[c] for c in tg["cat"]], edgecolors="k", linewidths=0.5)
    for i, r in tg.iterrows():
        ax.annotate(f"{r['label']}\n(n={r['count']})", (coords[i, 0], coords[i, 1]),
                    fontsize=6.5, ha="center", va="center")
    handles = [plt.Line2D([], [], marker="o", ls="", mfc=cmap[c], mec="k", label=c) for c in cats]
    ax.legend(handles=handles, fontsize=8, loc="best")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Fig. C7 Complaint TEXT Template Map (TF-IDF PCA, bubble = frequency)")
    Q.save_fig(fig, "Fig_C07_Text_Template_Map.png")

    # C8 top fault types by frequency (some subcategories use >1 Bangla template,
    # so aggregate on the Fault Type | Subcategory label to avoid duplicate bars)
    tl = (tg.groupby("label", as_index=False)
            .agg(count=("count", "sum"), cat=("cat", "first"))
            .sort_values("count", ascending=True).reset_index(drop=True))
    maxv = tl["count"].max()
    ypos = np.arange(len(tl))
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(ypos, tl["count"].values, color=[cmap[c] for c in tl["cat"]])
    ax.set_yticks(ypos); ax.set_yticklabels(tl["label"].values)
    for yi, v in zip(ypos, tl["count"].values):
        ax.text(v - maxv * 0.008, yi, f"{v:,}", va="center", ha="right",
                fontsize=7, color="white", fontweight="bold")
    ax.set_xlim(0, maxv * 1.02)
    ax.set_xlabel("Complaints"); ax.set_title("Fig. C8 Complaint Type Frequency (Fault Type | Subcategory)")
    Q.save_fig(fig, "Fig_C08_Template_Frequency.png")

    # C9 template share by feeder (row-normalised heatmap)
    sub_ct = pd.crosstab(short, df["Fault Subcategory"], normalize="index")
    sub_ct = sub_ct[sub_ct.sum().sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(13, 4.5))
    im = ax.imshow(sub_ct.values, aspect="auto", cmap="magma")
    ax.set_yticks(range(sub_ct.shape[0])); ax.set_yticklabels(sub_ct.index)
    ax.set_xticks(range(sub_ct.shape[1])); ax.set_xticklabels(sub_ct.columns, rotation=45, ha="right", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8, label="share of feeder's complaints")
    ax.set_title("Fig. C9 Fault Subcategory Mix by Feeder")
    Q.save_fig(fig, "Fig_C09_Subcategory_by_Feeder.png")

    # =============================================================
    # 3. NLP descriptive: top tokens + top terms per cluster bars
    # =============================================================
    freq = np.asarray(Xt.sum(axis=0)).ravel()
    order = freq.argsort()[::-1][:25]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(vocab[order][::-1], freq[order][::-1], color=Q.PALETTE[0])
    ax.set_xlabel("Total TF-IDF weight"); ax.set_title("Fig. C11 Top Complaint Terms (TF-IDF)")
    Q.save_fig(fig, "Fig_C11_Top_Terms.png")

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for c, ax in zip(range(TEXT_K), axes.ravel()):
        idx = centers[c].argsort()[::-1][:8]
        ax.barh(vocab[idx][::-1], centers[c][idx][::-1], color=plt.cm.tab10(c / 10))
        ax.set_title(f"Cluster {c} (n={int((km.labels_==c).sum())})", fontsize=9)
        ax.tick_params(labelsize=7)
    fig.suptitle("Fig. C10 Top Terms per Complaint Text Cluster", fontweight="bold")
    fig.tight_layout()
    Q.save_fig(fig, "Fig_C10_Top_Terms_per_Cluster.png")

    # =============================================================
    # 4. INTERESTING COMPLAINT FIGURES
    # =============================================================
    dt = pd.to_datetime(df["complaint_dt"], errors="coerce")
    df["_hour"] = dt.dt.hour
    df["_dow"] = dt.dt.dayofweek
    df["_month"] = dt.dt.to_period("M").astype(str)

    # C12 monthly volume overall + per feeder
    mv = df.groupby(["_month", "Feeder Name"]).size().unstack(fill_value=0).sort_index()
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for f in mv.columns:
        ax.plot(range(len(mv)), mv[f], marker="o", ms=3, label=C.FEEDERS[f]["short"])
    ax.plot(range(len(mv)), mv.sum(axis=1), color="k", lw=2.2, label="Total")
    ax.set_xticks(range(len(mv))); ax.set_xticklabels(mv.index, rotation=90, fontsize=6)
    ax.set_ylabel("Complaints"); ax.set_title("Fig. C12 Monthly Complaint Volume"); ax.legend(fontsize=7)
    Q.save_fig(fig, "Fig_C12_Monthly_Volume.png")

    # C13 by hour
    fig, ax = plt.subplots(figsize=(8, 4))
    df["_hour"].value_counts().sort_index().plot(kind="bar", ax=ax, color=Q.PALETTE[0])
    ax.set_xlabel("Hour of day"); ax.set_ylabel("Complaints"); ax.set_title("Fig. C13 Complaints by Hour of Day")
    Q.save_fig(fig, "Fig_C13_By_Hour.png")

    # C14 by day of week
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig, ax = plt.subplots(figsize=(7, 4))
    vc = df["_dow"].value_counts().sort_index()
    ax.bar([dow_names[int(i)] for i in vc.index], vc.values, color=Q.PALETTE[2])
    ax.set_ylabel("Complaints"); ax.set_title("Fig. C14 Complaints by Day of Week")
    Q.save_fig(fig, "Fig_C14_By_DayOfWeek.png")

    # C15 fault category distribution
    fig, ax = plt.subplots(figsize=(9, 4.5))
    vc = df["Fault Category"].value_counts()
    ax.barh(vc.index[::-1], vc.values[::-1], color=Q.PALETTE[1])
    ax.set_xlabel("Complaints"); ax.set_title("Fig. C15 Fault Category Distribution")
    Q.save_fig(fig, "Fig_C15_Fault_Category.png")

    # C16 severity & priority
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    order_sev = ["Low", "Medium", "High", "Critical"]
    df["Severity Level"].value_counts().reindex(order_sev).plot(kind="bar", ax=axes[0], color=Q.PALETTE[3])
    axes[0].set_title("Severity Level"); axes[0].set_ylabel("Complaints")
    df["Priority Level"].value_counts().reindex(["Low", "Medium", "High"]).plot(kind="bar", ax=axes[1], color=Q.PALETTE[4])
    axes[1].set_title("Priority Level")
    fig.suptitle("Fig. C16 Severity & Priority Distribution", fontweight="bold")
    Q.save_fig(fig, "Fig_C16_Severity_Priority.png")

    # C17 resolve duration by category (box, clipped)
    fig, ax = plt.subplots(figsize=(10, 5))
    cats = df["Fault Category"].value_counts().index
    data = [df.loc[df["Fault Category"] == c, "Resolve Duration"].clip(upper=600).dropna().values for c in cats]
    ax.boxplot(data, labels=cats, showfliers=False)
    ax.set_ylabel("Resolve Duration (min, clipped 600)"); ax.tick_params(axis="x", rotation=20)
    ax.set_title("Fig. C17 Resolve Duration by Fault Category")
    Q.save_fig(fig, "Fig_C17_Resolve_by_Category.png")

    # C18 interruption duration distribution
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(df["Interruption Duration (min)"].clip(upper=500), bins=50, color=Q.PALETTE[0])
    ax.set_xlabel("Interruption Duration (min, clipped 500)"); ax.set_ylabel("Complaints")
    ax.set_title("Fig. C18 Interruption Duration Distribution")
    Q.save_fig(fig, "Fig_C18_Interruption_Duration.png")

    # C19 affected consumers distribution (log)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(np.log1p(df["Affected Consumers"].clip(lower=0)), bins=50, color=Q.PALETTE[5])
    ax.set_xlabel("log(1 + Affected Consumers)"); ax.set_ylabel("Complaints")
    ax.set_title("Fig. C19 Affected Consumers Distribution (log)")
    Q.save_fig(fig, "Fig_C19_Affected_Consumers.png")

    # C20 top affected areas
    fig, ax = plt.subplots(figsize=(9, 5))
    va = df["Affected Area"].value_counts().head(15)
    ax.barh(va.index[::-1].astype(str), va.values[::-1], color=Q.PALETTE[2])
    ax.set_xlabel("Complaints"); ax.set_title("Fig. C20 Top 15 Affected Areas")
    Q.save_fig(fig, "Fig_C20_Top_Areas.png")

    # C21 feeder x fault category heatmap
    ct = pd.crosstab(short, df["Fault Category"])
    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(ct.values, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(ct.shape[1])); ax.set_xticklabels(ct.columns, rotation=25, ha="right")
    ax.set_yticks(range(ct.shape[0])); ax.set_yticklabels(ct.index)
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            ax.text(j, i, ct.values[i, j], ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8); ax.set_title("Fig. C21 Feeder x Fault Category Heatmap")
    Q.save_fig(fig, "Fig_C21_Feeder_Category_Heatmap.png")

    # C22 month x feeder heatmap
    fig, ax = plt.subplots(figsize=(12, 4.5))
    im = ax.imshow(mv.T.values, aspect="auto", cmap="viridis")
    ax.set_yticks(range(mv.shape[1])); ax.set_yticklabels([C.FEEDERS[f]["short"] for f in mv.columns])
    ax.set_xticks(range(len(mv))); ax.set_xticklabels(mv.index, rotation=90, fontsize=6)
    fig.colorbar(im, ax=ax, shrink=0.8); ax.set_title("Fig. C22 Month x Feeder Complaint Heatmap")
    Q.save_fig(fig, "Fig_C22_Month_Feeder_Heatmap.png")

    # C23 department responsible
    fig, ax = plt.subplots(figsize=(9, 4.5))
    vd = df["Department Responsible"].value_counts()
    ax.barh(vd.index[::-1], vd.values[::-1], color=Q.PALETTE[4])
    ax.set_xlabel("Complaints"); ax.set_title("Fig. C23 Department Responsible Distribution")
    Q.save_fig(fig, "Fig_C23_Department.png")

    # C24 numeric feature correlation
    corr = df[NUM_COLS].apply(pd.to_numeric, errors="coerce").corr()
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(NUM_COLS))); ax.set_xticklabels(NUM_COLS, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(NUM_COLS))); ax.set_yticklabels(NUM_COLS, fontsize=8)
    for i in range(len(NUM_COLS)):
        for j in range(len(NUM_COLS)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8); ax.set_title("Fig. C24 Complaint Numeric Feature Correlation")
    Q.save_fig(fig, "Fig_C24_Numeric_Correlation.png")

    # =============================================================
    # 5. TABLES
    # =============================================================
    Q.save_table(df["Fault Category"].value_counts().reset_index().rename(
        columns={"index": "Fault Category", "Fault Category": "Count"}), "Table_C03_Fault_Category_Counts.csv")
    Q.save_table(pd.crosstab(short, df["Fault Category"]).reset_index().rename(columns={"row_0": "Feeder"}),
                 "Table_C04_Feeder_Category_Crosstab.csv")
    Q.save_table(df[NUM_COLS].apply(pd.to_numeric, errors="coerce").describe().round(2).reset_index(),
                 "Table_C05_Numeric_Summary.csv")
    Q.save_table(tt, "Table_C02_Text_Cluster_Profile.csv")

    print(f"\nComplaint NLP/embedding section done. Manifold map = {map_kind}")
    print("Text clusters:\n", tt[["TextCluster", "Size", "Dominant_Fault_Category"]].to_string(index=False))


if __name__ == "__main__":
    main()
