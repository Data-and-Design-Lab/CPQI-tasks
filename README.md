# Feeder Power-Quality & Complaint Analysis (CPQI)

End-to-end, reproducible analysis pipeline for **six 11 kV distribution feeders**
(Gazipur / Sreepur, Bangladesh) combining **5-minute power-logger telemetry**
with **~52,800 customer complaints** (Jan 2024 – Apr 2026).

It computes a **Composite Power-Quality Indicator (CPQI)** for every feeder,
clusters the feeders, validates the complaint dataset against the engineering
metrics, runs an event study, locates complaint hotspots, and finishes with a
complaint-level **embedding + NLP** study.

The pipeline reproduces **every figure and table** in
[`docs/Cross-Section and Cluster Analysis (Sakib).pdf`](docs/Cross-Section%20and%20Cluster%20Analysis%20%28Sakib%29.pdf)
using the CPQI methodology from
[`docs/V3_Final_Composite_Indicator.ipynb`](docs/V3_Final_Composite_Indicator.ipynb)
(latest; supersedes `docs/V3_Final PL Composite Indicator.ipynb`).

> **Output:** 84 figures + 44 tables in `output/`. Verified end-to-end with
> `python src/run_all.py --rebuild` (~6 min on a typical laptop).

---

## Gallery

| | |
|---|---|
| ![](output/figures/Fig_01_CPQI_TimeSeries.png) | ![](output/figures/Fig_10C5_PCA_Scatter.png) |
| **Fig 01** – Daily CPQI time-series with event markers | **Fig 10C5** – PCA cluster scatter of feeders |
| ![](output/figures/Fig_C01_tSNE_structured_FaultCategory.png) | ![](output/figures/Fig_C07_Text_Template_Map.png) |
| **Fig C1** – t-SNE of all complaints by fault category | **Fig C7** – Complaint-text template map (NLP) |
| ![](output/figures/Fig_C21_Feeder_Category_Heatmap.png) | ![](output/figures/Fig_20_Decision_Matrix.png) |
| **Fig C21** – Feeder × fault-category heatmap | **Fig 20** – Utility decision matrix |

---

## Repository layout

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── docs/
│   ├── Cross-Section and Cluster Analysis (Sakib).pdf   # the figure/table spec
│   ├── V3_Final_Composite_Indicator.ipynb               # latest CPQI methodology (sir)
│   ├── v3_final_composite_indicator.py                  # Colab export of the above
│   └── V3_Final PL Composite Indicator.ipynb            # earlier CPQI reference
├── src/
│   ├── config.py             # paths, FEEDER_BENCHMARKS, feeder/PBS registry
│   ├── composite_engine.py   # V3 CPQI engine: 4 pillars + row-level CPQI
│   ├── build_base.py         # builds cached datasets in output/base/
│   ├── common.py             # plotting style, IO helpers, Bangla font, loaders
│   ├── s1_cluster.py         # Cluster analysis            (Fig 10C1–15,  Tbl 10C1–10)
│   ├── s2_loadvolt.py        # Load–Voltage–PF–THD          (Fig 10C16–21, Tbl 10C11–12)
│   ├── s3_complaint.py       # Complaint validation         (Fig 10C22–30, Tbl 10C13–16)
│   ├── s4_event.py           # Event study                  (Fig 10C31–35, Tbl 10C17–19)
│   ├── s5_hotspot.py         # Complaint hotspots           (Fig 10C36–40, Tbl 10C20–22)
│   ├── s6_cross.py           # Cross-sectional / decision   (Fig 01–20,    Tbl 01–17)
│   ├── s7_complaint_nlp.py   # Complaint embeddings & NLP   (Fig C1–C24,   Tbl C1–C5)
│   └── run_all.py            # orchestrator (build base + run all sections)
├── output/                   # generated (figures/ + tables/ are committed)
│   ├── base/                 # cached intermediate CSVs  (git-ignored, rebuildable)
│   ├── figures/              # 84 PNGs
│   └── tables/               # 44 CSVs
└── (datasets — git-ignored, you provide locally; see below)
    ├── Power Logger Data/
    └── Only Complaint/
```

---

## Dataset setup

The raw data is **git-ignored** (too large for the repo). After cloning, place
the two dataset folders so the pipeline can find them.

### Option A — default locations (drop them in the repo root)

```
<repo>/
├── Power Logger Data/
│   ├── Copy of Sreepur-1_Mawna_F5_All_Columns_5min_CSV_Jan2024_to_Apr2026/
│   ├── Copy of Sreepur-7_Chalkpara_F1_All_Columns_5min_CSV_Jan2024_to_Apr2026/
│   ├── Copy of Sreepur-8_Baraiderchala_F2_All_Columns_5min_CSV_Jan2024_to_Apr2026/
│   ├── Copy of Joydebpur-7_F5_Full_Zero_Replaced_Monthly_XLSX_Jan2024_to_Apr2026/
│   ├── Copy of Gacha-1_F3_All_Columns_5min_CSV_Jan2024_to_Apr2026/
│   └── Copy of Gacha-1 Anwar Ispat F4 Borobari/
└── Only Complaint/
    ├── Borairchala_Chalkpara_Mawna_Complaint_Dataset_2024_Apr2026 (1).xlsx
    └── AnwarIspatF3_F4_Joydebpur7_Complaint_Dataset_2024_Apr2026 (1).xlsx
```

Each logger sub-folder holds the monthly 5-minute files (CSV or `.xlsx`) for that
feeder. The exact folder ↔ feeder mapping lives in `src/config.py` (`FEEDERS`).

### Option B — keep data elsewhere (recommended)

Point the pipeline at any location with environment variables:

```bash
export POWER_LOGGER_DIR="/abs/path/to/Power Logger Data"
export COMPLAINT_DIR="/abs/path/to/Only Complaint"
```

If you rename folders/files, update the `FEEDERS` registry and `COMPLAINT_FILES`
in `src/config.py` to match.

---

## Installation

Python **3.9+** is required.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Core dependencies (`requirements.txt`): pandas, numpy, matplotlib, seaborn,
scikit-learn, scipy, openpyxl, statsmodels.

> **Optional — real UMAP.** The NLP section uses a numba-free, UMAP-style
> manifold map by default (see note below). To try genuine `umap-learn`:
> `pip install umap-learn` and run with `USE_UMAP=1`.

---

## How to run

```bash
# First run (or after data / engine changes): rebuild base + all figures/tables
python src/run_all.py --rebuild          # ~6 min total (~4 min base build)

# Subsequent runs (base cache already in output/base/)
python src/run_all.py                    # ~2 min (figures/tables only)
```

Run a single section on its own (after `output/base/` exists):

```bash
python src/build_base.py                 # rebuild cached datasets only
python src/s1_cluster.py                 # cluster analysis only
python src/s7_complaint_nlp.py           # complaint embeddings & NLP only
# ... s2_loadvolt, s3_complaint, s4_event, s5_hotspot, s6_cross
```

**Pipeline stages**

1. `build_base.py` reads raw logger files (~1.5 M rows) and complaint workbooks,
   computes all four V3 CPQI pillars, and caches datasets in `output/base/`.
2. `s1`–`s7` consume those cached datasets and write PNGs/CSVs to `output/`.

**Base datasets** (`output/base/` — git-ignored, rebuilt by `build_base.py`):

| File | Rows | Contents |
|---|---|---|
| `complaints_clean.csv` | ~52,800 | Enriched complaint rows |
| `reliability.csv` | 6 | Per-feeder reliability pillar + benchmarks |
| `availability.csv` | 6 | Per-feeder availability pillar |
| `customer_experience.csv` | 6 | Per-feeder CE pillar |
| `feeder_features.csv` | 6 | Master table: 4 pillars + **both** composite scores |
| `monthly_panel.csv` | ~167 | Feeder × month PQ + CPQI + complaints |
| `daily_panel.csv` | ~5,075 | Feeder × day panel for event study |
| `feeder_clusters.csv` | 6 | K-means cluster assignment |

---

## Method — CPQI

**Two composite weighting schemes** (V3_Final Composite Indicator):

| Scheme | Reliability | Availability | Stability | Customer Exp. | Column in `feeder_features.csv` |
|---|---|---|---|---|---|
| Equal Weight | 0.25 | 0.25 | 0.25 | 0.25 | `Composite_Indicator_Percent` |
| Stability Dominant | 0.10 | 0.10 | **0.70** | 0.10 | `Composite_Indicator_Percent_Stability_Dominant` |

> **Figures use Equal Weight CPQI** (`Composite_Indicator_Percent`) throughout.
> The Stability-Dominant score is computed and stored in `feeder_features.csv` for
> comparison but does not yet have a dedicated ranking figure.

Four pillars (complaint + logger sources):

| Pillar | Source | Basis |
|---|---|---|
| **Reliability** | complaints | SAIFI, SAIDI, CAIDI, MAIFI, λ, consumer/load/severity — normalised against **per-feeder benchmarks** |
| **Availability** | complaints | Ao, MTTR, MTBF, CAI, LAI, ENS, downtime — per-feeder `MIN_AVAILABILITY`, `MAX_DOWNTIME_HR`, etc. |
| **Customer Experience** | complaints | CIFI, CIDI, SRT, DDI, CRE, OSI, CIM, LIM — per-feeder thresholds |
| **Stability** | power logger | voltage, current, frequency, power-factor, load & energy sub-composites |

Row-level (time-series) CPQI = `0.75 · mean(Reliability, Availability, CE) + 0.25 · Stability`.

Per-feeder engineering benchmarks live in `config.FEEDER_BENCHMARKS`. Complaint
feeder names map to benchmark keys via `benchmark_key` in `config.FEEDERS`
(resolved by `config.get_benchmark()`). Implementation: `src/composite_engine.py`.

**What changed from the earlier notebook → V3 (implemented)**

| Area | Old pipeline | V3 (current) |
|---|---|---|
| Thresholds | Global fixed values (SAIFI=10, NT=5000, …) | Per-feeder `FEEDER_BENCHMARKS` |
| SAIFI / SAIDI | ÷ max affected consumers | ÷ `TOTAL_CUSTOMERS` benchmark |
| Availability | `N_D`, includes `N_MTRS` | `N_Downtime`, no MTRS; `N_A` uses `MIN_AVAILABILITY` |
| Customer Experience | Global thresholds; includes TFER/SSII | Per-feeder thresholds; TFER/SSII removed |
| Dominant cause | Hardcoded `p_e = 1` | Computed from `Reason of Interruption` |
| Composite score | Equal weight only | Equal + Stability-Dominant columns |

**Feeders, benchmarks & zones** (`src/config.py`)

| Complaint name | Short | Benchmark key | PBS zone |
|---|---|---|---|
| Sreepur-1 Mawna F5 | Mawna F5 | Sreepur-1 F5 | Sreepur PBS |
| Sreepur-7 Chalkpara F1 | Chalkpara F1 | Sreepur-7 F3 | Sreepur PBS |
| Sreepur-8 Baraiderchala F2 | Baraiderchala F2 | Sreepur-8 F2 | Sreepur PBS |
| Joydebpur-7 F5 | Joydebpur-7 F5 | Joydebpur-7 F5 | Gazipur PBS-1 |
| Anwar Ispat F3 | Gacha-1 F3 | Gacha-1 F3 | Gazipur PBS-1 |
| Anwar Ispat F4 | Gacha-1 F4 | Gacha-1 F4 | Gazipur PBS-1 |

The PDF's *"Mawna vs Kudda"* comparison is implemented as **Mawna F5** vs the
**Gazipur PBS-1** group (Joydebpur-7, Gacha-1 F3, Gacha-1 F4).

### Latest CPQI results (Equal Weight)

| Rank | Feeder | Reliability | Availability | CE | Stability | CPQI (Equal) | CPQI (Stab-Dom) |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Gacha-1 F4 | 34.6 | 43.7 | 46.0 | 73.1 | **49.4** | 63.6 |
| 2 | Baraiderchala F2 | 33.8 | 38.3 | 47.2 | 72.9 | 48.0 | 63.0 |
| 3 | Gacha-1 F3 | 32.5 | 37.7 | 44.7 | 76.6 | 47.9 | 65.1 |
| 4 | Chalkpara F1 | 32.7 | 35.9 | 47.0 | 75.7 | 47.8 | 64.5 |
| 5 | Mawna F5 | 26.2 | 21.2 | 47.0 | 74.2 | 42.2 | 61.4 |
| 6 | Joydebpur-7 F5 | 27.3 | 22.0 | 47.7 | 68.7 | 41.4 | 57.8 |

Key findings from the latest full run:

- **Clustering:** K=2 — Cluster 0 = Gacha/Baraiderchala/Chalkpara; Cluster 1 = Mawna/Joydebpur.
- **Hotspots:** CPQI vs complaint-rate correlation = **−0.988**.
  - C3 (benchmark): Gacha-1 F4, F3, Baraiderchala F2
  - C2 (action needed): Chalkpara F1, Mawna F5, Joydebpur-7 F5
- **Event study:** 850 outage, 411 voltage-violation, 240 PF-collapse events detected.

---

## Figure catalog (84)

### Cluster analysis — `s1_cluster.py` (Fig 10C1–10C15)

| File | Description |
|---|---|
| `Fig_10C1_Feature_Matrix_Heatmap.png` | Raw feeder × feature matrix (CPQI inputs) |
| `Fig_10C2_Standardized_Heatmap.png` | Z-scored feature matrix used for clustering |
| `Fig_10C3_Elbow.png` | K-means elbow (inertia vs k) |
| `Fig_10C4_Silhouette.png` | Silhouette score vs k (optimal-k selection) |
| `Fig_10C5_PCA_Scatter.png` | Feeders in PC1–PC2 space, colored by cluster |
| `Fig_10C6_PCA_Loadings.png` | PCA loading vectors / biplot |
| `Fig_10C7_Cluster_CPQI_Boxplot.png` | CPQI distribution by cluster |
| `Fig_10C8_Cluster_Voltage_Boxplot.png` | Voltage stability by cluster |
| `Fig_10C9_Cluster_PF_Boxplot.png` | Power-factor by cluster |
| `Fig_10C10_Cluster_SAIFI_Boxplot.png` | SAIFI by cluster |
| `Fig_10C11_Cluster_SAIDI_Boxplot.png` | SAIDI by cluster |
| `Fig_10C12_Cluster_Complaint_Boxplot.png` | Complaint rate by cluster |
| `Fig_10C13_Radar.png` | Multi-metric radar profile per cluster |
| `Fig_10C14_Centroid_Heatmap.png` | Standardized cluster-centroid heatmap |
| `Fig_10C15_Cluster_Membership.png` | Feeder → cluster membership map |

### Load–Voltage–PF–THD — `s2_loadvolt.py` (Fig 10C16–10C21)

| File | Description |
|---|---|
| `Fig_10C16_Load_vs_Voltage.png` | Load vs voltage regression (pooled) |
| `Fig_10C17_Load_vs_Voltage_byFeeder.png` | Load vs voltage per feeder |
| `Fig_10C18_Load_vs_PF.png` | Load vs power-factor regression |
| `Fig_10C19_Load_vs_THDv.png` | Load vs voltage-THD regression |
| `Fig_10C20_Voltage_Sensitivity_Ranking.png` | dV/dLoad sensitivity ranking |
| `Fig_10C21_PF_Sensitivity_Ranking.png` | dPF/dLoad sensitivity ranking |

### Complaint validation — `s3_complaint.py` (Fig 10C22–10C30)

| File | Description |
|---|---|
| `Fig_10C22_Complaints_vs_CPQI.png` | Complaint count vs CPQI |
| `Fig_10C23_Complaints_vs_UAvg.png` | Complaints vs average voltage |
| `Fig_10C24_Complaints_vs_VoltComp.png` | Complaints vs voltage-stability composite |
| `Fig_10C25_Complaints_vs_SAIFI.png` | Complaints vs SAIFI |
| `Fig_10C26_Complaints_vs_SAIDI.png` | Complaints vs SAIDI |
| `Fig_10C27_Complaints_vs_PF.png` | Complaints vs power-factor |
| `Fig_10C28_Complaints_vs_THDv.png` | Complaints vs voltage-THD |
| `Fig_10C29_Correlation_Heatmap.png` | Complaint ↔ metric correlation matrix |
| `Fig_10C30_Feature_Importance.png` | Feature importance for complaint count |

### Event study — `s4_event.py` (Fig 10C31–10C35)

| File | Description |
|---|---|
| `Fig_10C31_Event_VoltageViolation.png` | Complaints around voltage-violation events |
| `Fig_10C32_Event_Outage.png` | Complaints around outage events |
| `Fig_10C33_Event_PFCollapse.png` | Complaints around PF-collapse events |
| `Fig_10C34_Event_Increase_Bar.png` | % complaint increase by event type |
| `Fig_10C35_Event_Window_Heatmap.png` | Relative-time event-window heatmap |

### Complaint hotspots — `s5_hotspot.py` (Fig 10C36–10C40)

| File | Description |
|---|---|
| `Fig_10C36_Complaint_vs_CPQI.png` | Complaint rate vs CPQI scatter |
| `Fig_10C37_Hotspot_Matrix.png` | C1–C4 hotspot quadrant matrix |
| `Fig_10C38_Hotspot_Ranking.png` | Feeder hotspot ranking |
| `Fig_10C39_TechnicalPQ_vs_Complaints.png` | Technical PQ score vs complaints |
| `Fig_10C40_Category_by_Cluster.png` | Fault-category mix by cluster |

### Cross-sectional & decision — `s6_cross.py` (Fig 01–20)

| File | Description |
|---|---|
| `Fig_01_CPQI_TimeSeries.png` | Daily CPQI time-series with outage event markers |
| `Fig_02_Feeder_CPQI_Ranking.png` | Feeder CPQI ranking bar chart (Equal Weight) |
| `Fig_03_PCA_without_complaints.png` | PCA of feeders (stability-only features) |
| `Fig_04_PCA_with_complaints.png` | PCA of feeders (incl. complaint features) |
| `Fig_05_tSNE.png` | t-SNE of feeder feature space |
| `Fig_06_VoltComp_vs_Complaint.png` | Voltage composite vs complaints |
| `Fig_07_CPQI_vs_Complaint.png` | CPQI vs complaints |
| `Fig_08_CPQI_vs_SAIFI.png` | CPQI vs SAIFI |
| `Fig_09_CPQI_vs_SAIDI.png` | CPQI vs SAIDI |
| `Fig_10_CPQI_vs_VoltComp.png` | CPQI vs voltage composite |
| `Fig_11_Complaint_Quadrant.png` | CPQI × complaint-rate quadrant |
| `Fig_12_Mawna_vs_Kudda_technical.png` | Mawna vs Gazipur-PBS-1 (technical only) |
| `Fig_13_Mawna_vs_Kudda_with.png` | Mawna vs Gazipur-PBS-1 (incl. complaints) |
| `Fig_14_Cluster_CPQI_Box.png` | CPQI by cluster |
| `Fig_15_Cluster_Complaint_Box.png` | Complaints by cluster |
| `Fig_16_Centroid_Heatmap.png` | Cluster-centroid heatmap |
| `Fig_17_Radar.png` | Cluster radar profile |
| `Fig_18_Complaint_Rate_Ranking.png` | Complaint-rate ranking |
| `Fig_19_Category_by_Cluster.png` | Fault category by cluster |
| `Fig_20_Decision_Matrix.png` | Utility action / decision matrix |

### Complaint embeddings & NLP — `s7_complaint_nlp.py` (Fig C1–C24)

All ~52,800 complaints. *Embeddings* use numeric + one-hot structured features;
*text/NLP* uses TF-IDF over the Bangla+English complaint text.

| File | Description |
|---|---|
| `Fig_C01_tSNE_structured_FaultCategory.png` | t-SNE of complaints, by fault category |
| `Fig_C02_tSNE_structured_Feeder.png` | t-SNE of complaints, by feeder |
| `Fig_C03_tSNE_structured_Severity.png` | t-SNE of complaints, by severity |
| `Fig_C04_UMAP_structured_FaultCategory.png` | UMAP-style manifold map, by fault category |
| `Fig_C05_UMAP_structured_Feeder.png` | UMAP-style manifold map, by feeder |
| `Fig_C06_PCA_structured_all_FaultCategory.png` | PCA map of **all** complaints, by category |
| `Fig_C07_Text_Template_Map.png` | TF-IDF template map (bubble = frequency) |
| `Fig_C08_Template_Frequency.png` | Complaint-type frequency (Fault Type \| Subcategory) |
| `Fig_C09_Subcategory_by_Feeder.png` | Fault-subcategory mix per feeder (heatmap) |
| `Fig_C10_Top_Terms_per_Cluster.png` | Top TF-IDF terms per text cluster |
| `Fig_C11_Top_Terms.png` | Overall top complaint terms (TF-IDF) |
| `Fig_C12_Monthly_Volume.png` | Monthly complaint volume per feeder + total |
| `Fig_C13_By_Hour.png` | Complaints by hour of day |
| `Fig_C14_By_DayOfWeek.png` | Complaints by day of week |
| `Fig_C15_Fault_Category.png` | Fault-category distribution |
| `Fig_C16_Severity_Priority.png` | Severity & priority distributions |
| `Fig_C17_Resolve_by_Category.png` | Resolve duration by fault category (box) |
| `Fig_C18_Interruption_Duration.png` | Interruption-duration distribution |
| `Fig_C19_Affected_Consumers.png` | Affected-consumers distribution (log) |
| `Fig_C20_Top_Areas.png` | Top 15 affected areas |
| `Fig_C21_Feeder_Category_Heatmap.png` | Feeder × fault-category counts |
| `Fig_C22_Month_Feeder_Heatmap.png` | Month × feeder complaint heatmap |
| `Fig_C23_Department.png` | Department-responsible distribution |
| `Fig_C24_Numeric_Correlation.png` | Complaint numeric-feature correlation |

---

## Table catalog (44)

### Cross-sectional & decision — `s6_cross.py` (Table 01–17)

| File | Description |
|---|---|
| `Table_01_CPQI_Summary_Statistics.csv` | CPQI summary stats per feeder |
| `Table_02_Top_Bottom_Feeders.csv` | Best / worst feeders by CPQI |
| `Table_03_Feature_Without_Complaints.csv` | Feature matrix (stability only) |
| `Table_04_Feature_With_Complaints.csv` | Feature matrix (incl. complaints) |
| `Table_05_KMeans_Selection.csv` | K-means model-selection metrics |
| `Table_06_PCA_Explained_Variance.csv` | PCA explained variance |
| `Table_07_PCA_Loadings.csv` | PCA loadings |
| `Table_08_Cluster_Without_Complaints.csv` | Cluster assignment (stability only) |
| `Table_09_Cluster_With_Complaints.csv` | Cluster assignment (incl. complaints) |
| `Table_10_Cluster_Characteristics.csv` | Cluster characteristic summary |
| `Table_11_Cluster_Range.csv` | Per-cluster metric ranges |
| `Table_12_Mawna_vs_Kudda_Without.csv` | Mawna vs Gazipur-PBS-1 (technical) |
| `Table_13_Mawna_vs_Kudda_With.csv` | Mawna vs Gazipur-PBS-1 (incl. complaints) |
| `Table_14_Complaint_Quadrant.csv` | CPQI × complaint quadrant assignment |
| `Table_15_Correlation_Validation.csv` | Correlation validation table |
| `Table_16_Complaint_Driver_Ranking.csv` | Ranked complaint drivers |
| `Table_17_Final_Utility_Action.csv` | Recommended utility actions |

### Cluster analysis — `s1_cluster.py` (Table 10C1–10C10)

| File | Description |
|---|---|
| `Table_10C1_Feeder_Feature_Table.csv` | Raw feeder feature table |
| `Table_10C2_Descriptive_Statistics.csv` | Descriptive statistics |
| `Table_10C3_Standardized_Dataset.csv` | Standardized feature dataset |
| `Table_10C4_KMeans_Model_Selection.csv` | Elbow + silhouette selection |
| `Table_10C5_Cluster_Membership.csv` | Feeder cluster membership |
| `Table_10C6_Cluster_Centroid.csv` | Cluster centroids |
| `Table_10C7_Cluster_Range.csv` | Cluster metric ranges |
| `Table_10C8_Cluster_Interpretation.csv` | Cluster interpretation labels |
| `Table_10C9_PCA_Explained_Variance.csv` | PCA explained variance |
| `Table_10C10_PCA_Loadings.csv` | PCA loadings |

### Load–Voltage–PF — `s2_loadvolt.py` (Table 10C11–10C12)

| File | Description |
|---|---|
| `Table_10C11_Load_Voltage_Sensitivity.csv` | Load→voltage sensitivity per feeder |
| `Table_10C12_Load_PF_Sensitivity.csv` | Load→PF sensitivity per feeder |

### Complaint validation — `s3_complaint.py` (Table 10C13–10C16)

| File | Description |
|---|---|
| `Table_10C13_Monthly_Complaint_Validation.csv` | Monthly complaint validation panel |
| `Table_10C14_Complaint_Correlation.csv` | Complaint ↔ metric correlations |
| `Table_10C15_Regression_Summary.csv` | Regression summary |
| `Table_10C16_Feature_Importance.csv` | Feature importance |

### Event study — `s4_event.py` (Table 10C17–10C19)

| File | Description |
|---|---|
| `Table_10C17_Event_Definition.csv` | Event-type definitions & thresholds |
| `Table_10C18_Event_Study_Summary.csv` | Event-study summary statistics |
| `Table_10C19_Complaint_Increase_Percentage.csv` | % complaint increase by event |

### Complaint hotspots — `s5_hotspot.py` (Table 10C20–10C22)

| File | Description |
|---|---|
| `Table_10C20_Hotspot_Classification.csv` | C1–C4 hotspot classification |
| `Table_10C21_Exceptional_Feeders.csv` | C1/C4 exceptional feeders (empty if none qualify) |
| `Table_10C22_Final_Validation_Evidence.csv` | Final validation evidence |

### Complaint embeddings & NLP — `s7_complaint_nlp.py` (Table C1–C5)

| File | Description |
|---|---|
| `Table_C01_Text_Cluster_Top_Terms.csv` | Top TF-IDF terms per text cluster |
| `Table_C02_Text_Cluster_Profile.csv` | Text-cluster size + dominant category |
| `Table_C03_Fault_Category_Counts.csv` | Fault-category counts |
| `Table_C04_Feeder_Category_Crosstab.csv` | Feeder × fault-category crosstab |
| `Table_C05_Numeric_Summary.csv` | Numeric complaint-feature summary |

---

## Notes & caveats

- **`Table_10C21_Exceptional_Feeders.csv` may be header-only.** It lists feeders
  in quadrants C1 (good PQ / high complaint) or C4 (poor PQ / low complaint). With
  the current V3 scores all six feeders fall in C2 or C3, so the table is empty
  by design — not a pipeline error.
- **Bangla text** in the NLP figures is rendered with the system **Bangla MN**
  font, auto-detected in `common.py` (falls back to Kohinoor Bangla / Noto Sans
  Bengali). Without a Bengali font, Bangla shows as boxes (□□).
- **Complaint free-text is templated** — only ~19 fixed templates (one per
  Fault Type/Subcategory) generate every complaint description. The NLP section
  therefore maps *templates* rather than producing a degenerate per-row text map.
- **UMAP / numba.** `umap-learn` depends on `numba` JIT, which deadlocks /
  SIGBUS-crashes on some filesystems. The pipeline defaults to **Spectral Embedding
  / Laplacian Eigenmaps** as a UMAP-style map. Set `USE_UMAP=1` (and
  `pip install umap-learn`) to use the real thing where supported.

## Data-quality notes

- The logger `..._Summary.csv` files duplicate 2024 values into 2025–2026; this
  pipeline ignores them and recomputes all aggregates from the raw 5-minute files.
- `Joydebpur-7 F5 … 2025-05.xlsx` is a truncated/corrupt extraction (1.3 KB) and
  is skipped automatically (that feeder uses 27 of 28 months).

---

## Reproducing from scratch (checklist)

1. `git clone <repo> && cd <repo>`
2. Place the datasets (see **Dataset setup**) or export `POWER_LOGGER_DIR` / `COMPLAINT_DIR`.
3. `python -m venv .venv && source .venv/bin/activate`
4. `pip install -r requirements.txt`
5. `python src/run_all.py --rebuild`
6. Confirm: `output/figures/` has **84 PNGs**, `output/tables/` has **44 CSVs**.
7. Spot-check `output/base/feeder_features.csv` for both composite columns:
   `Composite_Indicator_Percent` and `Composite_Indicator_Percent_Stability_Dominant`.

## Git ignore policy

Large inputs and rebuildable caches are excluded (see `.gitignore`):

- `Power Logger Data/`, `Only Complaint/`, `*.zip`
- `output/base/`, `output/.mplcache/`, `output/.numba_cache/`

Committed to the repo: all Python source, `docs/`, and rendered `output/figures/` +
`output/tables/` (84 + 44 files).
