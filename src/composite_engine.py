"""
Composite Power Quality Indicator (CPQI) engine.

Ports the methodology from "V3_Final PL Composite Indicator.ipynb":

  Feeder Composite Indicator = 0.25*Reliability + 0.25*Availability
                             + 0.25*Customer_Experience + 0.25*Stability

  Row-level CPQI (time series) = 0.75*mean(Reliability, Availability, CE)
                               + 0.25*Row_Stability

Pillars:
  - Reliability         (complaint data; IEEE/BERC threshold based)
  - Availability        (complaint data)
  - Customer Experience (complaint data)
  - Stability           (power-logger 5-min data)

The pillar formulae, thresholds and weights are reproduced verbatim from the
notebook; only the file I/O and feeder<->logger matching were re-architected to
run locally over the six feeder folders + two complaint workbooks.
"""

import os
import re
import glob
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ==================================================================
# FILE READER
# ==================================================================

def read_file(path):
    if path.lower().endswith(".csv"):
        df = pd.read_csv(path, low_memory=False)
    else:
        df = pd.read_excel(path, engine="openpyxl")
    df.columns = df.columns.astype(str).str.strip()
    df = df.loc[:, ~df.columns.duplicated()]
    return df


def read_logger(path):
    """Read a power-logger monthly file.

    These files carry a two-row header (grouped category row + real column
    names such as Date, Time, UA, UB, ...), so the real header is row index 1.
    """
    if path.lower().endswith(".csv"):
        df = pd.read_csv(path, header=1, low_memory=False)
    else:
        try:
            df = pd.read_excel(path, sheet_name="Data", header=1, engine="openpyxl")
        except Exception:
            df = pd.read_excel(path, header=1, engine="openpyxl")
    df.columns = df.columns.astype(str).str.strip()
    df = df.loc[:, ~df.columns.duplicated()]
    return df


def logger_month_files(folder):
    """All monthly logger files in a folder (summary files excluded)."""
    files = []
    for ext in ("*.csv", "*.xlsx", "*.xls"):
        files.extend(glob.glob(os.path.join(folder, ext)))
    files = [f for f in files
             if "summary" not in os.path.basename(f).lower()
             and not os.path.basename(f).startswith("~$")
             and not os.path.basename(f).startswith("._")]
    return sorted(files)


def month_from_filename(path):
    m = re.search(r"(20\d{2})[-_](\d{2})", os.path.basename(path))
    return f"{m.group(1)}-{m.group(2)}" if m else None


# ==================================================================
# SHARED HELPERS
# ==================================================================

def clamp_0_1(x):
    return np.clip(x, 0, 1)


def cost_normalize(series, threshold):
    series = pd.to_numeric(series, errors="coerce").fillna(0)
    return clamp_0_1(1 - series / threshold)


def benefit_normalize(series, threshold):
    series = pd.to_numeric(series, errors="coerce").fillna(0)
    return clamp_0_1(series / threshold)


def weighted_average(row, weights):
    score, total = 0.0, 0.0
    for col, w in weights.items():
        if col in row.index and pd.notna(row[col]):
            score += row[col] * w
            total += w
    return score / total if total > 0 else np.nan


def safe_divide(a, b):
    if b == 0 or pd.isna(b):
        return np.nan
    return a / b


def clamp_value(x, low=0.0, high=1.0):
    if pd.isna(x):
        return np.nan
    return max(low, min(high, x))


def threshold_cost_norm(x, threshold):
    if pd.isna(x) or pd.isna(threshold) or threshold == 0:
        return np.nan
    return clamp_value(1 - x / threshold)


def threshold_benefit_norm(x, threshold):
    if pd.isna(x) or pd.isna(threshold) or threshold == 0:
        return np.nan
    return clamp_value(x / threshold)


# ==================================================================
# COMPLAINT PREPROCESSING
# ==================================================================

SEVERITY_MAP = {"low": 1, "minor": 1, "medium": 2, "moderate": 2,
                "high": 3, "major": 3, "critical": 4, "severe": 4}

FAULT_MAP = {"Grid Failure": 5, "Transformer Fault": 4, "Feeder Trip": 3,
             "Line Fault": 3, "Cable Fault": 3, "Overload": 3, "Voltage Issue": 2,
             "Fuse Fault": 2, "Weather Fault": 2, "Lightning": 2, "Storm": 2,
             "Meter Fault": 1, "Connection Fault": 1, "Unknown": 1}

TECHNICAL_KEYWORDS = ["fault", "trip", "breaker", "transformer", "cable",
                      "feeder", "relay", "fuse", "line", "technical", "overload",
                      "short circuit", "earth fault", "conductor", "insulator"]


def _make_dt(df, date_col, time_col):
    if date_col in df.columns and time_col in df.columns:
        return pd.to_datetime(df[date_col].astype(str) + " " + df[time_col].astype(str),
                              errors="coerce")
    return pd.Series(pd.NaT, index=df.index)


def load_complaints(complaint_files):
    """Read + concatenate complaint workbooks and add all derived columns."""
    frames = [read_file(f) for f in complaint_files]
    df = pd.concat(frames, ignore_index=True)
    df.columns = df.columns.astype(str).str.strip()

    if "Affected Consumers " in df.columns:
        df.rename(columns={"Affected Consumers ": "Affected Consumers"}, inplace=True)

    df["Feeder Name"] = df.get("Feeder Name", "Unknown Feeder")
    df["Feeder Name"] = df["Feeder Name"].fillna("Unknown Feeder")

    for col in ["Interruption Duration (min)", "Resolve Duration",
                "Affected Consumers", "Load Affected (kW)"]:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    df["complaint_dt"] = _make_dt(df, "Complaint Date", "Complaint Time")
    df["shutdown_dt"] = _make_dt(df, "Shutdown Date", "Shutdown Time")
    df["restart_dt"] = _make_dt(df, "Restart Date", "Restart Time")

    df["Duration_min"] = (df["restart_dt"] - df["shutdown_dt"]).dt.total_seconds() / 60
    df["Duration_min"] = df["Duration_min"].fillna(df["Interruption Duration (min)"]).clip(lower=0)
    df["restore_min"] = (df["restart_dt"] - df["complaint_dt"]).dt.total_seconds() / 60
    df["restore_min"] = df["restore_min"].fillna(df["Resolve Duration"]).clip(lower=0)
    df["Duration_hr"] = df["Duration_min"] / 60
    df["restore_hr"] = df["restore_min"] / 60

    df["Detection_Delay_min"] = (df["shutdown_dt"] - df["complaint_dt"]).dt.total_seconds() / 60
    df["Detection_Delay_min"] = pd.to_numeric(df["Detection_Delay_min"], errors="coerce").fillna(0)
    df.loc[df["Detection_Delay_min"] < 0, "Detection_Delay_min"] = 0

    df["Year"] = df["complaint_dt"].dt.year
    df["Year"] = df["Year"].fillna(df["shutdown_dt"].dt.year).fillna(df["restart_dt"].dt.year)
    df["Month"] = df["complaint_dt"].dt.to_period("M").astype(str)

    for col in ["Severity Level", "Priority Level", "Affected Area", "Area Type",
                "Fault Category", "Fault Type", "Reason of Interruption", "Status"]:
        if col not in df.columns:
            df[col] = "Unknown"
        df[col] = df[col].astype(str).str.strip()

    df["Severity_Score"] = df["Severity Level"].astype(str).str.lower().map(SEVERITY_MAP).fillna(1)
    df["Severity Score"] = df["Severity_Score"]
    df["Fault Criticality"] = df["Fault Type"].astype(str).map(FAULT_MAP).fillna(1)

    def _is_tech(row):
        text = " ".join([str(row.get("Fault Category", "")), str(row.get("Fault Type", "")),
                         str(row.get("Reason of Interruption", ""))]).lower()
        return int(any(k in text for k in TECHNICAL_KEYWORDS))
    df["Technical_Failure_Flag"] = df.apply(_is_tech, axis=1)

    return df


# ==================================================================
# PILLAR 1 : RELIABILITY
# ==================================================================

RELIABILITY_THRESHOLDS = {"SAIFI": 10.0, "SAIDI": 600.0, "CAIDI": 120.0, "MAIFI": 5.0,
                          "LAMBDA": 1.0, "LAMBDA_E": 1.0, "P_E": 1.0,
                          "CONSUMER": 100.0, "LOAD": 100.0, "SEVERITY": 100.0, "FAULT": 100.0}

RELIABILITY_WEIGHTS = {"N_SAIDI": 0.20, "N_SAIFI": 0.18, "N_CAIDI": 0.10, "N_MAIFI": 0.07,
                       "N_lambda": 0.08, "N_lambda_e": 0.07, "N_p_e": 0.05,
                       "N_Consumer": 0.10, "N_Load": 0.05, "N_Severity": 0.05, "N_Fault": 0.05}

DUR_COL = "Interruption Duration (min)"
CONS_COL = "Affected Consumers"
LOAD_COL = "Load Affected (kW)"


def classify_reliability(s):
    if pd.isna(s):
        return "Insufficient Data"
    for t, lbl in [(90, "Excellent Reliability"), (80, "Very Good Reliability"),
                   (70, "Good Reliability"), (60, "Moderate Reliability"),
                   (50, "Weak Reliability")]:
        if s >= t:
            return lbl
    return "Critical Reliability"


def calculate_reliability(data, group_cols=("Feeder Name",)):
    group_cols = list(group_cols)
    results = []
    for keys, group in data.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        group = group.copy()

        if "complaint_dt" in group.columns and group["complaint_dt"].notna().any():
            obs_days = max((group["complaint_dt"].max() - group["complaint_dt"].min()).days + 1, 1)
        else:
            obs_days = 365
        T_min = obs_days * 24 * 60

        total_failures = len(group)
        total_duration = group[DUR_COL].sum()
        max_cons = group[CONS_COL].max() or 1
        max_load = group[LOAD_COL].max() or 1

        group["Interruption Type"] = np.where(group[DUR_COL] < 5, "Momentary", "Sustained")
        mom = group[group["Interruption Type"] == "Momentary"]
        sus = group[group["Interruption Type"] == "Sustained"]
        mom_ci = mom[CONS_COL].sum()
        sus_ci = sus[CONS_COL].sum()
        sus_cd = (sus[DUR_COL] * sus[CONS_COL]).sum()

        lambda_failure = total_failures / obs_days
        lambda_equipment = group.get("Equipment ID", pd.Series(index=group.index)).count() / obs_days
        MAIFI = mom_ci / max_cons
        SAIFI = sus_ci / max_cons
        SAIDI = sus_cd / max_cons
        CAIDI = SAIDI / SAIFI if SAIFI > 0 else 0

        # "Reason Category" is absent in the data -> dominant cause = Unknown (matches notebook)
        p_e = 1.0

        avail_rel = np.clip((1 - total_duration / T_min) * 100, 0, 100)
        consumer_score = np.clip((1 - (group[DUR_COL] * group[CONS_COL]).sum()
                                  / (T_min * max_cons)) * 100, 0, 100)
        load_score = np.clip((1 - (group[DUR_COL] * group[LOAD_COL]).sum()
                              / (T_min * max_load)) * 100, 0, 100)
        sev_max = group["Severity Score"].max() or 1
        severity_score = np.clip((1 - (group[DUR_COL] * group["Severity Score"]).sum()
                                  / (T_min * sev_max)) * 100, 0, 100)
        flt_max = group["Fault Criticality"].max() or 1
        fault_score = np.clip((1 - (group[DUR_COL] * group["Fault Criticality"]).sum()
                               / (T_min * flt_max)) * 100, 0, 100)

        results.append({**dict(zip(group_cols, keys)),
                        "Observation Days": obs_days, "Total Failures": total_failures,
                        "Total Outage Duration (min)": total_duration,
                        "lambda": lambda_failure, "lambda_e": lambda_equipment, "p_e": p_e,
                        "MAIFI": MAIFI, "SAIFI": SAIFI, "SAIDI_min": SAIDI,
                        "SAIDI_hr": SAIDI / 60, "CAIDI_min": CAIDI, "CAIDI_hr": CAIDI / 60,
                        "Availability Reliability (%)": avail_rel,
                        "Consumer Weighted Reliability (%)": consumer_score,
                        "Load Weighted Reliability (%)": load_score,
                        "Severity Weighted Reliability (%)": severity_score,
                        "Fault Criticality Reliability (%)": fault_score})

    r = pd.DataFrame(results)
    r["N_lambda"] = cost_normalize(r["lambda"], RELIABILITY_THRESHOLDS["LAMBDA"])
    r["N_lambda_e"] = cost_normalize(r["lambda_e"], RELIABILITY_THRESHOLDS["LAMBDA_E"])
    r["N_p_e"] = cost_normalize(r["p_e"], RELIABILITY_THRESHOLDS["P_E"])
    r["N_MAIFI"] = cost_normalize(r["MAIFI"], RELIABILITY_THRESHOLDS["MAIFI"])
    r["N_SAIFI"] = cost_normalize(r["SAIFI"], RELIABILITY_THRESHOLDS["SAIFI"])
    r["N_SAIDI"] = cost_normalize(r["SAIDI_min"], RELIABILITY_THRESHOLDS["SAIDI"])
    r["N_CAIDI"] = cost_normalize(r["CAIDI_min"], RELIABILITY_THRESHOLDS["CAIDI"])
    r["N_Consumer"] = benefit_normalize(r["Consumer Weighted Reliability (%)"], RELIABILITY_THRESHOLDS["CONSUMER"])
    r["N_Load"] = benefit_normalize(r["Load Weighted Reliability (%)"], RELIABILITY_THRESHOLDS["LOAD"])
    r["N_Severity"] = benefit_normalize(r["Severity Weighted Reliability (%)"], RELIABILITY_THRESHOLDS["SEVERITY"])
    r["N_Fault"] = benefit_normalize(r["Fault Criticality Reliability (%)"], RELIABILITY_THRESHOLDS["FAULT"])
    r["Reliability_Index"] = sum(r[c] * w for c, w in RELIABILITY_WEIGHTS.items())
    r["Reliability_Percent"] = r["Reliability_Index"] * 100
    r["Reliability_Class"] = r["Reliability_Percent"].apply(classify_reliability)
    return r


# ==================================================================
# PILLAR 2 : AVAILABILITY
# ==================================================================

NT = 5000      # total customers
LT = 5000      # total system load (kW)
T_YEAR = 8760  # hours / year

AVAILABILITY_THRESHOLDS = {"D_MAX": 8760, "MTTR_MAX": 24, "MTRS_MAX": 24, "MTBF_MAX": 8760,
                           "Ao_MAX": 1.0, "CAI_MAX": 1.0, "LAI_MAX": 1.0, "ENS_MAX": LT * T_YEAR}

AVAILABILITY_WEIGHTS = {"N_A": 0.15, "N_U": 0.10, "N_D": 0.10, "N_MTTR": 0.10, "N_MTRS": 0.10,
                        "N_MTBF": 0.10, "N_Ao": 0.10, "N_CAI": 0.10, "N_LAI": 0.10, "N_ENS": 0.05}


def availability_metrics(group):
    group = group.copy()
    N = len(group)
    valid = group.dropna(subset=["shutdown_dt", "restart_dt"])
    if len(valid) > 0:
        T_obs = (valid["restart_dt"].max() - valid["shutdown_dt"].min()).total_seconds() / 3600
    else:
        T_obs = T_YEAR
    if pd.isna(T_obs) or T_obs <= 0:
        T_obs = T_YEAR

    D = group["Duration_hr"].sum(skipna=True)
    U = max(T_obs - D, 0)
    MTTR = safe_divide(group["Duration_hr"].sum(skipna=True), N)
    MTRS = safe_divide(group["restore_hr"].sum(skipna=True), N)
    MTBF = safe_divide(U, N)
    Ao = MTBF / (MTBF + MTTR) if pd.notna(MTBF) and pd.notna(MTTR) and (MTBF + MTTR) > 0 else np.nan

    cust_outage = (group["Duration_hr"].fillna(0) * group["Affected Consumers"].fillna(0)).sum()
    cust_demand = NT * T_obs
    CAI = 1 - cust_outage / cust_demand if cust_demand > 0 else np.nan
    ENS = (group["Load Affected (kW)"].fillna(0) * group["Duration_hr"].fillna(0)).sum()
    E_total = LT * T_obs
    LAI = 1 - ENS / E_total if E_total > 0 else np.nan
    A = 1 - D / T_obs if T_obs > 0 else np.nan

    return pd.Series({"Number of Failures": N, "Observation Time T (hr)": T_obs,
                      "Total Outage Duration D (hr)": D, "Uptime U (hr)": U,
                      "Availability A = 1-D/T": A, "ASAI": safe_divide(U, T_obs),
                      "MTTR (hr)": MTTR, "MTRS (hr)": MTRS, "MTBF (hr)": MTBF,
                      "Operational Availability Ao": Ao, "CAI": CAI, "ENS (kWh)": ENS, "LAI": LAI})


def classify_availability(x):
    if pd.isna(x):
        return "Insufficient Data"
    for t, lbl in [(95, "Excellent Availability"), (90, "High Availability"),
                   (80, "Moderate Availability"), (60, "Low Availability")]:
        if x >= t:
            return lbl
    return "Critical Availability"


def apply_availability_normalization(res):
    res["N_A"] = res.apply(lambda r: threshold_cost_norm(r["Total Outage Duration D (hr)"], r["Observation Time T (hr)"]), axis=1)
    res["N_U"] = res.apply(lambda r: threshold_benefit_norm(r["Uptime U (hr)"], r["Observation Time T (hr)"]), axis=1)
    res["N_D"] = res["Total Outage Duration D (hr)"].apply(lambda x: threshold_cost_norm(x, AVAILABILITY_THRESHOLDS["D_MAX"]))
    res["N_MTTR"] = res["MTTR (hr)"].apply(lambda x: threshold_cost_norm(x, AVAILABILITY_THRESHOLDS["MTTR_MAX"]))
    res["N_MTRS"] = res["MTRS (hr)"].apply(lambda x: threshold_cost_norm(x, AVAILABILITY_THRESHOLDS["MTRS_MAX"]))
    res["N_MTBF"] = res["MTBF (hr)"].apply(lambda x: threshold_benefit_norm(x, AVAILABILITY_THRESHOLDS["MTBF_MAX"]))
    res["N_Ao"] = res["Operational Availability Ao"].apply(lambda x: threshold_benefit_norm(x, AVAILABILITY_THRESHOLDS["Ao_MAX"]))
    res["N_CAI"] = res["CAI"].apply(lambda x: threshold_benefit_norm(x, AVAILABILITY_THRESHOLDS["CAI_MAX"]))
    res["N_LAI"] = res["LAI"].apply(lambda x: threshold_benefit_norm(x, AVAILABILITY_THRESHOLDS["LAI_MAX"]))
    res["N_ENS"] = res["ENS (kWh)"].apply(lambda x: threshold_cost_norm(x, AVAILABILITY_THRESHOLDS["ENS_MAX"]))
    res["Composite_Availability_Index"] = res.apply(lambda row: weighted_average(row, AVAILABILITY_WEIGHTS), axis=1)
    res["Availability_Percent"] = res["Composite_Availability_Index"] * 100
    res["Availability_Class"] = res["Availability_Percent"].apply(classify_availability)
    return res


def calculate_availability(df):
    res = df.groupby("Feeder Name").apply(availability_metrics).reset_index()
    return apply_availability_normalization(res)


# ==================================================================
# PILLAR 3 : CUSTOMER EXPERIENCE
# ==================================================================

CE_THRESHOLDS = {"SAIFI_CIFI": 10, "SAIDI_CIDI": 600, "CAIDI": 120, "SRT": 120, "DDI": 30,
                 "CIM": 1000, "LIM": 1000, "CRE": 1.0, "OSI": 500000, "TFER": 0.10, "SSII": 1.0}

CE_WEIGHTS = {"N_SAIFI_CIFI": 0.15, "N_SAIDI_CIDI": 0.15, "N_CAIDI": 0.10, "N_SRT": 0.10,
              "N_DDI": 0.07, "N_CIM": 0.10, "N_LIM": 0.08, "N_CRE": 0.10, "N_OSI": 0.07,
              "N_TFER": 0.04, "N_SSII": 0.04}


def _ce_cost(series, thr):
    s = pd.to_numeric(series, errors="coerce").fillna(0)
    return pd.Series(1.0, index=s.index) if thr == 0 else (1 - s / thr).clip(0, 1)


def _ce_benefit(series, thr):
    s = pd.to_numeric(series, errors="coerce").fillna(0)
    return pd.Series(1.0, index=s.index) if thr == 0 else (s / thr).clip(0, 1)


def classify_customer_experience(s):
    if pd.isna(s):
        return "Insufficient Data"
    for t, lbl in [(90, "Excellent Customer Experience"), (75, "Good Customer Experience"),
                   (60, "Moderate Customer Experience"), (40, "Weak Customer Experience")]:
        if s >= t:
            return lbl
    return "Critical Customer Experience"


def customer_experience_metrics(g):
    g = g.copy()
    total = len(g)
    complaint_count = g["Complaint ID"].nunique(dropna=True) if "Complaint ID" in g.columns else total
    ticket_count = g["Ticket Number"].nunique(dropna=True) if "Ticket Number" in g.columns else total
    t_start, t_end = g["complaint_dt"].min(), g["restart_dt"].max()
    Tobs = (t_end - t_start).total_seconds() / 3600 if pd.notna(t_start) and pd.notna(t_end) and t_end > t_start else np.nan

    aff = g["Affected Consumers"].sum()
    load = g["Load Affected (kW)"].sum()
    SAIFI_CIFI = aff / complaint_count if complaint_count > 0 else np.nan
    SAIDI_CIDI = (g["Interruption Duration (min)"] * g["Affected Consumers"]).sum() / aff if aff > 0 else np.nan
    CAIDI = SAIDI_CIDI / SAIFI_CIFI if pd.notna(SAIDI_CIDI) and pd.notna(SAIFI_CIFI) and SAIFI_CIFI > 0 else np.nan
    SRT = g["Interruption Duration (min)"].mean()
    DDI = g["Detection_Delay_min"].mean()
    CIM = aff / total if total > 0 else np.nan
    LIM = load / total if total > 0 else np.nan
    resolved = g["Status"].astype(str).str.lower().isin(["closed", "resolved", "completed", "done", "solved"]).mean()
    mean_resolve = g["Resolve Duration"].mean()
    CRE = resolved / (1 + mean_resolve / 60) if pd.notna(resolved) and pd.notna(mean_resolve) else np.nan
    OSI = (g["Severity_Score"] * g["Interruption Duration (min)"] * g["Affected Consumers"] * g["Load Affected (kW)"]).sum() / total if total > 0 else np.nan
    TFER = g["Technical_Failure_Flag"].sum() / Tobs if pd.notna(Tobs) and Tobs > 0 else np.nan
    areas = g["Affected Area"].replace("nan", np.nan).replace("Unknown", np.nan).dropna().nunique() if "Affected Area" in g.columns else 0
    SSII = areas / complaint_count if complaint_count > 0 else np.nan

    return pd.Series({"Complaint_Count": complaint_count, "Ticket_Count": ticket_count,
                      "Observation_Time_hr": Tobs, "SAIFI_CIFI": SAIFI_CIFI, "SAIDI_CIDI_min": SAIDI_CIDI,
                      "CAIDI_min": CAIDI, "SRT_min": SRT, "DDI_min": DDI, "CIM": CIM, "LIM_kW": LIM,
                      "CRE": CRE, "OSI": OSI, "TFER": TFER, "SSII": SSII,
                      "Total_Affected_Consumers": aff, "Total_Load_Affected_kW": load})


def apply_customer_experience_normalization(res):
    res["N_SAIFI_CIFI"] = _ce_cost(res["SAIFI_CIFI"], CE_THRESHOLDS["SAIFI_CIFI"])
    res["N_SAIDI_CIDI"] = _ce_cost(res["SAIDI_CIDI_min"], CE_THRESHOLDS["SAIDI_CIDI"])
    res["N_CAIDI"] = _ce_cost(res["CAIDI_min"], CE_THRESHOLDS["CAIDI"])
    res["N_SRT"] = _ce_cost(res["SRT_min"], CE_THRESHOLDS["SRT"])
    res["N_DDI"] = _ce_cost(res["DDI_min"], CE_THRESHOLDS["DDI"])
    res["N_CIM"] = _ce_cost(res["CIM"], CE_THRESHOLDS["CIM"])
    res["N_LIM"] = _ce_cost(res["LIM_kW"], CE_THRESHOLDS["LIM"])
    res["N_OSI"] = _ce_cost(res["OSI"], CE_THRESHOLDS["OSI"])
    res["N_TFER"] = _ce_cost(res["TFER"], CE_THRESHOLDS["TFER"])
    res["N_SSII"] = _ce_cost(res["SSII"], CE_THRESHOLDS["SSII"])
    res["N_CRE"] = _ce_benefit(res["CRE"], CE_THRESHOLDS["CRE"])
    res["Customer_Experience_Index"] = sum(res[c] * w for c, w in CE_WEIGHTS.items())
    res["Customer_Experience_Percent"] = res["Customer_Experience_Index"] * 100
    res["Customer_Experience_Class"] = res["Customer_Experience_Percent"].apply(classify_customer_experience)
    return res


def calculate_customer_experience(df):
    res = df.groupby("Feeder Name", dropna=False).apply(customer_experience_metrics).reset_index()
    return apply_customer_experience_normalization(res)


# ==================================================================
# PILLAR 4 : STABILITY  (power-logger 5-min data)
# ==================================================================

V_NOMINAL, V_DEV = 63.5, 0.10 * 63.5
F_NOMINAL, F_DEV = 50.0, 0.5
PF_TARGET = 0.95
THDV_MAX, THDI_MAX = 5.0, 8.0
VUF_MAX, CUF_MAX = 0.05, 0.10
ROCOF_MAX = 0.20
Q_RATIO_MAX, Q_FACTOR_MAX = 0.50, 0.50
EP_UNBALANCE_MAX, ES_UNBALANCE_MAX = 0.10, 0.10


def _to_num(x):
    return pd.to_numeric(x, errors="coerce")


def _clamp(x, low=0.0, high=1.0):
    if isinstance(x, pd.Series):
        return x.clip(lower=low, upper=high)
    return pd.Series(x).clip(lower=low, upper=high)


def _sdiv(a, b, default=0.0):
    a, b = _to_num(a), _to_num(b)
    out = a / b.replace(0, np.nan)
    return out.replace([np.inf, -np.inf], np.nan).fillna(default)


def stability_components(log):
    """Compute per-row stability composites for one logger DataFrame.

    Returns the same DataFrame with the six composite columns and the final
    composite stability added. Faithful port of calculate_logger_stability.
    """
    log = log.copy()
    log.columns = log.columns.astype(str).str.strip()
    log = log.loc[:, ~log.columns.duplicated()]
    for c in log.columns:
        if c not in ["Date", "Time", "Timestamp", "DateTime", "Time Stamp"]:
            log[c] = pd.to_numeric(log[c], errors="coerce")

    def cost_norm(x, xmax):
        x = _to_num(x).abs()
        if xmax is None or pd.isna(xmax) or xmax == 0:
            xmax = x.max()
        if pd.isna(xmax) or xmax == 0:
            return pd.Series(1.0, index=log.index)
        return _clamp(1 - x / xmax)

    def benefit_norm(x, xmax):
        x = _to_num(x).abs()
        if xmax is None or pd.isna(xmax) or xmax == 0:
            xmax = x.max()
        if pd.isna(xmax) or xmax == 0:
            return pd.Series(0.0, index=log.index)
        return _clamp(x / xmax)

    def nominal_norm(x, nominal, dev):
        return _clamp(1 - abs(_to_num(x) - nominal) / dev)

    def wsum(data, weights):
        cols = [c for c in weights if c in data.columns and data[c].notna().sum() > 0]
        tw = sum(weights[c] for c in cols)
        if tw == 0:
            return pd.Series(np.nan, index=data.index)
        score = pd.Series(0.0, index=data.index)
        for c in cols:
            score += data[c].fillna(0) * weights[c] / tw
        return _clamp(score)

    # timestamp
    time_col = None
    if all(c in log.columns for c in ["Date", "Time"]):
        log["Timestamp"] = pd.to_datetime(log["Date"].astype(str) + " " + log["Time"].astype(str), errors="coerce")
        time_col = "Timestamp"
        log = log.sort_values(time_col).reset_index(drop=True)

    # ---------------- Voltage ----------------
    vcols = [c for c in ["UA", "UB", "UC"] if c in log.columns]
    if len(vcols) == 3:
        vd = log[vcols].apply(_to_num)
        log["V_mean"] = vd.mean(axis=1); log["V_max"] = vd.max(axis=1); log["V_min"] = vd.min(axis=1)
        log["Voltage_Variability"] = vd.std(axis=1, ddof=0)
        log["VUF"] = (vd.sub(log["V_mean"], axis=0).abs().max(axis=1) / log["V_mean"].replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    elif "UAvg" in log.columns:
        log["V_mean"] = _to_num(log["UAvg"]); log["V_max"] = log["V_mean"]; log["V_min"] = log["V_mean"]
        log["Voltage_Variability"] = 0.0; log["VUF"] = 0.0
    else:
        for c in ["V_mean", "V_max", "V_min", "Voltage_Variability", "VUF"]:
            log[c] = np.nan
    log["Voltage_Deviation"] = abs(log["V_mean"] - V_NOMINAL) / V_NOMINAL
    log["SagSeverity"] = np.where(log["V_min"] < V_NOMINAL - V_DEV, (V_NOMINAL - log["V_min"]) / V_NOMINAL, 0.0)
    log["SwellSeverity"] = np.where(log["V_max"] > V_NOMINAL + V_DEV, (log["V_max"] - V_NOMINAL) / V_NOMINAL, 0.0)
    log["Sustained_Interruption"] = np.where(log["V_mean"] < 0.10 * V_NOMINAL, 1.0, 0.0)
    if "UTHAvg" in log.columns:
        log["THDv"] = _to_num(log["UTHAvg"])
    elif all(c in log.columns for c in ["UTHA", "UTHB", "UTHC"]):
        log["THDv"] = log[["UTHA", "UTHB", "UTHC"]].apply(_to_num).mean(axis=1)
    else:
        log["THDv"] = 0.0
    log["VSI"] = _clamp(1 - ((log["V_max"] - log["V_min"]) / V_NOMINAL))
    log["Voltage_Compliance_Flag"] = ((log["V_mean"] >= V_NOMINAL - V_DEV) & (log["V_mean"] <= V_NOMINAL + V_DEV)).astype(int)
    log["VCR"] = log["Voltage_Compliance_Flag"].expanding().mean() * 100
    log["NV"] = nominal_norm(log["V_mean"], V_NOMINAL, V_DEV)
    log["NVD"] = cost_norm(log["Voltage_Deviation"], log["Voltage_Deviation"].max())
    log["NSag"] = cost_norm(log["SagSeverity"], log["SagSeverity"].max())
    log["NSwell"] = cost_norm(log["SwellSeverity"], log["SwellSeverity"].max())
    log["NSI"] = cost_norm(log["Sustained_Interruption"], 1.0)
    log["NVUF"] = cost_norm(log["VUF"], VUF_MAX)
    log["NVvar"] = cost_norm(log["Voltage_Variability"], log["Voltage_Variability"].max())
    log["NTHDv"] = cost_norm(log["THDv"], THDV_MAX)
    log["NVSI"] = benefit_norm(log["VSI"], 1.0)
    log["NVCR"] = _clamp(log["VCR"] / 100)
    log["Voltage_Composite"] = wsum(log, {"NV": 0.15, "NVD": 0.10, "NSag": 0.10, "NSwell": 0.10,
                                          "NSI": 0.10, "NVUF": 0.10, "NVvar": 0.08, "NTHDv": 0.12,
                                          "NVSI": 0.08, "NVCR": 0.07})

    # ---------------- Current ----------------
    ccols = [c for c in ["IA", "IB", "IC"] if c in log.columns]
    if len(ccols) == 3:
        cd = log[ccols].apply(_to_num)
        log["I_mean"] = cd.mean(axis=1); log["Current_Variability"] = cd.std(axis=1, ddof=0)
        log["CUF"] = (cd.sub(log["I_mean"], axis=0).abs().max(axis=1) / log["I_mean"].replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    elif "IAvg" in log.columns:
        log["I_mean"] = _to_num(log["IAvg"]); log["Current_Variability"] = 0.0; log["CUF"] = 0.0
    else:
        for c in ["I_mean", "Current_Variability", "CUF"]:
            log[c] = np.nan
    log["Neutral_Current"] = _to_num(log["IN"]).abs() if "IN" in log.columns else 0.0
    if "ITHAvg" in log.columns:
        log["THDi"] = _to_num(log["ITHAvg"])
    elif all(c in log.columns for c in ["ITHA", "ITHB", "ITHC"]):
        log["THDi"] = log[["ITHA", "ITHB", "ITHC"]].apply(_to_num).mean(axis=1)
    else:
        log["THDi"] = 0.0
    hcols = [c for c in log.columns if c.startswith(("ITHX", "ITHY", "ITHZ", "ITHV", "ITHW"))]
    log["Harmonic_Current"] = log[hcols].apply(_to_num).mean(axis=1) if hcols else log["THDi"]
    log["NI"] = cost_norm(log["I_mean"], log["I_mean"].max())
    log["NCUF"] = cost_norm(log["CUF"], CUF_MAX)
    log["NIN"] = cost_norm(log["Neutral_Current"], log["Neutral_Current"].max())
    log["NTHDi"] = cost_norm(log["THDi"], THDI_MAX)
    log["NIh"] = cost_norm(log["Harmonic_Current"], log["Harmonic_Current"].max())
    log["NIvar"] = cost_norm(log["Current_Variability"], log["Current_Variability"].max())
    log["Current_Composite"] = wsum(log, {"NI": 0.18, "NCUF": 0.18, "NIN": 0.16, "NTHDi": 0.22,
                                          "NIh": 0.16, "NIvar": 0.10})

    # ---------------- Frequency ----------------
    fcols = [c for c in ["FA", "FB", "FC"] if c in log.columns]
    if len(fcols) == 3:
        fd = log[fcols].apply(_to_num)
        log["F_mean"] = fd.mean(axis=1); log["F_max"] = fd.max(axis=1); log["F_min"] = fd.min(axis=1)
        log["Frequency_Variability"] = fd.std(axis=1, ddof=0)
    elif "FAvg" in log.columns:
        log["F_mean"] = _to_num(log["FAvg"]); log["F_max"] = log["F_mean"]; log["F_min"] = log["F_mean"]
        log["Frequency_Variability"] = 0.0
    else:
        for c in ["F_mean", "F_max", "F_min", "Frequency_Variability"]:
            log[c] = np.nan
    log["Frequency_Deviation"] = abs(log["F_mean"] - F_NOMINAL)
    log["Frequency_Swing"] = log["F_max"] - log["F_min"]
    if time_col is not None:
        dt = log[time_col].diff().dt.total_seconds()
        log["RoCoF"] = (log["F_mean"].diff() / dt.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0).abs()
    else:
        log["RoCoF"] = 0.0
    log["Over_Frequency_Event"] = np.where(log["F_mean"] > F_NOMINAL + F_DEV, 1.0, 0.0)
    log["Under_Frequency_Event"] = np.where(log["F_mean"] < F_NOMINAL - F_DEV, 1.0, 0.0)
    log["FES"] = (log["Frequency_Deviation"] / F_DEV + log["RoCoF"] / ROCOF_MAX) / 2
    log["FSI"] = _clamp(1 - (0.40 * log["Frequency_Deviation"] / F_DEV + 0.30 * log["RoCoF"] / ROCOF_MAX
                             + 0.30 * log["Frequency_Swing"] / max(log["Frequency_Swing"].max(), 1)))
    log["Nf"] = nominal_norm(log["F_mean"], F_NOMINAL, F_DEV)
    log["NDelta_f"] = cost_norm(log["Frequency_Deviation"], F_DEV)
    log["Nfvar"] = cost_norm(log["Frequency_Variability"], log["Frequency_Variability"].max())
    log["NRoCoF"] = cost_norm(log["RoCoF"], ROCOF_MAX)
    log["NFswing"] = cost_norm(log["Frequency_Swing"], log["Frequency_Swing"].max())
    log["NFES"] = cost_norm(log["FES"], 1.0)
    log["NOF"] = cost_norm(log["Over_Frequency_Event"], 1.0)
    log["NUF"] = cost_norm(log["Under_Frequency_Event"], 1.0)
    log["NFSI"] = benefit_norm(log["FSI"], 1.0)
    log["Frequency_Composite"] = wsum(log, {"Nf": 0.16, "NDelta_f": 0.14, "Nfvar": 0.10, "NRoCoF": 0.14,
                                            "NFswing": 0.10, "NFES": 0.12, "NOF": 0.08, "NUF": 0.08, "NFSI": 0.08})

    # ---------------- Power Factor ----------------
    pcols = [c for c in ["PFA", "PFB", "PFC"] if c in log.columns]
    if len(pcols) == 3:
        pd_ = log[pcols].apply(_to_num).abs()
        log["PF_mean"] = pd_.mean(axis=1); log["PF_std"] = pd_.std(axis=1, ddof=0)
        log["PF_unbalance"] = (pd_.sub(log["PF_mean"], axis=0).abs().max(axis=1) / log["PF_mean"].replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    elif "PFAvg" in log.columns:
        log["PF_mean"] = _to_num(log["PFAvg"]).abs(); log["PF_std"] = 0.0; log["PF_unbalance"] = 0.0
    elif all(c in log.columns for c in ["PSum", "SSum"]):
        log["PF_mean"] = _sdiv(log["PSum"].abs(), log["SSum"].abs()); log["PF_std"] = 0.0; log["PF_unbalance"] = 0.0
    else:
        for c in ["PF_mean", "PF_std", "PF_unbalance"]:
            log[c] = np.nan
    log["PF_deviation"] = abs(PF_TARGET - log["PF_mean"])
    if all(c in log.columns for c in ["PSum", "SSum"]):
        log["PF_calc"] = _sdiv(log["PSum"].abs(), log["SSum"].abs()); log["P_ratio"] = log["PF_calc"]
    else:
        log["PF_calc"] = log["PF_mean"]; log["P_ratio"] = log["PF_mean"]
    log["Q_ratio"] = _sdiv(log["QSum"].abs(), log["SSum"].abs()) if all(c in log.columns for c in ["QSum", "SSum"]) else 0.0
    log["Q_factor"] = _sdiv(log["QSum"].abs(), log["PSum"].abs()) if all(c in log.columns for c in ["QSum", "PSum"]) else 0.0
    log["NPF"] = benefit_norm(log["PF_mean"], PF_TARGET)
    log["NPF_dev"] = cost_norm(log["PF_deviation"], 1 - PF_TARGET)
    log["NPF_unbalance"] = cost_norm(log["PF_unbalance"], 0.10)
    log["NPF_std"] = cost_norm(log["PF_std"], 0.05)
    log["NPF_calc"] = benefit_norm(log["PF_calc"], PF_TARGET)
    log["NP_ratio"] = benefit_norm(log["P_ratio"], 1.0)
    log["NQ_ratio"] = cost_norm(log["Q_ratio"], Q_RATIO_MAX)
    log["NQ_factor"] = cost_norm(log["Q_factor"], Q_FACTOR_MAX)
    log["Power_Factor_Composite"] = wsum(log, {"NPF": 0.20, "NPF_dev": 0.15, "NPF_unbalance": 0.15,
                                               "NPF_std": 0.10, "NPF_calc": 0.15, "NP_ratio": 0.10,
                                               "NQ_ratio": 0.10, "NQ_factor": 0.05})

    # ---------------- Load ----------------
    if all(c in log.columns for c in ["PA", "PB", "PC"]):
        p = log[["PA", "PB", "PC"]].apply(_to_num).abs()
        log["Active_Power"] = p.sum(axis=1); log["Load_Variability"] = p.std(axis=1, ddof=0)
        log["Load_Unbalance"] = (p.sub(p.mean(axis=1), axis=0).abs().max(axis=1) / p.mean(axis=1).replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    elif "PSum" in log.columns:
        log["Active_Power"] = _to_num(log["PSum"]).abs()
        log["Load_Variability"] = log["Active_Power"].rolling(3, min_periods=1).std().fillna(0.0)
        log["Load_Unbalance"] = 0.0
    else:
        for c in ["Active_Power", "Load_Variability", "Load_Unbalance"]:
            log[c] = np.nan
    log["Reactive_Power"] = _to_num(log["QSum"]).abs() if "QSum" in log.columns else 0.0
    log["Apparent_Power"] = _to_num(log["SSum"]).abs() if "SSum" in log.columns else log["Active_Power"]
    log["NP"] = cost_norm(log["Active_Power"], log["Active_Power"].max())
    log["NQ"] = cost_norm(log["Reactive_Power"], log["Reactive_Power"].max())
    log["NS"] = cost_norm(log["Apparent_Power"], log["Apparent_Power"].max())
    log["NLV"] = cost_norm(log["Load_Variability"], log["Load_Variability"].max())
    log["NLU"] = cost_norm(log["Load_Unbalance"], log["Load_Unbalance"].max())
    log["Load_Composite"] = wsum(log, {"NP": 0.28, "NQ": 0.22, "NS": 0.25, "NLV": 0.15, "NLU": 0.10})

    # ---------------- Energy ----------------
    log["EP_total"] = _to_num(log["EPSum"]).abs() if "EPSum" in log.columns else np.nan
    log["EQ_total"] = _to_num(log["EQSum"]).abs() if "EQSum" in log.columns else 0.0
    log["ES_total"] = _to_num(log["ESSum"]).abs() if "ESSum" in log.columns else log["EP_total"]
    log["EP_to_ES"] = _sdiv(log["EP_total"], log["ES_total"])
    log["EQ_to_ES"] = _sdiv(log["EQ_total"], log["ES_total"])
    log["EQ_to_EP"] = _sdiv(log["EQ_total"], log["EP_total"])
    if all(c in log.columns for c in ["EPA", "EPB", "EPC"]):
        ep = log[["EPA", "EPB", "EPC"]].apply(_to_num).abs(); epm = ep.mean(axis=1)
        log["EP_unbalance"] = (ep.sub(epm, axis=0).abs().max(axis=1) / epm.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    else:
        log["EP_unbalance"] = 0.0
    if all(c in log.columns for c in ["ESA", "ESB", "ESC"]):
        es = log[["ESA", "ESB", "ESC"]].apply(_to_num).abs(); esm = es.mean(axis=1)
        log["ES_unbalance"] = (es.sub(esm, axis=0).abs().max(axis=1) / esm.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    else:
        log["ES_unbalance"] = 0.0
    log["Energy_Not_Supplied"] = abs(log["ES_total"] - log["EP_total"])
    log["NEP_to_ES"] = benefit_norm(log["EP_to_ES"], 1.0)
    log["NEQ_to_ES"] = cost_norm(log["EQ_to_ES"], Q_RATIO_MAX)
    log["NEQ_to_EP"] = cost_norm(log["EQ_to_EP"], Q_RATIO_MAX)
    log["NEP_unbalance"] = cost_norm(log["EP_unbalance"], EP_UNBALANCE_MAX)
    log["NES_unbalance"] = cost_norm(log["ES_unbalance"], ES_UNBALANCE_MAX)
    log["NENS"] = cost_norm(log["Energy_Not_Supplied"], log["Energy_Not_Supplied"].max())
    log["Energy_Composite"] = wsum(log, {"NEP_to_ES": 0.25, "NEQ_to_ES": 0.18, "NEQ_to_EP": 0.18,
                                         "NEP_unbalance": 0.14, "NES_unbalance": 0.10, "NENS": 0.15})

    # ---------------- Final stability ----------------
    log["Final_Composite_Stability_Index"] = wsum(log, {"Voltage_Composite": 0.25, "Current_Composite": 0.20,
                                                         "Frequency_Composite": 0.20, "Power_Factor_Composite": 0.15,
                                                         "Load_Composite": 0.10, "Energy_Composite": 0.10})
    log["Final_Composite_Stability_Percent"] = log["Final_Composite_Stability_Index"] * 100

    # Row-level stability used for time-series CPQI (notebook cell 6 weighting)
    log["Row_Stability_Percent"] = (0.35 * log["NV"].fillna(0) +
                                    0.20 * log["Nf"].fillna(0) +
                                    0.20 * log["NPF"].fillna(0) +
                                    0.15 * log["NTHDv"].fillna(0) +
                                    0.10 * log["NP"].fillna(0)) * 100
    return log


def _mean_pct(series):
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).mean() * 100
