"""
Build the base datasets that every figure/table script consumes.

Outputs (output/base/):
  complaints_clean.csv      cleaned + enriched complaint rows
  reliability.csv           per-feeder reliability pillar (all sub-metrics)
  availability.csv          per-feeder availability pillar
  customer_experience.csv   per-feeder customer-experience pillar
  feeder_features.csv       master per-feeder table (4 pillars + composite + PQ means + complaints)
  monthly_panel.csv         feeder x month panel (PQ means, stability, CPQI, complaints)
  daily_panel.csv           feeder x day panel (CPQI, event counts, complaints) for event study

Run:  python src/build_base.py
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config as C
import composite_engine as E


def feeder_monthly_and_daily(feeder_name, base_score):
    """Aggregate one feeder's logger months into monthly + daily panels."""
    folder = C.logger_folder_path(feeder_name)
    files = E.logger_month_files(folder)
    monthly_rows, daily_frames = [], []
    feeder_stability_acc = []

    skipped = []
    for f in files:
        month = E.month_from_filename(f)
        try:
            log = E.read_logger(f)
        except Exception as exc:
            skipped.append((os.path.basename(f), type(exc).__name__))
            continue
        if log.empty or "UAvg" not in log.columns and "UA" not in log.columns:
            skipped.append((os.path.basename(f), "no_data"))
            continue
        log = E.stability_components(log)

        if "Timestamp" in log.columns:
            ts = log["Timestamp"]
        else:
            ts = pd.to_datetime(log.get("Date"), errors="coerce")
        log["Date_only"] = pd.to_datetime(ts, errors="coerce").dt.date

        log["CPQI_Percent"] = (0.75 * base_score + 0.25 * log["Row_Stability_Percent"]).clip(0, 100)

        v_comp = log["Voltage_Compliance_Flag"].mean() * 100 if "Voltage_Compliance_Flag" in log else np.nan
        outage_events = int((log["V_mean"] < 0.10 * E.V_NOMINAL).sum())
        sag_events = int((log["V_min"] < E.V_NOMINAL - E.V_DEV).sum())
        lowpf_events = int((log["PF_mean"] < 0.85).sum())

        feeder_stability_acc.append(log["Final_Composite_Stability_Percent"])

        monthly_rows.append({
            "Feeder Name": feeder_name, "Month": month, "Rows": len(log),
            "UAvg_mean": log["V_mean"].mean(),
            "Voltage_Compliance_pct": v_comp,
            "IAvg_mean": log["I_mean"].mean(),
            "PF_mean": log["PF_mean"].mean(),
            "THDv_mean": log["THDv"].mean(),
            "THDi_mean": log["THDi"].mean(),
            "ActivePower_mean": log["Active_Power"].mean(),
            "Stability_Percent": log["Final_Composite_Stability_Percent"].mean(),
            "CPQI_mean": log["CPQI_Percent"].mean(),
            "CPQI_min": log["CPQI_Percent"].min(),
            "Outage_events": outage_events,
            "Sag_events": sag_events,
            "LowPF_events": lowpf_events,
        })

        d = log.groupby("Date_only").agg(
            CPQI_mean=("CPQI_Percent", "mean"),
            CPQI_min=("CPQI_Percent", "min"),
            UAvg_mean=("V_mean", "mean"),
            PF_mean=("PF_mean", "mean"),
            THDv_mean=("THDv", "mean"),
            Stability_Percent=("Final_Composite_Stability_Percent", "mean"),
        ).reset_index()
        d["Outage_events"] = log.groupby("Date_only").apply(
            lambda x: int((x["V_mean"] < 0.10 * E.V_NOMINAL).sum())).values
        d["Sag_events"] = log.groupby("Date_only").apply(
            lambda x: int((x["V_min"] < E.V_NOMINAL - E.V_DEV).sum())).values
        d["LowPF_events"] = log.groupby("Date_only").apply(
            lambda x: int((x["PF_mean"] < 0.85).sum())).values
        d["Feeder Name"] = feeder_name
        daily_frames.append(d)

    monthly = pd.DataFrame(monthly_rows)
    daily = pd.concat(daily_frames, ignore_index=True) if daily_frames else pd.DataFrame()
    stability_overall = pd.concat(feeder_stability_acc).mean() if feeder_stability_acc else np.nan
    if skipped:
        print(f"      [skipped {len(skipped)} unreadable file(s): "
              + ", ".join(f'{n} ({why})' for n, why in skipped) + "]")
    return monthly, daily, stability_overall


def main():
    print("=" * 70)
    print("Loading complaints ...")
    cdf = E.load_complaints(C.COMPLAINT_FILES)
    cdf.to_csv(os.path.join(C.BASE_DIR, "complaints_clean.csv"), index=False)
    print("  complaints:", cdf.shape)

    # restrict to the six registry feeders
    keep = list(C.FEEDERS.keys())
    cdf6 = cdf[cdf["Feeder Name"].isin(keep)].copy()
    print("  registry-feeder complaints:", cdf6.shape)

    print("Pillar 1: Reliability ...")
    rel = E.calculate_reliability(cdf6[cdf6["Affected Consumers"] > 0], ["Feeder Name"])
    rel.to_csv(os.path.join(C.BASE_DIR, "reliability.csv"), index=False)

    print("Pillar 2: Availability ...")
    avail = E.calculate_availability(cdf6)
    avail.to_csv(os.path.join(C.BASE_DIR, "availability.csv"), index=False)

    print("Pillar 3: Customer Experience ...")
    ce = E.calculate_customer_experience(cdf6)
    ce.to_csv(os.path.join(C.BASE_DIR, "customer_experience.csv"), index=False)

    pillars = (rel[["Feeder Name", "Reliability_Percent"]]
               .merge(avail[["Feeder Name", "Availability_Percent"]], on="Feeder Name", how="outer")
               .merge(ce[["Feeder Name", "Customer_Experience_Percent"]], on="Feeder Name", how="outer"))

    print("Pillar 4: Stability + monthly/daily panels (per feeder) ...")
    all_monthly, all_daily, feat_rows = [], [], []
    for feeder in keep:
        base_score = pillars.loc[pillars["Feeder Name"] == feeder,
                                 ["Reliability_Percent", "Availability_Percent",
                                  "Customer_Experience_Percent"]].mean(axis=1)
        base_score = float(base_score.iloc[0]) if len(base_score) else np.nan
        monthly, daily, stab = feeder_monthly_and_daily(feeder, base_score)
        all_monthly.append(monthly)
        all_daily.append(daily)
        feat_rows.append({"Feeder Name": feeder, "Stability_Percent": stab,
                          "base_score": base_score})
        print(f"    {feeder:28s} stability={stab:5.1f}  months={len(monthly)}")

    monthly_panel = pd.concat(all_monthly, ignore_index=True)
    daily_panel = pd.concat(all_daily, ignore_index=True)
    stab_df = pd.DataFrame(feat_rows)

    # ---- monthly complaints per feeder ----
    cdf6["Month"] = pd.to_datetime(cdf6["complaint_dt"], errors="coerce").dt.to_period("M").astype(str)
    mcompl = cdf6.groupby(["Feeder Name", "Month"]).size().reset_index(name="Complaints")
    monthly_panel = monthly_panel.merge(mcompl, on=["Feeder Name", "Month"], how="left")
    monthly_panel["Complaints"] = monthly_panel["Complaints"].fillna(0).astype(int)

    # ---- daily complaints per feeder ----
    cdf6["Date_only"] = pd.to_datetime(cdf6["complaint_dt"], errors="coerce").dt.date
    dcompl = cdf6.groupby(["Feeder Name", "Date_only"]).size().reset_index(name="Complaints")
    daily_panel = daily_panel.merge(dcompl, on=["Feeder Name", "Date_only"], how="left")
    daily_panel["Complaints"] = daily_panel["Complaints"].fillna(0).astype(int)

    monthly_panel.to_csv(os.path.join(C.BASE_DIR, "monthly_panel.csv"), index=False)
    daily_panel.to_csv(os.path.join(C.BASE_DIR, "daily_panel.csv"), index=False)

    # ---- master feeder feature table ----
    feat = pillars.merge(stab_df, on="Feeder Name", how="left")

    pillar_cols = ["Reliability_Percent", "Availability_Percent",
                     "Customer_Experience_Percent", "Stability_Percent"]
    for col in pillar_cols:
        feat[col] = pd.to_numeric(feat[col], errors="coerce").clip(0, 100)

    feat["Composite_Indicator_Percent"] = feat.apply(
        lambda r: E.composite_percent(r, C.COMPOSITE_WEIGHTS_EQUAL), axis=1)
    feat["Composite_Indicator_Percent_Stability_Dominant"] = feat.apply(
        lambda r: E.composite_percent(r, C.COMPOSITE_WEIGHTS_STABILITY_DOMINANT), axis=1)
    feat["Composite_Indicator_Class"] = feat["Composite_Indicator_Percent"].apply(E.classify_composite)
    feat["Composite_Indicator_Class_Stability_Dominant"] = (
        feat["Composite_Indicator_Percent_Stability_Dominant"].apply(E.classify_composite))

    # PQ means + complaint stats per feeder from monthly panel
    pq = monthly_panel.groupby("Feeder Name").agg(
        UAvg_mean=("UAvg_mean", "mean"),
        Voltage_Compliance_pct=("Voltage_Compliance_pct", "mean"),
        IAvg_mean=("IAvg_mean", "mean"),
        PF_mean=("PF_mean", "mean"),
        THDv_mean=("THDv_mean", "mean"),
        THDi_mean=("THDi_mean", "mean"),
        ActivePower_mean=("ActivePower_mean", "mean"),
        CPQI_mean=("CPQI_mean", "mean"),
        Total_Complaints=("Complaints", "sum"),
        Active_Months=("Month", "nunique"),
    ).reset_index()
    pq["Complaint_Rate_per_Month"] = pq["Total_Complaints"] / pq["Active_Months"]

    feat = feat.merge(pq, on="Feeder Name", how="left")
    feat = feat.merge(rel[["Feeder Name", "SAIFI", "SAIDI_min", "CAIDI_min", "MAIFI"]], on="Feeder Name", how="left")
    feat["short"] = feat["Feeder Name"].map(lambda f: C.FEEDERS[f]["short"])
    feat["pbs"] = feat["Feeder Name"].map(lambda f: C.FEEDERS[f]["pbs"])
    feat = feat.sort_values("Composite_Indicator_Percent", ascending=False).reset_index(drop=True)
    feat.to_csv(os.path.join(C.BASE_DIR, "feeder_features.csv"), index=False)

    print("\nFEEDER FEATURE TABLE")
    print(feat[["short", "Reliability_Percent", "Availability_Percent",
                "Customer_Experience_Percent", "Stability_Percent",
                "Composite_Indicator_Percent",
                "Composite_Indicator_Percent_Stability_Dominant",
                "Complaint_Rate_per_Month"]].round(2).to_string(index=False))
    print("\nBase datasets written to", C.BASE_DIR)


if __name__ == "__main__":
    main()
