"""
Central configuration: data paths, feeder registry, output locations.

Feeder registry maps each canonical complaint "Feeder Name" to:
  - logger_folder  : sub-folder under Power Logger Data containing the monthly files
  - short          : short label used in figures
  - pbs            : substation / PBS zone (used for Mawna-vs-zone comparison)
  - benchmark_key  : key into FEEDER_BENCHMARKS (V3_Final Composite Indicator)
"""

import os
import re

# ------------------------------------------------------------------
# Root / data locations
# ------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dataset locations. These default to folders in the repo root but can be pointed
# anywhere via environment variables (handy because the raw data is git-ignored):
#   export POWER_LOGGER_DIR="/path/to/Power Logger Data"
#   export COMPLAINT_DIR="/path/to/Only Complaint"
POWER_LOGGER_DIR = os.environ.get("POWER_LOGGER_DIR", os.path.join(ROOT, "Power Logger Data"))
COMPLAINT_DIR = os.environ.get("COMPLAINT_DIR", os.path.join(ROOT, "Only Complaint"))

OUTPUT_DIR = os.path.join(ROOT, "output")
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
TBL_DIR = os.path.join(OUTPUT_DIR, "tables")
BASE_DIR = os.path.join(OUTPUT_DIR, "base")

for _d in (OUTPUT_DIR, FIG_DIR, TBL_DIR, BASE_DIR):
    os.makedirs(_d, exist_ok=True)

# ------------------------------------------------------------------
# Complaint workbooks
# ------------------------------------------------------------------
COMPLAINT_FILES = [
    os.path.join(COMPLAINT_DIR,
                 "Borairchala_Chalkpara_Mawna_Complaint_Dataset_2024_Apr2026 (1).xlsx"),
    os.path.join(COMPLAINT_DIR,
                 "AnwarIspatF3_F4_Joydebpur7_Complaint_Dataset_2024_Apr2026 (1).xlsx"),
]

# ------------------------------------------------------------------
# Per-feeder engineering benchmarks  (V3_Final Composite Indicator)
# ------------------------------------------------------------------
FEEDER_BENCHMARKS = {
    "Joydebpur-7 F5": {
        "SAIFI": 20, "SAIDI": 720, "CAIDI": 120, "MAIFI": 6,
        "TOTAL_CUSTOMERS": 10000, "PEAK_LOAD_KW": 4200,
        "MAX_DOWNTIME_HR": 100, "MTTR_HR": 5, "MTBF_HR": 8760,
        "MIN_AVAILABILITY": 0.980, "ENS_KWH": 35000,
        "SRT_MIN": 140, "DDI_MIN": 35,
        "CIM": 10000, "LIM_KW": 4200, "OSI": 600000,
    },
    "Gacha-1 F3": {
        "SAIFI": 14, "SAIDI": 520, "CAIDI": 90, "MAIFI": 4,
        "TOTAL_CUSTOMERS": 4500, "PEAK_LOAD_KW": 5000,
        "MAX_DOWNTIME_HR": 60, "MTTR_HR": 3.5, "MTBF_HR": 8760,
        "MIN_AVAILABILITY": 0.990, "ENS_KWH": 40000,
        "SRT_MIN": 90, "DDI_MIN": 25,
        "CIM": 4500, "LIM_KW": 5000, "OSI": 650000,
    },
    "Gacha-1 F4": {
        "SAIFI": 15, "SAIDI": 560, "CAIDI": 95, "MAIFI": 4,
        "TOTAL_CUSTOMERS": 5000, "PEAK_LOAD_KW": 4800,
        "MAX_DOWNTIME_HR": 70, "MTTR_HR": 4, "MTBF_HR": 8760,
        "MIN_AVAILABILITY": 0.988, "ENS_KWH": 38000,
        "SRT_MIN": 100, "DDI_MIN": 25,
        "CIM": 5000, "LIM_KW": 4800, "OSI": 620000,
    },
    "Sreepur-1 F5": {
        "SAIFI": 19, "SAIDI": 700, "CAIDI": 115, "MAIFI": 5,
        "TOTAL_CUSTOMERS": 9500, "PEAK_LOAD_KW": 3800,
        "MAX_DOWNTIME_HR": 95, "MTTR_HR": 4.5, "MTBF_HR": 8760,
        "MIN_AVAILABILITY": 0.982, "ENS_KWH": 32000,
        "SRT_MIN": 130, "DDI_MIN": 35,
        "CIM": 9500, "LIM_KW": 3800, "OSI": 570000,
    },
    "Sreepur-7 F3": {
        "SAIFI": 17, "SAIDI": 620, "CAIDI": 105, "MAIFI": 5,
        "TOTAL_CUSTOMERS": 7800, "PEAK_LOAD_KW": 3000,
        "MAX_DOWNTIME_HR": 85, "MTTR_HR": 4, "MTBF_HR": 8760,
        "MIN_AVAILABILITY": 0.985, "ENS_KWH": 26000,
        "SRT_MIN": 115, "DDI_MIN": 30,
        "CIM": 7800, "LIM_KW": 3000, "OSI": 480000,
    },
    "Sreepur-8 F2": {
        "SAIFI": 18, "SAIDI": 660, "CAIDI": 110, "MAIFI": 5,
        "TOTAL_CUSTOMERS": 8200, "PEAK_LOAD_KW": 3400,
        "MAX_DOWNTIME_HR": 90, "MTTR_HR": 4.2, "MTBF_HR": 8760,
        "MIN_AVAILABILITY": 0.984, "ENS_KWH": 30000,
        "SRT_MIN": 120, "DDI_MIN": 30,
        "CIM": 8200, "LIM_KW": 3400, "OSI": 520000,
    },
}

DEFAULT_BENCHMARK = {
    "SAIFI": 20, "SAIDI": 720, "CAIDI": 120, "MAIFI": 5,
    "TOTAL_CUSTOMERS": 5000, "PEAK_LOAD_KW": 5000,
    "MAX_DOWNTIME_HR": 100, "MTTR_HR": 4, "MTBF_HR": 8760,
    "MIN_AVAILABILITY": 0.98, "ENS_KWH": 30000,
    "SRT_MIN": 120, "DDI_MIN": 30,
    "CIM": 5000, "LIM_KW": 5000, "OSI": 500000,
}

# Composite weighting schemes (V3_Final Composite Indicator)
COMPOSITE_WEIGHTS_EQUAL = {
    "Reliability_Percent": 0.25,
    "Availability_Percent": 0.25,
    "Customer_Experience_Percent": 0.25,
    "Stability_Percent": 0.25,
}
COMPOSITE_WEIGHTS_STABILITY_DOMINANT = {
    "Reliability_Percent": 0.10,
    "Availability_Percent": 0.10,
    "Stability_Percent": 0.70,
    "Customer_Experience_Percent": 0.10,
}


def _clean_benchmark_name(name):
    x = str(name).lower()
    x = os.path.splitext(os.path.basename(x))[0]
    x = x.replace("_", " ").replace("-", " ")
    x = re.sub(r"\(\d+\)", " ", x)
    x = re.sub(r"[^a-z0-9 ]", " ", x)
    return re.sub(r"\s+", " ", x).strip()


# ------------------------------------------------------------------
# Feeder registry  (canonical complaint name -> metadata)
# ------------------------------------------------------------------
FEEDERS = {
    "Sreepur-1 Mawna F5": {
        "logger_folder": "Copy of Sreepur-1_Mawna_F5_All_Columns_5min_CSV_Jan2024_to_Apr2026",
        "short": "Mawna F5",
        "pbs": "Sreepur PBS",
        "benchmark_key": "Sreepur-1 F5",
    },
    "Sreepur-7 Chalkpara F1": {
        "logger_folder": "Copy of Sreepur-7_Chalkpara_F1_All_Columns_5min_CSV_Jan2024_to_Apr2026",
        "short": "Chalkpara F1",
        "pbs": "Sreepur PBS",
        "benchmark_key": "Sreepur-7 F3",
    },
    "Sreepur-8 Baraiderchala F2": {
        "logger_folder": "Copy of Sreepur-8_Baraiderchala_F2_All_Columns_5min_CSV_Jan2024_to_Apr2026",
        "short": "Baraiderchala F2",
        "pbs": "Sreepur PBS",
        "benchmark_key": "Sreepur-8 F2",
    },
    "Joydebpur-7 F5": {
        "logger_folder": "Copy of Joydebpur-7_F5_Full_Zero_Replaced_Monthly_XLSX_Jan2024_to_Apr2026",
        "short": "Joydebpur-7 F5",
        "pbs": "Gazipur PBS-1",
        "benchmark_key": "Joydebpur-7 F5",
    },
    "Anwar Ispat F3": {
        "logger_folder": "Copy of Gacha-1_F3_All_Columns_5min_CSV_Jan2024_to_Apr2026",
        "short": "Gacha-1 F3",
        "pbs": "Gazipur PBS-1",
        "benchmark_key": "Gacha-1 F3",
    },
    "Anwar Ispat F4": {
        "logger_folder": "Copy of Gacha-1 Anwar Ispat F4 Borobari",
        "short": "Gacha-1 F4",
        "pbs": "Gazipur PBS-1",
        "benchmark_key": "Gacha-1 F4",
    },
}


def get_benchmark(feeder_name, key):
    """Look up a per-feeder benchmark; falls back to DEFAULT_BENCHMARK."""
    meta = FEEDERS.get(feeder_name, {})
    bench_key = meta.get("benchmark_key")
    if bench_key and bench_key in FEEDER_BENCHMARKS:
        return FEEDER_BENCHMARKS[bench_key].get(key, DEFAULT_BENCHMARK[key])
    feeder_clean = _clean_benchmark_name(feeder_name)
    for name, bench in FEEDER_BENCHMARKS.items():
        if _clean_benchmark_name(name) == feeder_clean:
            return bench.get(key, DEFAULT_BENCHMARK[key])
    return DEFAULT_BENCHMARK[key]


# Comparison groups for the "Mawna vs Kudda (Gazipur PBS-1)" study.
# Mawna sits in Sreepur PBS; the Gazipur PBS-1 group (Joydebpur-7, Gacha-1 F3, F4)
# is treated as the "Kudda" comparison zone per project guidance.
COMPARE_FOCUS = "Sreepur-1 Mawna F5"
COMPARE_ZONE = "Gazipur PBS-1"

# Nominal engineering limits (single-phase logger, line-to-neutral 63.5 V base)
V_NOMINAL = 63.5
V_DEV = 0.10 * V_NOMINAL
F_NOMINAL = 50.0
F_DEV = 0.5
PF_TARGET = 0.95
THDV_MAX = 5.0
THDI_MAX = 8.0


def logger_folder_path(feeder_name: str) -> str:
    return os.path.join(POWER_LOGGER_DIR, FEEDERS[feeder_name]["logger_folder"])
