"""
Central configuration: data paths, feeder registry, output locations.

Feeder registry maps each canonical complaint "Feeder Name" to:
  - logger_folder : sub-folder under Power Logger Data containing the monthly files
  - short         : short label used in figures
  - pbs           : substation / PBS zone (used for Mawna-vs-zone comparison)
"""

import os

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
# Feeder registry  (canonical complaint name -> metadata)
# ------------------------------------------------------------------
FEEDERS = {
    "Sreepur-1 Mawna F5": {
        "logger_folder": "Copy of Sreepur-1_Mawna_F5_All_Columns_5min_CSV_Jan2024_to_Apr2026",
        "short": "Mawna F5",
        "pbs": "Sreepur PBS",
    },
    "Sreepur-7 Chalkpara F1": {
        "logger_folder": "Copy of Sreepur-7_Chalkpara_F1_All_Columns_5min_CSV_Jan2024_to_Apr2026",
        "short": "Chalkpara F1",
        "pbs": "Sreepur PBS",
    },
    "Sreepur-8 Baraiderchala F2": {
        "logger_folder": "Copy of Sreepur-8_Baraiderchala_F2_All_Columns_5min_CSV_Jan2024_to_Apr2026",
        "short": "Baraiderchala F2",
        "pbs": "Sreepur PBS",
    },
    "Joydebpur-7 F5": {
        "logger_folder": "Copy of Joydebpur-7_F5_Full_Zero_Replaced_Monthly_XLSX_Jan2024_to_Apr2026",
        "short": "Joydebpur-7 F5",
        "pbs": "Gazipur PBS-1",
    },
    "Anwar Ispat F3": {
        "logger_folder": "Copy of Gacha-1_F3_All_Columns_5min_CSV_Jan2024_to_Apr2026",
        "short": "Gacha-1 F3",
        "pbs": "Gazipur PBS-1",
    },
    "Anwar Ispat F4": {
        "logger_folder": "Copy of Gacha-1 Anwar Ispat F4 Borobari",
        "short": "Gacha-1 F4",
        "pbs": "Gazipur PBS-1",
    },
}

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
