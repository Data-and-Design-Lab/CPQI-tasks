"""
Run the entire pipeline.

  python src/run_all.py            # build base (if missing) + all sections
  python src/run_all.py --rebuild  # force rebuild of base datasets first

Base datasets are cached in output/base/. They take a few minutes to build
(processing ~1.5M logger rows), so by default they are only built if missing.
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import build_base
import s1_cluster, s2_loadvolt, s3_complaint, s4_event, s5_hotspot, s6_cross
import s7_complaint_nlp

SECTIONS = [
    ("Cluster Analysis (Fig 10.C.1-15, Tbl 10.C.1-10)", s1_cluster.main),
    ("Load-Voltage-PF (Fig 10.C.16-21, Tbl 10.C.11-12)", s2_loadvolt.main),
    ("Complaint Validation (Fig 10.C.22-30, Tbl 10.C.13-16)", s3_complaint.main),
    ("Event Study (Fig 10.C.31-35, Tbl 10.C.17-19)", s4_event.main),
    ("Complaint Hotspots (Fig 10.C.36-40, Tbl 10.C.20-22)", s5_hotspot.main),
    ("Cross-sectional (Fig 1-20, Tbl 1-17)", s6_cross.main),
    ("Complaint NLP & Embeddings (Fig C1-C24, Tbl C1-C5)", s7_complaint_nlp.main),
]


def main():
    rebuild = "--rebuild" in sys.argv
    base_exists = os.path.exists(os.path.join(C.BASE_DIR, "feeder_features.csv"))

    if rebuild or not base_exists:
        print("\n########## BUILDING BASE DATASETS ##########")
        t = time.time()
        build_base.main()
        print(f"base build took {time.time()-t:.0f}s")
    else:
        print("Base datasets found in output/base/ (use --rebuild to regenerate).")

    for title, fn in SECTIONS:
        print(f"\n########## {title} ##########")
        fn()

    n_fig = len([f for f in os.listdir(C.FIG_DIR) if f.endswith(".png") and not f.startswith("._")])
    n_tbl = len([f for f in os.listdir(C.TBL_DIR) if f.endswith(".csv") and not f.startswith("._")])
    print(f"\nDONE. {n_fig} figures in {C.FIG_DIR}\n      {n_tbl} tables in {C.TBL_DIR}")


if __name__ == "__main__":
    main()
