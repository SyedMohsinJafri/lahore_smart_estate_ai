"""One command to build everything: dataset -> cleaning -> EDA -> train 3 models -> evaluate -> figures.

    python run_pipeline.py            # full run (tuning grids)
    python run_pipeline.py --quick    # fast smoke run with tiny grids
    python run_pipeline.py --regenerate   # rebuild the synthetic CSV (ignored if a real CSV exists)
"""
import argparse

from estate import config as C
from estate.data_generator import write_synthetic_csv
from estate.eda import run_eda
from estate.preprocessing import clean_data, load_raw_data
from estate.train_models import train_all


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="tiny tuning grids (fast)")
    ap.add_argument("--regenerate", action="store_true", help="regenerate the synthetic dataset")
    ap.add_argument("--rows", type=int, default=6000, help="synthetic dataset size")
    ap.add_argument("--skip-eda", action="store_true")
    args = ap.parse_args()

    C.ensure_dirs()
    if args.regenerate or (not C.REAL_DATASET_PATH.exists() and not C.SYNTHETIC_DATASET_PATH.exists()):
        write_synthetic_csv(args.rows)
        print(f"[data] synthetic dataset written to {C.SYNTHETIC_DATASET_PATH}")
    summary = train_all(quick=args.quick)
    if not args.skip_eda:
        raw, _ = load_raw_data()
        clean, _ = clean_data(raw)
        print(f"[eda] saved {len(run_eda(clean))} figures to {C.FIG_DIR}")
    print("\nDone. Start the app with:  streamlit run app.py")
    return summary


if __name__ == "__main__":
    main()
