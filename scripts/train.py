"""One command to retrain and evaluate: python scripts/train.py"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pricing import config                      # noqa: E402
from pricing.training import run_training       # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=config.DATA_PATH)
    parser.add_argument("--skip-test", action="store_true",
                        help="tune on validation only and leave the test set unused")
    args = parser.parse_args()

    result = run_training(args.data, config.MODEL_PATH, config.METRICS_PATH,
                          config.REPORT_PATH, evaluate_test=not args.skip_test)
    print(f"Best model on validation: {result['best_model']}")
    for name, s in result["validation"].items():
        print(f"  {name:30s} MAE {s['mae']:7.3f}  MAPE {s['mape']:6.2f}%  R2 {s['r2']:.4f}")
    if result["test"]:
        print("Test targets:")
        for t in result["test"]["targets"]:
            print(f"  [{'met' if t['met'] else 'NOT MET'}] {t['target']}: {t['value']:.3f}")
    print(f"Saved {config.MODEL_PATH}, {config.METRICS_PATH}, {config.REPORT_PATH}")


if __name__ == "__main__":
    main()
