"""Master script: train -> calibrate -> evaluate -> interpret -> report.

    python run_pipeline.py --dry-run                 # ~minutes, tiny subset, 1 epoch (sanity check)
    python run_pipeline.py                           # full run (see README for timing)
    python run_pipeline.py --stages calibrate evaluate interpret   # re-use an existing checkpoint
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src import config as C
from src.calibrate_refer import calibrate
from src.dataset import PTBXLData
from src.evaluate import evaluate, to_markdown
from src.interpretability import interpret
from src.train import train
from src.utils import get_device

STAGES = ["train", "calibrate", "evaluate", "interpret"]


def write_report(settings: C.Settings, data: PTBXLData, df, cdf) -> Path:
    out = settings.out
    hist = json.loads((out / "train_history.json").read_text()) if (out / "train_history.json").exists() else []
    best = max(hist, key=lambda h: h["val_macro_auroc"]) if hist else None
    key = df[df["rate_hz"] == "both"][["leads", "macro_auroc", "ece", "referral_rate_pct", "missed_serious_pct",
                                      "missed_mi_pct", "serious_caught_pct", "mi_caught_pct", "cap_triggered"]]
    n_cap = int(df[df["rate_hz"] != "both"]["cap_triggered"].sum())
    n_rows = int((df["rate_hz"] != "both").sum())
    lines = ["# Project 8 - ECG diagnosis that knows when to defer (run report)", "",
             f"Device: `{get_device()}` | model: `{settings.arch}` (width {settings.base_width}, dropout {settings.dropout}) | "
             f"MC samples: {settings.mc_samples} | target referral {100 * settings.target_referral_rate:.1f}% "
             f"(cap {100 * settings.max_referral_rate:.0f}%)", "",
             "## Serious conditions", "", "```", data.serious_text, "```", ""]
    if best:
        lines += ["## Training", "", f"Best epoch {best['epoch']} | fold-9 macro AUROC {best['val_macro_auroc']:.4f} | "
                  + ", ".join(f"{k}L {v:.3f}" for k, v in best["val_auroc_by_leads"].items()),
                  "", "![curves](training_curves.png)", ""]
    cal = out / "calibration" / "calibration_summary.csv"
    if cal.exists():
        import pandas as pd
        lines += ["## Calibration (fold 9)", "", to_markdown(pd.read_csv(cal), "{:.4f}"), "",
                  "![reliability](calibration/reliability_before_after.png)", ""]
    lines += ["## Fold-10 results (pooled over 100/500 Hz; per-rate rows in `evaluation/results_summary.md`)", "",
              to_markdown(key), "",
              "Notes:",
              f"* Referral rate is <= {100 * settings.max_referral_rate:.0f}% on every row (pass). The fold-9 threshold alone "
              f"stayed under the cap on {n_rows - n_cap} of {n_rows} per-rate rows; on the {n_cap} rows flagged "
              "`cap_triggered` the threshold would have referred more than the cap, so only the top-scoring cases up to the cap "
              "were referred (see README).",
              "* ECE is computed over all sample x class pairs (15 equal-width bins). Most predictions are near 0, so it is "
              "dominated by confident negatives and flatters the calibration; the reliability diagrams below show the full picture.",
              "* Missed serious / MI = share of *cleared* cases that truly have the condition; serious conditions are ~37% of "
              "PTB-XL (MI ~25%), so even a perfect ranking cannot go below ~(prevalence - referral) / (1 - referral).", "",
              "## Referral policy vs baselines (equal referral budget)", "", to_markdown(cdf), "",
              "`risk_coverage.png` shows the composite policy for each lead configuration; the baselines are the table above.", "",
              "![risk-coverage](evaluation/risk_coverage.png)", "",
              "## Interpretability", "", "![mi](interpretability/gradcam_high_risk_MI.png)", "",
              "![unc](interpretability/gradcam_uncertain_referred.png)", ""]
    path = out / "REPORT.md"
    path.write_text("\n".join(lines))
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(ap)
    ap.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    ap.add_argument("--skip-train", action="store_true", help="shortcut for dropping the train stage")
    args = ap.parse_args()
    settings = C.settings_from_args(args)
    stages = [s for s in args.stages if not (args.skip_train and s == "train")]
    t0 = time.time()
    print(f"=== ECG referral pipeline | stages: {stages} | dry-run: {args.dry_run} | output: {settings.out}")
    data = PTBXLData(settings)
    if "train" in stages:
        train(settings, data)
    if "calibrate" in stages:
        calibrate(settings, data)
    df = cdf = None
    if "evaluate" in stages:
        df, cdf, _ = evaluate(settings, data)
    if "interpret" in stages:
        interpret(settings, data)
    if df is not None:
        print(f"[report] {write_report(settings, data, df, cdf)}")
    print(f"=== done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
