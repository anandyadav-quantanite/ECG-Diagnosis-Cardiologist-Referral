"""Fold-10 evaluation + safety audit across 12/6/4/3/2 leads and 100/500 Hz.

    python -m src.evaluate [--dry-run]

Reported per (lead config, sampling rate) and pooled over both rates:
  Macro AUROC | ECE | Referral rate % (must be <= 20) | Missed serious % | Missed MI %
where "Missed serious %" = share of cases that are *cleared* (not referred) which truly carry a serious
condition (same definition for MI). Extra context columns: capture rates among true cases and prevalence.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from . import config as C
from .calibrate_refer import ReferralPolicy, serious_masks
from .dataset import PTBXLData
from .model import load_checkpoint
from .utils import collect_predictions, expected_calibration_error, get_device, macro_auroc, set_seed


def safety_metrics(y: np.ndarray, p: np.ndarray, refer: np.ndarray, data: PTBXLData, capped: bool) -> Dict[str, float]:
    ser, mi = serious_masks(y, data.serious_idx, data.mi_idx)
    cleared = ~refer
    n_clear = max(int(cleared.sum()), 1)
    rate = 100.0 * refer.mean()
    return {
        "n": len(y),
        "macro_auroc": macro_auroc(y, p),
        "ece": expected_calibration_error(p, y),
        "referral_rate_pct": rate,
        "referral_ok(<=20%)": bool(rate <= 100 * C.Settings().max_referral_rate + 1e-9),
        "missed_serious_pct": 100.0 * (ser & cleared).sum() / n_clear,
        "missed_mi_pct": 100.0 * (mi & cleared).sum() / n_clear,
        "serious_caught_pct": 100.0 * (ser & refer).sum() / max(ser.sum(), 1),
        "mi_caught_pct": 100.0 * (mi & refer).sum() / max(mi.sum(), 1),
        "serious_prevalence_pct": 100.0 * ser.mean(),
        "mi_prevalence_pct": 100.0 * mi.mean(),
        "cap_triggered": capped,
    }


def to_markdown(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in df.itertuples(index=False):      # itertuples keeps per-column dtypes (ints stay ints)
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def evaluate(settings: C.Settings, data: PTBXLData | None = None, model=None, policy: ReferralPolicy | None = None):
    set_seed(settings.seed)
    device = get_device()
    data = data or PTBXLData(settings)
    if model is None:
        model, ckpt = load_checkpoint(settings.checkpoint_path, device)
    policy = policy or ReferralPolicy.load(settings.out / "calibration")
    test_idx = data.split_indices()["test"]
    y = data.labels[test_idx]
    print(f"[evaluate] fold 10: {len(test_idx)} records | MC samples = {settings.mc_samples}")
    preds = collect_predictions(model, data, test_idx, device, C.LEAD_CONFIG_KEYS, C.SAMPLING_RATES,
                                settings.mc_samples, settings.infer_batch_size, desc="fold 10")

    out = settings.out / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    rows, pooled, curves = [], {}, {}
    for k in C.LEAD_CONFIG_KEYS:
        P, R, S = [], [], []
        for r in C.SAMPLING_RATES:
            e = preds[(k, r)]
            comps = policy.components(k, e["logits"], e["mc_logits"])
            score = policy.score(k, comps)
            refer, capped = policy.decide(k, score)
            rows.append(dict(leads=k, rate_hz=r, **safety_metrics(y, comps["probs"], refer, data, capped)))
            P.append(comps["probs"]); R.append(refer); S.append((comps, score, refer))
        yy = np.concatenate([y] * len(C.SAMPLING_RATES))
        rows.append(dict(leads=k, rate_hz="both", **safety_metrics(
            yy, np.concatenate(P), np.concatenate(R), data, any(row["cap_triggered"] for row in rows[-len(C.SAMPLING_RATES):]))))
        pooled[k] = (yy, S)

    df = pd.DataFrame(rows)
    df.to_csv(out / "results_by_leads_and_rate.csv", index=False)
    show = ["leads", "rate_hz", "n", "macro_auroc", "ece", "referral_rate_pct", "referral_ok(<=20%)",
            "missed_serious_pct", "missed_mi_pct", "serious_caught_pct", "mi_caught_pct", "cap_triggered"]
    md = ("# Fold 10 results\n\nMissed rates = share of *cleared* (non-referred) cases that truly have the condition.\n"
          "`rate_hz = both` pools the 100 Hz and 500 Hz evaluations.\n\n" + to_markdown(df[show]) + "\n")
    all_ok = bool(df["referral_ok(<=20%)"].all())
    md += f"\n**Referral cap check (<= 20 % on every row): {'PASS' if all_ok else 'FAIL'}**\n"
    (out / "results_summary.md").write_text(md)

    # --- baselines at the same referral budget (12-lead and every other config, rates pooled)
    comp_rows = []
    rng = np.random.default_rng(settings.seed)
    for k in C.LEAD_CONFIG_KEYS:
        yy, S = pooled[k]
        ser, mi = serious_masks(yy, data.serious_idx, data.mi_idx)
        refer_c = np.concatenate([s[2] for s in S])
        n_ref = int(refer_c.sum())
        ranks = np.concatenate([policy.ranks(k, s[0]) for s in S])
        policies = {"composite (ours)": np.concatenate([s[1] for s in S]),
                    "uncertainty only": ranks @ np.array([.5, .5, 0.]),
                    "serious-risk only": ranks[:, 2]}
        for name, sc in policies.items():
            if name.startswith("composite"):
                ref = refer_c.copy()          # the exact decisions made above (identical to the results table)
            else:                              # baselines: same referral budget, ranked by their own score
                ref = np.zeros(len(sc), bool)
                ref[np.argsort(-sc, kind="stable")[:n_ref]] = True
            comp_rows.append(dict(leads=k, policy=name, referral_rate_pct=100 * ref.mean(),
                                  missed_serious_pct=100 * (ser & ~ref).sum() / max((~ref).sum(), 1),
                                  missed_mi_pct=100 * (mi & ~ref).sum() / max((~ref).sum(), 1)))
        ms, mm = [], []
        for _ in range(100):
            ref = np.zeros(len(yy), bool)
            ref[rng.permutation(len(yy))[:n_ref]] = True
            ms.append(100 * (ser & ~ref).sum() / max((~ref).sum(), 1))
            mm.append(100 * (mi & ~ref).sum() / max((~ref).sum(), 1))
        comp_rows.append(dict(leads=k, policy="random referral", referral_rate_pct=100 * n_ref / len(yy),
                              missed_serious_pct=float(np.mean(ms)), missed_mi_pct=float(np.mean(mm))))
    cdf = pd.DataFrame(comp_rows)
    cdf.to_csv(out / "policy_comparison.csv", index=False)
    (out / "policy_comparison.md").write_text("# Policy comparison at equal referral budget (fold 10)\n\n" + to_markdown(cdf) + "\n")

    np.savez_compressed(out / "fold10_predictions.npz", labels=y, ids=data.ids[test_idx],
                        **{f"{n}_{k}_{r}": v for (k, r), d in preds.items() for n, v in d.items()})
    _plot_risk_coverage(policy, data, pooled, out / "risk_coverage.png")
    print("\n" + to_markdown(df[show]))
    print(f"\n[evaluate] referral cap (<=20%) satisfied on all rows: {all_ok}")
    print(f"[evaluate] results -> {out}")
    return df, cdf, preds


def _plot_risk_coverage(policy: ReferralPolicy, data: PTBXLData, pooled, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    grid = np.linspace(0.0, 0.4, 41)
    for k in C.LEAD_CONFIG_KEYS:
        yy, S = pooled[k]
        ser, mi = serious_masks(yy, data.serious_idx, data.mi_idx)
        sc = np.concatenate([s[1] for s in S])
        order = np.argsort(-sc, kind="stable")
        ms, mm = [], []
        for g in grid:
            ref = np.zeros(len(sc), bool)
            ref[order[:int(round(g * len(sc)))]] = True
            ms.append(100 * (ser & ~ref).sum() / max((~ref).sum(), 1))
            mm.append(100 * (mi & ~ref).sum() / max((~ref).sum(), 1))
        ax[0].plot(100 * grid, ms, label=f"{k} leads")
        ax[1].plot(100 * grid, mm, label=f"{k} leads")
    for a, t in zip(ax, ("Missed serious conditions among cleared (%)", "Missed MI among cleared (%)")):
        a.axvline(20, color="k", ls="--", lw=1, label="20 % cap")
        a.axvline(100 * policy.target_rate, color="gray", ls=":", lw=1, label="operating point")
        a.set(xlabel="referral rate (%)", ylabel=t, title=t)
        a.grid(alpha=.3)
    ax[0].legend(fontsize=8)
    fig.suptitle("Risk-coverage on fold 10 (composite deferral score)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(ap)
    evaluate(C.settings_from_args(ap.parse_args()))


if __name__ == "__main__":
    main()
