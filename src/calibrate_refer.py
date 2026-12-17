"""Post-hoc temperature scaling (fold 9) and the uncertainty + clinical-risk referral policy.

Deferral Risk Score for one recording (all three parts are mapped to [0, 1] by their empirical CDF on fold 9
for the given lead configuration, so the weights are comparable):
    entropy  : mean over classes of the binary predictive entropy of the calibrated probabilities  (aleatoric-ish)
    variance : mean over classes of the variance of the MC-dropout probabilities                   (epistemic)
    risk     : max over SERIOUS conditions of calibrated probability, MI subclasses multiplied by mi_risk_weight (2.0)
    score    = w_e * ecdf(entropy) + w_v * ecdf(variance) + w_r * ecdf(risk)
A recording is referred to a cardiologist when score > threshold(lead config). The thresholds are fold-9
quantiles giving a referral rate of `target_referral_rate` (default 19 %). A hard cap (`max_referral_rate`, 20 %)
is additionally enforced at decision time.

    python -m src.calibrate_refer [--dry-run]
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from . import config as C
from .dataset import PTBXLData
from .model import load_checkpoint
from .utils import (collect_predictions, expected_calibration_error, get_device, macro_auroc, reliability_bins,
                    set_seed, sigmoid)

COMPONENTS = ("entropy", "variance", "risk")
LN2 = float(np.log(2.0))


# --------------------------------------------------------------------------------------
# Temperature scaling
# --------------------------------------------------------------------------------------
def fit_temperature(logits: np.ndarray, labels: np.ndarray, per_class: bool = False) -> np.ndarray:
    """Minimise the BCE NLL of sigmoid(logits / T) w.r.t. T (global scalar or one T per class)."""
    z = torch.tensor(logits, dtype=torch.float64)
    y = torch.tensor(labels, dtype=torch.float64)
    log_t = torch.zeros(z.shape[1] if per_class else 1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.5, max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(z / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return log_t.detach().exp().clamp(0.1, 20.0).numpy()


def nll(probs: np.ndarray, labels: np.ndarray) -> float:
    p = np.clip(probs, 1e-7, 1 - 1e-7)
    return float(-np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p)))


def binary_entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p)) / LN2


def ecdf(ref_sorted: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.searchsorted(ref_sorted, v, side="right") / max(len(ref_sorted), 1)


# --------------------------------------------------------------------------------------
# Referral policy
# --------------------------------------------------------------------------------------
@dataclass
class ReferralPolicy:
    classes: List[str]
    serious_idx: List[int]
    mi_idx: List[int]
    mi_weight: float
    target_rate: float
    max_rate: float
    offset: np.ndarray = None                      # per-class logit offset (prior-shift correction)
    temperature: Dict[int, np.ndarray] = field(default_factory=dict)
    refs: Dict[int, Dict[str, np.ndarray]] = field(default_factory=dict)
    weights: Tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3)
    thresholds: Dict[int, float] = field(default_factory=dict)

    # --- calibrated probabilities & raw components -----------------------------------------
    def probs(self, k: int, logits: np.ndarray) -> np.ndarray:
        return sigmoid((logits + self.offset) / self.temperature[k])

    def components(self, k: int, logits: np.ndarray, mc_logits: np.ndarray) -> Dict[str, np.ndarray]:
        p = self.probs(k, logits)
        mc_p = sigmoid((mc_logits + self.offset) / self.temperature[k])                      # (S, N, C)
        non_mi = [i for i in self.serious_idx if i not in self.mi_idx]
        risk = np.max(np.stack([p[:, non_mi].max(1) if non_mi else np.zeros(len(p)),
                                self.mi_weight * p[:, self.mi_idx].max(1)]), axis=0)
        return dict(probs=p,
                    entropy=binary_entropy(p).mean(1),
                    variance=mc_p.var(axis=0).mean(1),
                    risk=risk)                                  # not clipped: keeps MI cases rank-ordered after the boost

    def ranks(self, k: int, comps: Dict[str, np.ndarray]) -> np.ndarray:
        return np.stack([ecdf(self.refs[k][n], comps[n]) for n in COMPONENTS], axis=1)   # (N, 3)

    def score(self, k: int, comps: Dict[str, np.ndarray], weights=None) -> np.ndarray:
        w = np.asarray(self.weights if weights is None else weights, dtype=np.float64)
        return self.ranks(k, comps) @ w

    # --- decision --------------------------------------------------------------------------
    def decide(self, k: int, score: np.ndarray, threshold: float | None = None) -> Tuple[np.ndarray, bool]:
        """Refer if score > threshold; if that would exceed the hard cap, keep only the top cap-fraction."""
        thr = self.thresholds[k] if threshold is None else threshold
        refer = score > thr
        capped = False
        limit = int(np.floor(self.max_rate * len(score)))
        if refer.sum() > limit:
            capped = True
            refer = np.zeros(len(score), dtype=bool)
            if limit > 0:
                refer[np.argsort(-score, kind="stable")[:limit]] = True
        return refer, capped

    # --- (de)serialisation -----------------------------------------------------------------
    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        meta = dict(offset=np.asarray(self.offset).tolist(), classes=self.classes, serious_idx=self.serious_idx, mi_idx=self.mi_idx, mi_weight=self.mi_weight,
                    target_rate=self.target_rate, max_rate=self.max_rate, weights=list(self.weights),
                    thresholds={str(k): float(v) for k, v in self.thresholds.items()},
                    temperature={str(k): v.tolist() for k, v in self.temperature.items()})
        (directory / "policy.json").write_text(json.dumps(meta, indent=2))
        np.savez(directory / "policy_refs.npz", **{f"{k}_{n}": a for k, d in self.refs.items() for n, a in d.items()})

    @classmethod
    def load(cls, directory: Path) -> "ReferralPolicy":
        meta = json.loads((directory / "policy.json").read_text())
        refs_npz = np.load(directory / "policy_refs.npz")
        pol = cls(classes=meta["classes"], serious_idx=meta["serious_idx"], mi_idx=meta["mi_idx"],
                  mi_weight=meta["mi_weight"], target_rate=meta["target_rate"], max_rate=meta["max_rate"],
                  weights=tuple(meta["weights"]), offset=np.asarray(meta["offset"]))
        pol.thresholds = {int(k): v for k, v in meta["thresholds"].items()}
        pol.temperature = {int(k): np.asarray(v) for k, v in meta["temperature"].items()}
        for k in pol.thresholds:
            pol.refs[k] = {n: refs_npz[f"{k}_{n}"] for n in COMPONENTS}
        return pol


# --------------------------------------------------------------------------------------
# Fitting
# --------------------------------------------------------------------------------------
def serious_masks(labels: np.ndarray, serious_idx, mi_idx) -> Tuple[np.ndarray, np.ndarray]:
    return labels[:, serious_idx].max(1) > 0, labels[:, mi_idx].max(1) > 0


def search_weights(policy: ReferralPolicy, ranks: Dict[int, np.ndarray], serious: Dict[int, np.ndarray],
                   mi: Dict[int, np.ndarray], mi_obj_w: float, step: float, min_w: float):
    """Grid-search (w_e, w_v, w_r) on fold 9: minimise mean over lead configs of
    missed_serious_rate + mi_obj_w * missed_mi_rate at the target referral rate."""
    n = int(round(1 / step))
    lo = int(round(min_w / step))
    best, best_obj, table = None, np.inf, []
    for a, b in itertools.product(range(lo, n + 1), repeat=2):
        c = n - a - b
        if c < lo:
            continue
        w = np.array([a, b, c]) / n
        objs = []
        for k, r in ranks.items():
            s = r @ w
            thr = np.quantile(s, 1 - policy.target_rate)
            cleared = ~(s > thr)
            ms = serious[k][cleared].mean() if cleared.any() else 0.0
            mm = mi[k][cleared].mean() if cleared.any() else 0.0
            objs.append(ms + mi_obj_w * mm)
        obj = float(np.mean(objs))
        table.append((tuple(w), obj))
        if obj < best_obj - 1e-12:
            best, best_obj = tuple(float(x) for x in w), obj
    return best, best_obj, table


def fit_policy(settings: C.Settings, data: PTBXLData, preds9, labels9: np.ndarray, pos_weight=None, verbose: bool = True):
    """Fit temperatures, reference CDFs, composite weights and per-lead-config thresholds on fold 9."""
    pol = ReferralPolicy(classes=data.classes, serious_idx=data.serious_idx, mi_idx=data.mi_idx,
                         mi_weight=settings.mi_risk_weight, target_rate=settings.target_referral_rate,
                         max_rate=settings.max_referral_rate)
    n_cls = len(data.classes)
    pol.offset = (-np.log(np.asarray(pos_weight, dtype=np.float64)) if (settings.prior_correction and pos_weight is not None)
                  else np.zeros(n_cls))
    per_class = settings.temperature_mode == "per_class"
    pooled = {}
    for k in C.LEAD_CONFIG_KEYS:
        rates = [r for (kk, r) in preds9 if kk == k]
        logits = np.concatenate([preds9[(k, r)]["logits"] for r in rates])
        mc = np.concatenate([preds9[(k, r)]["mc_logits"] for r in rates], axis=1)
        y = np.concatenate([labels9] * len(rates))
        pol.temperature[k] = fit_temperature(logits + pol.offset, y, per_class)
        pooled[k] = (logits, mc, y)
    ranks, ser, mi = {}, {}, {}
    for k, (logits, mc, y) in pooled.items():
        comps = pol.components(k, logits, mc)
        pol.refs[k] = {n: np.sort(comps[n]) for n in COMPONENTS}
        ranks[k] = pol.ranks(k, comps)
        ser[k], mi[k] = serious_masks(y, data.serious_idx, data.mi_idx)
    best_w, best_obj, _ = search_weights(pol, ranks, ser, mi, settings.mi_objective_weight,
                                         settings.weight_grid_step, settings.min_component_weight)
    pol.weights = best_w
    for k in pooled:
        s = ranks[k] @ np.asarray(best_w)
        pol.thresholds[k] = float(np.quantile(s, 1 - pol.target_rate))
    if verbose:
        print(f"[calibrate] composite weights (entropy, MC-variance, serious-risk) = {tuple(round(w, 2) for w in best_w)} "
              f"(fold-9 objective {best_obj:.4f})")
    return pol, pooled


# --------------------------------------------------------------------------------------
# Plot
# --------------------------------------------------------------------------------------
def plot_reliability(pol: ReferralPolicy, pooled, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ks = C.LEAD_CONFIG_KEYS
    fig, axes = plt.subplots(2, len(ks), figsize=(3.3 * len(ks), 6.6), sharex=True, sharey=True)
    for j, k in enumerate(ks):
        logits, _, y = pooled[k]
        for i, (name, p) in enumerate((("before", sigmoid(logits)), ("after (T-scaled)", pol.probs(k, logits)))):
            ax = axes[i, j]
            conf, acc, cnt = reliability_bins(p, y)
            ok = cnt > 0
            ax.plot([0, 1], [0, 1], "k--", lw=1)
            ax.plot(conf[ok], acc[ok], "o-", color="C3" if i == 0 else "C2")
            ax.set_title(f"{k} leads - {name}\nECE={expected_calibration_error(p, y):.4f}", fontsize=9)
            if j == 0:
                ax.set_ylabel("observed frequency")
            if i == 1:
                ax.set_xlabel("predicted probability")
            ax.grid(alpha=.3)
    fig.suptitle("Reliability diagrams on fold 9 (all class/sample pairs)", y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------------------
def calibrate(settings: C.Settings, data: PTBXLData | None = None, model=None) -> ReferralPolicy:
    set_seed(settings.seed)
    device = get_device()
    data = data or PTBXLData(settings)
    ckpt_path = settings.checkpoint_path
    if model is None:
        model, ckpt = load_checkpoint(ckpt_path, device)
    else:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    print(f"[calibrate] checkpoint {ckpt_path.name}: epoch {ckpt['epoch']}, fold-9 AUROC {ckpt['val_macro_auroc']:.4f}; "
          f"prior-shift correction {'ON' if settings.prior_correction else 'OFF'}")
    val_idx = data.split_indices()["val"]
    labels9 = data.labels[val_idx]
    print(f"[calibrate] fold 9: {len(val_idx)} records; MC-dropout samples = {settings.mc_samples}")
    preds9 = collect_predictions(model, data, val_idx, device, C.LEAD_CONFIG_KEYS, C.SAMPLING_RATES,
                                 settings.mc_samples, settings.infer_batch_size, desc="fold 9")
    pol, pooled = fit_policy(settings, data, preds9, labels9, pos_weight=ckpt.get("pos_weight"))

    out = settings.out / "calibration"
    out.mkdir(parents=True, exist_ok=True)
    pol.save(out)
    np.savez_compressed(out / "fold9_predictions.npz", labels=labels9, ids=data.ids[val_idx],
                        **{f"{n}_{k}_{r}": v for (k, r), d in preds9.items() for n, v in d.items()})
    plot_reliability(pol, pooled, out / "reliability_before_after.png")

    rows = []
    ser9, mi9 = serious_masks(labels9, data.serious_idx, data.mi_idx)
    for k in C.LEAD_CONFIG_KEYS:
        logits, mc, y = pooled[k]
        p0, p1 = sigmoid(logits), pol.probs(k, logits)
        comps = pol.components(k, logits, mc)
        refer, capped = pol.decide(k, pol.score(k, comps))
        ser, mi = serious_masks(y, data.serious_idx, data.mi_idx)
        rows.append(dict(
            leads=k, temperature=float(np.mean(pol.temperature[k])), nll_before=nll(p0, y), nll_after=nll(p1, y),
            ece_before=expected_calibration_error(p0, y), ece_after=expected_calibration_error(p1, y),
            macro_auroc=macro_auroc(y, p1), threshold=pol.thresholds[k], fold9_referral_rate_pct=100 * refer.mean(),
            fold9_missed_serious_pct=100 * ser[~refer].mean() if (~refer).any() else 0.0,
            fold9_missed_mi_pct=100 * mi[~refer].mean() if (~refer).any() else 0.0, cap_triggered=capped))
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(out / "calibration_summary.csv", index=False)
    print(df.round(4).to_string(index=False))
    print(f"[calibrate] saved policy + diagnostics -> {out}")
    return pol


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(ap)
    ap.add_argument("--temperature-mode", choices=["global", "per_class"], default=None)
    ap.add_argument("--target-referral-rate", type=float, default=None)
    args = ap.parse_args()
    s = C.settings_from_args(args)
    if args.temperature_mode:
        s = s.with_overrides(temperature_mode=args.temperature_mode)
    if args.target_referral_rate:
        s = s.with_overrides(target_referral_rate=args.target_referral_rate)
    calibrate(s)


if __name__ == "__main__":
    main()
