"""1D Grad-CAM (+ gradient x input saliency) on fold-10 ECGs.

Two cases are plotted to ./outputs/interpretability/:
  1. a high-risk MI prediction (true-MI record with the highest calibrated MI probability),
  2. an uncertain, referred record (highest entropy + MC-variance among referred cases).
The time axis is shaded with the Grad-CAM activation, and the beat-relative windows (P wave, QRS complex,
ST segment, T wave - located heuristically around detected QRS complexes) are used to report how much of the
Grad-CAM mass falls into each waveform region.

    python -m src.interpretability [--dry-run]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import find_peaks

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from . import config as C
from .calibrate_refer import ReferralPolicy
from .dataset import PTBXLData
from .model import load_checkpoint
from .utils import collect_predictions, get_device, set_seed

FS = 100.0  # the unified 1000-step timeline is 10 s @ 100 Hz-equivalent
# (name, start offset, end offset) in samples relative to the QRS centre @100 Hz  (10 ms per sample)
REGIONS = {"P wave": (-22, -8), "QRS": (-5, 6), "ST segment": (8, 22), "T wave": (22, 40)}
REGION_COLORS = {"P wave": "tab:blue", "QRS": "tab:red", "ST segment": "tab:green", "T wave": "tab:orange"}


# --------------------------------------------------------------------------------------
def grad_cam(model, x: torch.Tensor, mask: torch.Tensor, class_idx: int) -> Tuple[np.ndarray, np.ndarray]:
    """x: (1,12,L). Returns (cam[L] in [0,1], saliency[12,L] = |dlogit/dx * x|)."""
    model.eval()
    dev = next(model.parameters()).device
    x = x.clone().to(dev).requires_grad_(True)
    feats = model.forward_features(x, mask.to(dev))
    feats.retain_grad()
    logit = model.classify(feats)[0, class_idx]
    model.zero_grad(set_to_none=True)
    logit.backward()
    w = feats.grad.mean(dim=-1, keepdim=True)                       # (1, K, 1) channel importance
    cam = F.relu((w * feats).sum(dim=1, keepdim=True))              # (1, 1, T')
    cam = F.interpolate(cam, size=x.shape[-1], mode="linear", align_corners=False)[0, 0]
    cam = cam / (cam.max() + 1e-8)
    sal = (x.grad * x).abs()[0]
    return cam.detach().cpu().numpy(), sal.detach().cpu().numpy()


def detect_qrs(x: np.ndarray) -> np.ndarray:
    """Rough QRS centres from the slope energy of all present leads (x: (12, L), absent leads are zero)."""
    energy = (np.diff(x, axis=1) ** 2).sum(0)
    energy = np.convolve(energy, np.ones(5) / 5, mode="same")
    if energy.max() <= 0:
        return np.array([], dtype=int)
    peaks, _ = find_peaks(energy, height=0.3 * energy.max(), distance=int(0.3 * FS))
    return peaks


def region_masks(peaks: np.ndarray, length: int) -> Dict[str, np.ndarray]:
    masks = {name: np.zeros(length, dtype=bool) for name in REGIONS}
    for p in peaks:
        for name, (a, b) in REGIONS.items():
            masks[name][max(p + a, 0):max(min(p + b + 1, length), 0)] = True
    return masks


def region_mass(cam: np.ndarray, masks: Dict[str, np.ndarray]) -> Dict[str, Tuple[float, float]]:
    """Per region: (% of Grad-CAM mass, % of timeline covered by the region windows)."""
    tot = cam.sum() + 1e-12
    out = {n: (100 * cam[m].sum() / tot, 100 * m.mean()) for n, m in masks.items()}
    covered = np.any(np.stack(list(masks.values())), axis=0)
    out["other"] = (100 * cam[~covered].sum() / tot, 100 * (~covered).mean())
    return out


# --------------------------------------------------------------------------------------
def plot_case(path: Path, x: np.ndarray, cam: np.ndarray, sal: np.ndarray, title: str, subtitle: str,
              active: List[int]) -> Dict[str, Tuple[float, float]]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import Patch

    L = x.shape[1]
    t = np.arange(L) / FS
    peaks = detect_qrs(x)
    masks = region_masks(peaks, L)
    mass = region_mass(cam, masks)

    fig = plt.figure(figsize=(16, 13))
    gs = GridSpec(5, 3, height_ratios=[1.5, 1, 1, 1, 1], figure=fig)
    ax0 = fig.add_subplot(gs[0, :])
    for name, m in masks.items():
        ax0.fill_between(t, 0, 1, where=m, color=REGION_COLORS[name], alpha=0.18, transform=ax0.get_xaxis_transform(), step="mid")
    ax0.plot(t, cam, color="k", lw=1.6, label="Grad-CAM (last conv, time)")
    s = sal.sum(0)
    ax0.plot(t, s / (s.max() + 1e-8), color="tab:purple", lw=0.9, alpha=0.8, label="saliency |grad*x| (sum over leads)")
    ax0.plot(t[peaks], np.ones(len(peaks)) * 1.04, "v", color="tab:red", ms=5)
    ax0.set(xlim=(0, t[-1]), ylim=(0, 1.12), xlabel="time (s)", ylabel="relative importance")
    handles = [Patch(color=REGION_COLORS[n], alpha=0.3, label=f"{n}: {mass[n][0]:.0f}% of CAM mass ({mass[n][1]:.0f}% of time)") for n in REGIONS]
    handles.append(Patch(color="white", label=f"other: {mass['other'][0]:.0f}% of CAM mass ({mass['other'][1]:.0f}% of time)"))
    h, _ = ax0.get_legend_handles_labels()
    ax0.legend(handles=h + handles, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ax0.set_title(title + "\n" + subtitle, fontsize=11)

    heat = cam[None, :]
    for i, name in enumerate(C.LEAD_NAMES):
        ax = fig.add_subplot(gs[1 + i // 3, i % 3])
        if i in active:
            lo, hi = x[i].min(), x[i].max()
            pad = 0.15 * (hi - lo + 1e-6)
            ax.imshow(heat, aspect="auto", cmap="Reds", alpha=0.55, vmin=0, vmax=1,
                      extent=[0, t[-1], lo - pad, hi + pad], origin="lower")
            ax.plot(t, x[i], color="k", lw=0.8)
            ax.set_ylim(lo - pad, hi + pad)
        else:
            ax.text(0.5, 0.5, "lead absent (masked)", ha="center", va="center", transform=ax.transAxes, color="gray")
        ax.set_xlim(0, t[-1])
        ax.set_title(name, fontsize=9, loc="left")
        ax.tick_params(labelsize=7)
        if i // 3 == 3:
            ax.set_xlabel("time (s)", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return mass


def _fmt_labels(y: np.ndarray, classes: List[str]) -> str:
    return ", ".join(c for c, v in zip(classes, y) if v > 0) or "none"


def interpret(settings: C.Settings, data: Optional[PTBXLData] = None, model=None, policy: Optional[ReferralPolicy] = None) -> List[Path]:
    set_seed(settings.seed)
    device = get_device()
    data = data or PTBXLData(settings)
    if model is None:
        model, _ = load_checkpoint(settings.checkpoint_path, device)
    policy = policy or ReferralPolicy.load(settings.out / "calibration")
    test_idx = data.split_indices()["test"]
    y = data.labels[test_idx]
    k, rate = 12, 100
    pred = collect_predictions(model, data, test_idx, device, [k], [rate], settings.mc_samples,
                               settings.infer_batch_size, desc="interpret")[(k, rate)]
    comps = policy.components(k, pred["logits"], pred["mc_logits"])
    score = policy.score(k, comps)
    refer, _ = policy.decide(k, score)
    ranks = policy.ranks(k, comps)
    p = comps["probs"]
    mi_prob = p[:, data.mi_idx]

    cases = []
    # 1) high-risk MI prediction: true-MI record with the highest calibrated MI probability
    is_mi = y[:, data.mi_idx].max(1) > 0
    pool = np.where(is_mi)[0] if is_mi.any() else np.arange(len(y))
    i_mi = int(pool[np.argmax(mi_prob[pool].max(1))])
    cls_mi = data.mi_idx[int(np.argmax(mi_prob[i_mi]))]
    cases.append(("high_risk_MI", i_mi, cls_mi, "High-risk MI prediction"))
    # 2) uncertain referred case
    cand = np.where(refer)[0] if refer.any() else np.arange(len(y))
    i_unc = int(cand[np.argmax(ranks[cand, :2].sum(1))])
    from .calibrate_refer import binary_entropy
    cls_unc = int(np.argmax(binary_entropy(p[i_unc])))
    cases.append(("uncertain_referred", i_unc, cls_unc, "Uncertain case referred to cardiologist"))

    x_all, m_all = data.eval_tensors(test_idx, rate, k)
    paths = []
    report = []
    for tag, i, cls, name in cases:
        cam, sal = grad_cam(model, x_all[i:i + 1], m_all[i:i + 1], cls)
        top = np.argsort(-p[i])[:3]
        title = (f"{name} - ecg_id {int(data.ids[test_idx][i])} - Grad-CAM for class '{data.classes[cls]}' "
                 f"(p={p[i, cls]:.2f})")
        sub = (f"true: {_fmt_labels(y[i], data.classes)} | top predictions: "
               + ", ".join(f"{data.classes[j]} {p[i, j]:.2f}" for j in top)
               + f" | deferral score {score[i]:.2f} (threshold {policy.thresholds[k]:.2f}) -> "
               + ("REFER to cardiologist" if refer[i] else "cleared"))
        path = settings.out / "interpretability" / f"gradcam_{tag}.png"
        mass = plot_case(path, x_all[i].numpy(), cam, sal, title, sub, C.LEAD_CONFIGS[k])
        paths.append(path)
        report.append(f"{tag}: ecg_id {int(data.ids[test_idx][i])}, class {data.classes[cls]}, " +
                      ", ".join(f"{n} {v[0]:.0f}%" for n, v in mass.items()))
        print(f"[interpret] saved {path}")
    (settings.out / "interpretability" / "region_attribution.txt").write_text("\n".join(report) + "\n")
    print("\n".join("[interpret] " + r for r in report))
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(ap)
    interpret(C.settings_from_args(ap.parse_args()))


if __name__ == "__main__":
    main()
