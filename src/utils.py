"""Shared helpers: seeding, device, metrics (macro AUROC, ECE) and batched (MC-dropout) inference."""
from __future__ import annotations

import random
from contextlib import nullcontext
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from . import config as C
from .model import enable_mc_dropout


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def macro_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Mean per-class AUROC; classes with a single label value in y_true are skipped."""
    aucs = []
    for c in range(y_true.shape[1]):
        if 0 < y_true[:, c].sum() < len(y_true):
            aucs.append(roc_auc_score(y_true[:, c], y_score[:, c]))
    return float(np.mean(aucs)) if aucs else float("nan")


def reliability_bins(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15):
    """Flattened multi-label reliability statistics. Returns (mean_conf, frac_pos, count) per bin."""
    p, y = probs.ravel(), labels.ravel()
    edges = np.linspace(0, 1, n_bins + 1)
    ids = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    conf = np.full(n_bins, np.nan)
    acc = np.full(n_bins, np.nan)
    cnt = np.zeros(n_bins)
    for b in range(n_bins):
        m = ids == b
        cnt[b] = m.sum()
        if cnt[b]:
            conf[b], acc[b] = p[m].mean(), y[m].mean()
    return conf, acc, cnt


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    conf, acc, cnt = reliability_bins(probs, labels, n_bins)
    ok = cnt > 0
    return float(np.sum(np.abs(acc[ok] - conf[ok]) * cnt[ok]) / cnt.sum())


# --------------------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------------------
_AMP = {"on": None}   # None = not decided yet; decided once by amp_selftest() / set_amp()


def set_amp(flag: bool) -> None:
    _AMP["on"] = bool(flag)


def amp_selftest(model, device, batch_sizes: Sequence[int], verbose: bool = True) -> bool:
    """Is FP16 autocast numerically trustworthy on this GPU / driver / cuDNN?

    Runs the real architecture in FP16 and FP32 on random inputs at the batch sizes that will actually be used and
    requires finite outputs that agree with FP32. (Some cuDNN builds return NaN or silently wrong values for certain
    FP16 Conv1d shapes on Turing GPUs; in that case we fall back to FP32, which is correct and fast enough here.)"""
    if torch.device(device).type != "cuda":
        return False
    import copy
    m = copy.deepcopy(model).to(device).eval()
    g = torch.Generator(device="cpu").manual_seed(0)
    worst = 0.0
    with torch.no_grad():
        for bs in sorted(set(batch_sizes)):
            x = torch.randn(bs, 12, C.SIGNAL_LEN, generator=g).to(device)
            mk = torch.ones(bs, 12, device=device)
            ref = m(x, mk).float()
            with torch.autocast("cuda", dtype=torch.float16):
                out = m(x, mk).float()
            if not torch.isfinite(out).all():
                if verbose:
                    print(f"[amp] FP16 self-test FAILED (non-finite output at batch size {bs})")
                return False
            err = (out - ref).abs().max().item() / (1.0 + ref.abs().max().item())
            worst = max(worst, err)
            if err > 0.05:
                if verbose:
                    print(f"[amp] FP16 self-test FAILED (relative error {err:.3f} vs FP32 at batch size {bs})")
                return False
    if verbose:
        print(f"[amp] FP16 self-test passed (worst relative error {worst:.4f})")
    return True


def ensure_amp(model, device, batch_sizes: Sequence[int]) -> bool:
    if _AMP["on"] is None:
        _AMP["on"] = amp_selftest(model, device, batch_sizes)
        if not _AMP["on"] and torch.device(device).type == "cuda":
            print("[amp] using FP32 for inference")
    return bool(_AMP["on"])


def _amp(device):
    """FP16 autocast on CUDA when the self-test approved it; no-op otherwise."""
    if _AMP["on"] and torch.device(device).type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return nullcontext()


@torch.no_grad()
def _forward(model, xb: torch.Tensor, mb: torch.Tensor, device) -> torch.Tensor:
    """FP16-autocast forward; if the FP16 result is not finite (activation overflow, e.g. with barely-warmed-up
    BatchNorm statistics) the batch is recomputed in FP32 so NaNs never reach the metrics."""
    with _amp(device):
        out = model(xb, mb).float()
    if torch.device(device).type == "cuda" and not torch.isfinite(out).all():
        out = model(xb, mb).float()
    return out


@torch.no_grad()
def predict_logits(model, x: torch.Tensor, mask: torch.Tensor, device, batch_size: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), batch_size):
        out.append(_forward(model, x[i:i + batch_size].to(device), mask[i:i + batch_size].to(device), device).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def predict_mc_logits(model, x: torch.Tensor, mask: torch.Tensor, device, n_samples: int, batch_size: int = 256) -> np.ndarray:
    """(S, N, C) logits from S stochastic forward passes (dropout on, BatchNorm frozen)."""
    enable_mc_dropout(model)
    out = []
    for i in range(0, len(x), batch_size):
        xb, mb = x[i:i + batch_size].to(device), mask[i:i + batch_size].to(device)
        feats_logits = torch.stack([_forward(model, xb, mb, device).cpu() for _ in range(n_samples)])
        out.append(feats_logits)
    model.eval()
    return torch.cat(out, dim=1).numpy()


def collect_predictions(model, data, indices: np.ndarray, device, lead_cfgs: Sequence[int], rates: Sequence[int],
                        mc_samples: int, batch_size: int, desc: str = "") -> Dict[Tuple[int, int], Dict[str, np.ndarray]]:
    """Deterministic logits (+ MC-dropout logits) for every (lead config, sampling rate) pair."""
    ensure_amp(model, device, [1, 33, 64, 98, batch_size, min(batch_size, len(indices))])
    preds: Dict[Tuple[int, int], Dict[str, np.ndarray]] = {}
    combos = [(k, r) for k in lead_cfgs for r in rates]
    for k, r in tqdm(combos, desc=desc or "predict", leave=False):
        x, m = data.eval_tensors(indices, r, k)
        entry = {"logits": predict_logits(model, x, m, device, batch_size)}
        if mc_samples > 0:
            entry["mc_logits"] = predict_mc_logits(model, x, m, device, mc_samples, batch_size)
        preds[(k, r)] = entry
    return preds
