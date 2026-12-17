"""Training on folds 1-8 (class-weighted BCE), model selection on fold 9.

    python -m src.train [--dry-run] [--epochs N] ...
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

if __package__ in (None, ""):  # allow `python src/train.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from . import config as C
from .dataset import PTBXLData, ECGTrainDataset
from .model import ModelConfig, build_model, save_checkpoint
from .utils import amp_selftest, get_device, macro_auroc, predict_logits, set_amp, set_seed, sigmoid


def compute_pos_weight(labels: np.ndarray, max_weight: float) -> torch.Tensor:
    """neg/pos per class on the training folds (clipped), used by BCEWithLogitsLoss."""
    pos = labels.sum(0)
    neg = len(labels) - pos
    w = np.where(pos > 0, neg / np.maximum(pos, 1), 1.0)
    return torch.tensor(np.clip(w, 1.0, max_weight), dtype=torch.float32)


def validate(model, data: PTBXLData, val_idx: np.ndarray, device, batch_size: int):
    """Fold-9 macro AUROC for 12/6/4/3/2 leads (sampling rate alternates 100/500 Hz across configs).
    Returns (mean over the 5 configs, {config: auroc})."""
    y = data.labels[val_idx]
    per_cfg = {}
    for j, k in enumerate(C.LEAD_CONFIG_KEYS):
        rate = C.SAMPLING_RATES[j % len(C.SAMPLING_RATES)]
        x, m = data.eval_tensors(val_idx, rate, k)
        per_cfg[k] = macro_auroc(y, sigmoid(predict_logits(model, x, m, device, batch_size)))
    return float(np.nanmean(list(per_cfg.values()))), per_cfg


def train(settings: C.Settings, data: PTBXLData | None = None) -> Path:
    set_seed(settings.seed)
    device = get_device()
    data = data or PTBXLData(settings)
    split = data.split_indices()
    out = settings.out
    out.mkdir(parents=True, exist_ok=True)
    print(f"[train] device={device} | train={len(split['train'])} val={len(split['val'])} test(not used)={len(split['test'])}")

    mcfg = ModelConfig(arch=settings.arch, base_width=settings.base_width, dropout=settings.dropout,
                       se_reduction=settings.se_reduction, num_classes=len(data.classes))
    model = build_model(mcfg).to(device)
    print(f"[train] {settings.arch} width={settings.base_width} params={sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    pos_weight = compute_pos_weight(data.labels[split["train"]], settings.max_pos_weight).to(device)
    print("[train] pos_weight:", {c: round(float(w), 1) for c, w in zip(data.classes, pos_weight.cpu())})
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optim = torch.optim.AdamW(model.parameters(), lr=settings.lr, weight_decay=settings.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=max(settings.epochs, 1))

    # FP16 mixed precision on CUDA (torch.amp.autocast("cuda") is the current spelling of torch.cuda.amp.autocast()).
    # FP16 is only used if it is numerically verified against FP32 on this machine (see utils.amp_selftest).
    use_amp = settings.amp and device.type == "cuda" and amp_selftest(
        model, device, [settings.batch_size, settings.infer_batch_size, 1, 33, 98, 160])
    set_amp(use_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    amp_ctx = (lambda: torch.autocast("cuda", dtype=torch.float16)) if use_amp else nullcontext
    print(f"[train] mixed precision (FP16 autocast + GradScaler): {use_amp}{'' if use_amp or device.type != 'cuda' else ' (disabled: failed FP16 self-test, using FP32)'} | batch size {settings.batch_size} | "
          f"epochs {settings.epochs} | DataLoader num_workers=0 | RAM-cached signals: {settings.ram_cache}")
    if device.type != "cuda" and torch.version.cuda is None:
        print("[train] WARNING: this PyTorch build is CPU-only (no CUDA), so the GPU and FP16 AMP are NOT used. Install "
              "the CUDA build:  pip install torch --index-url https://download.pytorch.org/whl/cu128")
    if device.type == "cuda":
        print(f"[train] GPU: {torch.cuda.get_device_name(0)} "
              f"({torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB)")

    ds = ECGTrainDataset(data, split["train"], settings)
    # num_workers is fixed to 0 on purpose: avoids Windows multiprocessing (spawn) hangs. Signals live in RAM and
    # the per-sample work (index + mask + noise) is tiny, so the GPU stays the bottleneck.
    loader = DataLoader(ds, batch_size=settings.batch_size, shuffle=True, drop_last=True,
                        num_workers=0, pin_memory=device.type == "cuda")

    best, history = -1.0, []
    ckpt_path = settings.checkpoint_path        # single file, overwritten on every improvement
    for epoch in range(1, settings.epochs + 1):
        model.train()
        t0, run_loss, n = time.time(), 0.0, 0
        bar = tqdm(loader, desc=f"epoch {epoch}/{settings.epochs}", leave=False)
        for bi, (x, m, y) in enumerate(bar):
            if settings.max_train_batches and bi >= settings.max_train_batches:
                break
            x, m, y = x.to(device), m.to(device), y.to(device)
            optim.zero_grad(set_to_none=True)
            with amp_ctx():
                loss = criterion(model(x, m).float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optim)
            scaler.update()
            run_loss += loss.item() * len(x)
            n += len(x)
            bar.set_postfix(loss=f"{run_loss / n:.4f}")
        sched.step()
        val_auc, per_cfg = validate(model, data, split["val"], device, settings.infer_batch_size)
        rec = dict(epoch=epoch, train_loss=run_loss / max(n, 1), val_macro_auroc=val_auc,
                   val_auroc_by_leads={str(k): v for k, v in per_cfg.items()}, lr=sched.get_last_lr()[0],
                   seconds=time.time() - t0)
        history.append(rec)
        flag = ""
        if val_auc > best:
            best = val_auc
            save_checkpoint(ckpt_path, model, data.classes,
                            dict(epoch=epoch, val_macro_auroc=val_auc, val_auroc_by_leads=per_cfg, pos_weight=pos_weight.cpu().numpy().tolist(),
                                 settings={k: v for k, v in settings.__dict__.items() if isinstance(v, (int, float, str, bool, type(None)))}))
            flag = "  <- best"
        print(f"[train] epoch {epoch:3d} loss {rec['train_loss']:.4f} | fold-9 macro AUROC {val_auc:.4f} "
              f"({', '.join(f'{k}L:{v:.3f}' for k, v in per_cfg.items())}) | {rec['seconds']:.0f}s{flag}")
        (out / "train_history.json").write_text(json.dumps(history, indent=2))
    _plot_history(history, out / "training_curves.png")
    print(f"[train] best fold-9 macro AUROC {best:.4f} -> {ckpt_path}")
    return ckpt_path


def _plot_history(history, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(ep, [h["train_loss"] for h in history], marker="o")
    ax[0].set(title="Training loss (folds 1-8)", xlabel="epoch")
    ax[1].plot(ep, [h["val_macro_auroc"] for h in history], marker="o", color="C1")
    ax[1].set(title="Fold-9 macro AUROC (mean of 12/6/4/3/2 leads)", xlabel="epoch")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    C.add_common_args(ap)
    ap.add_argument("--max-train-batches", type=int, default=None)
    args = ap.parse_args()
    s = C.settings_from_args(args)
    if args.max_train_batches:
        s = s.with_overrides(max_train_batches=args.max_train_batches)
    train(s)


if __name__ == "__main__":
    main()
