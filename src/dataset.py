"""PTB-XL loader, SCP diagnostic-subclass mapper, resampling, per-lead z-scoring and lead masking.

Pipeline for one recording (done once, cached to .npy):
    wfdb read -> re-order channels by lead name -> resample to SIGNAL_LEN -> NaN->0
    -> per-lead z-score (flat / all-zero leads stay exactly 0, no division by zero)

Lead masking is applied *after* normalisation, on the fly (see `apply_lead_config`). Together with the
binary lead-presence mask handed to the model this lets the network tell "lead missing" from "flat lead".
"""
from __future__ import annotations

import ast
import json
import multiprocessing as mp
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset
from tqdm import tqdm

from . import config as C

import warnings

import wfdb


def _wfdb_read(path: str):
    """Read a WFDB record as a legacy `Record` (p_signal, sig_name) across wfdb 3.x - 6.x."""
    if hasattr(wfdb, "rdrecord"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return wfdb.rdrecord(path)
    return wfdb.read_record(path, layout="uniform").to_legacy_record()  # pragma: no cover

_CANON_IDX = {n.upper(): i for i, n in enumerate(C.LEAD_NAMES)}


# --------------------------------------------------------------------------------------
# Signal processing
# --------------------------------------------------------------------------------------
def resample_signal(sig: np.ndarray, target_len: int = C.SIGNAL_LEN) -> np.ndarray:
    """Resample (T, leads) -> (target_len, leads) with an anti-aliasing polyphase filter."""
    t = sig.shape[0]
    if t == target_len:
        return sig
    return resample_poly(sig, up=target_len, down=t, axis=0)


def zscore_per_lead(sig: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Per-lead z-score of a (leads, T) array. Leads with ~zero variance (flat / zero-masked)
    are returned as exact zeros instead of exploding through a division by ~0."""
    mean = sig.mean(axis=1, keepdims=True)
    std = sig.std(axis=1, keepdims=True)
    valid = std > eps
    out = (sig - mean) / np.where(valid, std, 1.0)
    out = np.where(valid, out, 0.0)
    return out.astype(np.float32)


def preprocess_signal(sig_tl: np.ndarray, sig_names: Sequence[str]) -> np.ndarray:
    """(T, 12) raw wfdb signal -> (12, SIGNAL_LEN) normalised float32 in canonical lead order."""
    names = [n.strip().upper() for n in sig_names]
    if all(n in names for n in _CANON_IDX):
        order = [names.index(n.upper()) for n in C.LEAD_NAMES]
        sig_tl = sig_tl[:, order]
    sig_tl = np.nan_to_num(sig_tl, nan=0.0, posinf=0.0, neginf=0.0)
    sig_tl = resample_signal(sig_tl, C.SIGNAL_LEN)
    return zscore_per_lead(sig_tl.T)


def _load_one(task: Tuple[str, str]) -> np.ndarray:
    root, rel = task
    rec = _wfdb_read(str(Path(root) / rel))
    return preprocess_signal(rec.p_signal, rec.sig_name)


def apply_lead_config(x: np.ndarray, active: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    """Zero every lead that is not in `active` (after normalisation). Returns (x*mask, mask[12])."""
    mask = np.zeros(C.NUM_LEADS, dtype=np.float32)
    mask[list(active)] = 1.0
    return x * mask[:, None], mask


# --------------------------------------------------------------------------------------
# Metadata / labels
# --------------------------------------------------------------------------------------
def load_metadata(root: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)
    scp = pd.read_csv(root / "scp_statements.csv", index_col=0)
    scp = scp[scp["diagnostic"] == 1.0].copy()
    return df, scp


def diagnostic_subclasses(scp_diag: pd.DataFrame) -> List[str]:
    return sorted(scp_diag["diagnostic_subclass"].dropna().unique().tolist())


def build_label_matrix(df: pd.DataFrame, scp_diag: pd.DataFrame, classes: List[str], min_likelihood: float) -> np.ndarray:
    code_to_cls = scp_diag["diagnostic_subclass"].dropna().to_dict()
    cls_idx = {c: i for i, c in enumerate(classes)}
    y = np.zeros((len(df), len(classes)), dtype=np.float32)
    for r, codes in enumerate(df["scp_codes"].values):
        for code, lik in codes.items():
            if code in code_to_cls and lik >= min_likelihood:
                y[r, cls_idx[code_to_cls[code]]] = 1.0
    return y


def resolve_serious_conditions(classes: List[str], scp_diag: pd.DataFrame) -> List[Dict[str, object]]:
    """Validate the SERIOUS_CONDITIONS from config against the subclasses in scp_statements.csv."""
    resolved = []
    for name, spec in C.SERIOUS_CONDITIONS.items():
        candidates = [name, *spec["aliases"]]
        hit = next((c for c in candidates if c in classes), None)
        if hit is None:
            raise ValueError(f"Serious condition '{name}' (aliases {spec['aliases']}) not found in scp_statements.csv "
                             f"diagnostic subclasses: {classes}")
        members = scp_diag[scp_diag["diagnostic_subclass"] == hit]
        resolved.append(dict(
            requested=name, subclass=hit, is_mi=name in C.MI_CONDITIONS, justification=spec["justification"],
            statements={k: str(v) for k, v in members["description"].items()},
        ))
    return resolved


def print_serious_conditions(resolved: List[Dict[str, object]], echo: bool = True) -> str:
    lines = ["SERIOUS CONDITIONS (verified against scp_statements.csv, diagnostic == 1)", "-" * 78]
    for r in resolved:
        tag = " [MI]" if r["is_mi"] else ""
        alias = "" if r["requested"] == r["subclass"] else f" (requested '{r['requested']}', PTB-XL name '{r['subclass']}')"
        lines.append(f"* {r['subclass']}{tag}{alias}")
        lines.append(f"    SCP statements: " + "; ".join(f"{k} = {v}" for k, v in r["statements"].items()))
        lines.append(f"    Why serious   : {r['justification']}")
    text = "\n".join(lines)
    if echo:
        print(text)
    return text


# --------------------------------------------------------------------------------------
# Data container (+ on-disk cache of normalised, resampled signals)
# --------------------------------------------------------------------------------------
class PTBXLData:
    """Holds labels, folds and the normalised signals (N, 12, 1000) for both sampling rates."""

    def __init__(self, settings: C.Settings, verbose: bool = True):
        self.settings = settings
        self.root = C.find_data_root(settings.data_dir)
        if verbose:
            print(f"[data] PTB-XL root: {self.root}")
        df, scp_diag = load_metadata(self.root)
        self.classes = diagnostic_subclasses(scp_diag)
        self.class_idx = {c: i for i, c in enumerate(self.classes)}
        labels = build_label_matrix(df, scp_diag, self.classes, settings.min_likelihood)
        keep = np.ones(len(df), dtype=bool)
        if settings.drop_unlabeled:
            keep = labels.sum(1) > 0
        df, labels = df[keep], labels[keep]
        if settings.subset is not None:
            df, labels = self._subsample(df, labels, settings.subset, settings.seed)
        self.df = df
        self.ids = df.index.values
        self.folds = df["strat_fold"].values.astype(int)
        self.labels = labels
        self.serious = resolve_serious_conditions(self.classes, scp_diag)
        self.serious_idx = [self.class_idx[r["subclass"]] for r in self.serious]
        self.mi_idx = [self.class_idx[r["subclass"]] for r in self.serious if r["is_mi"]]
        self.serious_text = print_serious_conditions(self.serious, echo=False)
        if verbose:
            print(f"[data] {len(df)} labelled records | {len(self.classes)} diagnostic subclasses: {self.classes}")
            print(self.serious_text)
        self.signals: Dict[int, np.ndarray] = {rate: self._load_signals(rate, verbose) for rate in C.SAMPLING_RATES}

    # ------------------------------------------------------------------
    @staticmethod
    def _subsample(df, labels, subset, seed):
        n_tr, n_va, n_te = subset
        rng = np.random.default_rng(seed)
        folds = df["strat_fold"].values
        sel = []
        for mask, n in ((np.isin(folds, C.TRAIN_FOLDS), n_tr), (folds == C.VAL_FOLD, n_va), (folds == C.TEST_FOLD, n_te)):
            idx = np.where(mask)[0]
            # keep every record carrying a serious-ish rare class eligible; plain random is enough here
            sel.append(rng.choice(idx, size=min(n, len(idx)), replace=False))
        sel = np.sort(np.concatenate(sel))
        return df.iloc[sel], labels[sel]

    def _cache_paths(self, rate: int) -> Tuple[Path, Path]:
        d = Path(self.settings.cache_dir)
        d.mkdir(parents=True, exist_ok=True)
        tag = self.settings.cache_tag
        return d / f"{tag}_{rate}hz.npy", d / f"{tag}_{rate}hz_ids.json"

    def _open(self, npy: Path) -> np.ndarray:
        """Fully in RAM when settings.ram_cache (no disk reads during epochs), otherwise memory-mapped."""
        return np.load(npy) if self.settings.ram_cache else np.load(npy, mmap_mode="r")

    def _load_signals(self, rate: int, verbose: bool) -> np.ndarray:
        npy, idjson = self._cache_paths(rate)
        if npy.exists() and idjson.exists():
            cached_ids = json.loads(idjson.read_text())
            if cached_ids == [int(i) for i in self.ids]:
                arr = self._open(npy)
                if arr.shape == (len(self.ids), C.NUM_LEADS, C.SIGNAL_LEN):
                    if verbose:
                        print(f"[data] using cache {npy.name} {arr.shape}")
                    return arr
        col = "filename_lr" if rate == 100 else "filename_hr"
        tasks = [(str(self.root), rel) for rel in self.df[col].values]
        tmp = npy.with_suffix(".tmp.npy")
        arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(len(tasks), C.NUM_LEADS, C.SIGNAL_LEN))
        nw = self.settings.cache_workers
        if verbose:
            print(f"[data] building {rate} Hz cache for {len(tasks)} records with {nw} workers -> {npy}")
        if nw <= 1:
            for i, t in enumerate(tqdm(tasks, desc=f"read {rate}Hz")):
                arr[i] = _load_one(t)
        else:
            with mp.get_context("spawn").Pool(nw) as pool:
                for i, x in enumerate(tqdm(pool.imap(_load_one, tasks, chunksize=16), total=len(tasks), desc=f"read {rate}Hz")):
                    arr[i] = x
        arr.flush()
        del arr
        os.replace(tmp, npy)
        idjson.write_text(json.dumps([int(i) for i in self.ids]))
        return self._open(npy)

    # ------------------------------------------------------------------
    def fold_indices(self, folds) -> np.ndarray:
        return np.where(np.isin(self.folds, list(np.atleast_1d(folds))))[0]

    def split_indices(self) -> Dict[str, np.ndarray]:
        return dict(train=self.fold_indices(C.TRAIN_FOLDS), val=self.fold_indices(C.VAL_FOLD),
                    test=self.fold_indices(C.TEST_FOLD))

    def eval_tensors(self, indices: np.ndarray, rate: int, n_leads: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Deterministic (x, mask) tensors for one (sampling rate, lead configuration)."""
        mask = np.zeros(C.NUM_LEADS, dtype=np.float32)
        mask[C.LEAD_CONFIGS[n_leads]] = 1.0
        x = np.asarray(self.signals[rate][indices], dtype=np.float32) * mask[None, :, None]
        m = np.broadcast_to(mask, (len(indices), C.NUM_LEADS)).copy()
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(m)


class ECGTrainDataset(Dataset):
    """Training dataset: every access draws a random sampling rate and a random lead configuration."""

    def __init__(self, data: PTBXLData, indices: np.ndarray, settings: C.Settings, augment: bool = True):
        self.data, self.indices, self.augment = data, indices, augment
        self.cfg_keys = list(settings.lead_probs.keys())
        p = np.array([settings.lead_probs[k] for k in self.cfg_keys], dtype=np.float64)
        self.cfg_p = p / p.sum()
        self._rng: Optional[np.random.Generator] = None
        self._rng_seed: Optional[int] = None

    def _get_rng(self) -> np.random.Generator:
        seed = torch.initial_seed() % (2 ** 32)   # differs per DataLoader worker and per epoch
        if self._rng is None or seed != self._rng_seed:
            self._rng, self._rng_seed = np.random.default_rng(seed), seed
        return self._rng

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        rng = self._get_rng()
        idx = self.indices[i]
        rate = C.SAMPLING_RATES[rng.integers(len(C.SAMPLING_RATES))]
        x = np.array(self.data.signals[rate][idx], dtype=np.float32)
        if self.augment:
            x = x * rng.uniform(0.9, 1.1, size=(C.NUM_LEADS, 1)).astype(np.float32)
            x = x + rng.normal(0.0, 0.02, size=x.shape).astype(np.float32)
        cfg = self.cfg_keys[rng.choice(len(self.cfg_keys), p=self.cfg_p)]
        x, mask = apply_lead_config(x, C.LEAD_CONFIGS[cfg])   # zeroing happens AFTER normalisation/augmentation
        return torch.from_numpy(x), torch.from_numpy(mask), torch.from_numpy(self.data.labels[idx])
