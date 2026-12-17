"""Central configuration: paths, hyper-parameters, lead mappings, serious-condition definitions.

Everything that more than one stage needs lives here so the stages
(train -> calibrate -> evaluate -> interpret) always agree with each other.
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------------------------
# Signal / lead definitions
# --------------------------------------------------------------------------------------
# Canonical channel order used by the whole project (the order given in the task spec).
# NOTE: the raw PTB-XL files store the limb leads as I, II, III, aVR, aVL, aVF. The loader
# re-orders channels *by lead name* into this canonical order, so the index lists below are
# always correct by name regardless of the on-disk order.
LEAD_NAMES: List[str] = ["I", "II", "III", "aVL", "aVR", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
NUM_LEADS = 12
SIGNAL_LEN = 1000          # unified length: 10 s @ 100 Hz  (500 Hz signals are resampled to this)
SAMPLING_RATES: Tuple[int, ...] = (100, 500)

# Lead configurations: number of leads -> channel indices that stay active.
LEAD_CONFIGS: Dict[int, List[int]] = {
    12: list(range(12)),
    6: [0, 1, 2, 4, 3, 5],   # I, II, III, aVR, aVL, aVF
    4: [0, 1, 2, 7],         # I, II, III, V2
    3: [0, 1, 7],            # I, II, V2
    2: [0, 1],               # I, II
}
LEAD_CONFIG_KEYS: List[int] = [12, 6, 4, 3, 2]  # explicit order for reports

# --------------------------------------------------------------------------------------
# Folds (strict, as required by the task)
# --------------------------------------------------------------------------------------
TRAIN_FOLDS = tuple(range(1, 9))   # 1..8
VAL_FOLD = 9                       # validation + calibration + referral-threshold tuning
TEST_FOLD = 10                     # final test, never touched before evaluate.py

# --------------------------------------------------------------------------------------
# Serious conditions
# --------------------------------------------------------------------------------------
# Keys are the *requested* names. `aliases` lists the names under which the same subclass
# appears in scp_statements.csv (PTB-XL calls the AV-block subclass "_AVB", not "AVB").
# The dataset module resolves/validates every entry against scp_statements.csv at runtime.
SERIOUS_CONDITIONS: Dict[str, Dict[str, object]] = {
    "AMI": dict(
        aliases=(),
        justification="Anterior myocardial infarction (LAD territory): large myocardium at risk, "
        "high risk of pump failure and ventricular arrhythmia; outcome is time-critical (reperfusion).",
    ),
    "IMI": dict(
        aliases=(),
        justification="Inferior myocardial infarction (RCA/LCx): risk of bradyarrhythmia, AV block and "
        "right-ventricular involvement; needs urgent cath-lab / nitrate-caution decisions.",
    ),
    "LMI": dict(
        aliases=(),
        justification="Lateral myocardial infarction (LCx/diagonal): can be electrically subtle yet carries the "
        "same mortality risk as other MI territories; a miss delays reperfusion.",
    ),
    "PMI": dict(
        aliases=(),
        justification="Posterior myocardial infarction: classically under-recognised (only reciprocal V1-V3 "
        "changes), so false reassurance is especially dangerous.",
    ),
    "ISCA": dict(
        aliases=(),
        justification="Anterior/anterolateral/anteroseptal ischemia (LAD): ST-T changes that may represent "
        "unstable angina or evolving NSTEMI; needs clinical correlation and troponin work-up.",
    ),
    "ISCI": dict(
        aliases=(),
        justification="Inferior / inferolateral ischemia: ischemic ST-T changes of the RCA/LCx territory; "
        "possible acute coronary syndrome that should not be auto-cleared.",
    ),
    "ISC_": dict(
        aliases=(),
        justification="Non-specific ischemic changes: potential acute coronary syndrome when the territory is "
        "unclear; conservative handling is the safe default.",
    ),
    "CLBBB": dict(
        aliases=(),
        justification="Complete left bundle branch block: a (new) LBBB with chest pain is an MI-equivalent, it "
        "masks ST-segment interpretation of ischemia, and often signals structural heart disease / HF.",
    ),
    "CRBBB": dict(
        aliases=(),
        justification="Complete right bundle branch block: may indicate pulmonary embolism / right-heart strain or "
        "conduction-system disease, and can mask co-existing ischemia.",
    ),
    "AVB": dict(
        aliases=("_AVB",),
        justification="Atrioventricular block (1st/2nd/3rd degree; subclass `_AVB` in PTB-XL): higher grades cause "
        "syncope or asystole and may require pacing; also a complication of inferior MI.",
    ),
}
MI_CONDITIONS: Tuple[str, ...] = ("AMI", "IMI", "LMI", "PMI")


# --------------------------------------------------------------------------------------
# Run settings
# --------------------------------------------------------------------------------------
@dataclass
class Settings:
    # ---- paths
    data_dir: Optional[str] = None            # auto-detected when None
    output_dir: str = str(PROJECT_ROOT / "outputs")
    cache_dir: str = str(PROJECT_ROOT / "cache")
    cache_tag: str = "full"
    cache_workers: int = max(1, min(8, (os.cpu_count() or 2) // 2))   # only used once, to build the .npy cache
    ram_cache: bool = True                    # load the preprocessed waveforms fully into system RAM (~2 GB)

    # ---- data
    drop_unlabeled: bool = True               # drop records without any diagnostic statement
    min_likelihood: float = 0.0               # SCP likelihood threshold (0 = like the PTB-XL benchmark)
    subset: Optional[Tuple[int, int, int]] = None  # (n_train, n_val, n_test) random subset; None = everything

    # ---- model
    arch: str = "resnet18"                    # "resnet18" | "resnet34"
    base_width: int = 64
    dropout: float = 0.2                      # also the Monte-Carlo-dropout rate
    se_reduction: int = 8

    # ---- training
    epochs: int = 30
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-2
    max_pos_weight: float = 50.0
    seed: int = 42
    # sampling probability of each lead config while training (keys of LEAD_CONFIGS)
    lead_probs: Dict[int, float] = field(
        default_factory=lambda: {12: 0.30, 6: 0.175, 4: 0.175, 3: 0.175, 2: 0.175}
    )
    amp: bool = True
    max_train_batches: Optional[int] = None   # debugging aid
    val_mc: bool = False                      # (kept for completeness; validation is deterministic)

    # ---- calibration / referral
    mc_samples: int = 20
    infer_batch_size: int = 256
    prior_correction: bool = True             # subtract log(pos_weight) from logits before temperature scaling
    temperature_mode: str = "global"          # "global" (one T per lead config) | "per_class"
    target_referral_rate: float = 0.185       # tuned on fold 9; leaves head-room so fold 10 stays <= 20 % without the cap
    max_referral_rate: float = 0.20           # hard cap
    mi_risk_weight: float = 2.0               # MI probability is weighted 2x vs non-MI serious conditions in the risk term
    mi_objective_weight: float = 2.0          # MI misses count double in the weight search objective
    weight_grid_step: float = 0.1
    min_component_weight: float = 0.1

    # ---- interpretability
    max_interpret_cases: int = 1

    def with_overrides(self, **kw) -> "Settings":
        return replace(self, **kw)

    @property
    def out(self) -> Path:
        return Path(self.output_dir)

    @property
    def checkpoint_path(self) -> Path:
        """The single best-model checkpoint (overwritten whenever fold-9 macro AUROC improves)."""
        return Path(self.output_dir) / "best_model.pt"


def dry_run_settings(base: Settings) -> Settings:
    """Tiny, fast settings used by --dry-run (sanity check of shapes / imports / paths)."""
    return replace(
        base,
        output_dir=str(PROJECT_ROOT / "outputs_dryrun"),
        cache_tag="dry",
        subset=(480, 160, 160),
        arch="resnet18",
        base_width=16,
        epochs=1,
        batch_size=32,
        mc_samples=3,
        infer_batch_size=128,
        cache_workers=2,
    )


def find_data_root(data_dir: Optional[str] = None) -> Path:
    """Locate the folder holding ptbxl_database.csv + scp_statements.csv (searches sub-folders)."""
    candidates: List[Path] = []
    if data_dir:
        candidates.append(Path(data_dir))
    if os.environ.get("PTBXL_DIR"):
        candidates.append(Path(os.environ["PTBXL_DIR"]))
    candidates.append(PROJECT_ROOT / "data")
    candidates.append(Path.cwd() / "data")
    for base in candidates:
        if not base.exists():
            continue
        if (base / "ptbxl_database.csv").exists() and (base / "scp_statements.csv").exists():
            return base
        # shallow breadth-first search so we never walk the 40k waveform files
        queue = [(base, 0)]
        while queue:
            cur, depth = queue.pop(0)
            if (cur / "ptbxl_database.csv").exists() and (cur / "scp_statements.csv").exists():
                return cur
            if depth >= 3:
                continue
            try:
                subdirs = sorted(p for p in cur.iterdir() if p.is_dir() and not p.name.startswith("records"))
            except OSError:
                continue
            queue.extend((p, depth + 1) for p in subdirs)
    raise FileNotFoundError(
        "Could not find ptbxl_database.csv / scp_statements.csv. Put PTB-XL in ./data/ (any sub-folder is fine), "
        "or pass --data-dir / set PTBXL_DIR."
    )


# --------------------------------------------------------------------------------------
# CLI helpers shared by every stage
# --------------------------------------------------------------------------------------
def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dry-run", action="store_true", help="tiny subset / 1 epoch sanity check")
    parser.add_argument("--data-dir", default=None, help="PTB-XL folder (auto-detected inside ./data by default)")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--arch", choices=["resnet18", "resnet34"], default=None)
    parser.add_argument("--base-width", type=int, default=None)
    parser.add_argument("--mc-samples", type=int, default=None)
    parser.add_argument("--cache-workers", type=int, default=None, help="processes used to build the signal cache")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--cpu-fast", action="store_true",
                        help="CPU-friendly preset: base-width 32, 20 epochs, 10 MC samples (explicit flags still win)")


def settings_from_args(args: argparse.Namespace) -> Settings:
    s = Settings()
    if getattr(args, "cpu_fast", False):
        s = s.with_overrides(base_width=32, epochs=20, mc_samples=10)
    if getattr(args, "dry_run", False):
        s = dry_run_settings(s)
    mapping = dict(
        data_dir="data_dir", output_dir="output_dir", cache_dir="cache_dir", epochs="epochs",
        batch_size="batch_size", arch="arch", base_width="base_width", mc_samples="mc_samples",
        cache_workers="cache_workers", seed="seed",
    )
    overrides = {k: getattr(args, a) for k, a in mapping.items() if getattr(args, a, None) is not None}
    return s.with_overrides(**overrides)
