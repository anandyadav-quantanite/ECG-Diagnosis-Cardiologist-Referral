# Project 8 - ECG diagnosis that knows when to defer to a cardiologist

A single PyTorch model (1D ResNet + Squeeze-and-Excitation + MC-Dropout) that

* reads **PTB-XL v1.0.3** ECGs at **100 Hz or 500 Hz**, with **12 / 6 / 4 / 3 / 2 leads**,
* predicts the 23 diagnostic **subclasses** (multi-label),
* is **calibrated** post hoc (temperature scaling on fold 9),
* and **defers** (refers) at most **20 %** of cases to a cardiologist using a composite score of
  *uncertainty* (predictive entropy + MC-dropout variance) and *clinical risk* (probability of a serious condition).

Only PTB-XL is used. Splits: train = `strat_fold` 1-8, validation / calibration / threshold tuning = fold 9,
final test = fold 10 (only touched by `evaluate.py` and `interpretability.py`).

> ## Full results: [`outputs/REPORT.md`](outputs/REPORT.md)
> Serious-condition definitions and clinical justification, training, calibration, per-lead results, baseline
> comparison and Grad-CAM plots in one document. Per-sampling-rate rows: [`outputs/evaluation/results_summary.md`](outputs/evaluation/results_summary.md).

### Fold-10 summary (pooled over 100 Hz and 500 Hz, 2 158 test records)

| Leads | Macro AUROC | ECE | Referral rate % | Missed serious % | Missed MI % | MI cases referred % | Cap clamp used |
|---|---|---|---|---|---|---|---|
| 12 | 0.906 | 0.007 | 18.4 | 24.2 | 14.9 | 52.3 | no |
| 6 | 0.886 | 0.007 | 19.6 | 24.3 | 15.5 | 51.3 | yes (500 Hz) |
| 4 | 0.906 | 0.007 | 18.3 | 24.8 | 14.8 | 52.7 | no |
| 3 | 0.902 | 0.007 | 18.7 | 24.2 | 14.8 | 52.8 | no |
| 2 | 0.878 | 0.007 | 19.9 | 23.2 | 15.6 | 51.0 | yes (500 Hz) |

Referral rate is <= 20 % in every configuration and at both sampling rates (max 19.97 %). "Missed" = share of the
*cleared* (not referred) cases that truly have a serious condition / MI; serious conditions are 37 % of the test fold
(MI 25 %), and random referral at the same budget would miss 36.7 % / 25.5 %. ECE is computed over all sample x class
pairs, so it is dominated by confident negatives (see the reliability diagrams).
"Cap clamp used" = the fixed fold-9 threshold alone would have exceeded 20 % on that row, so the top-20 % cap applied.

| Calibration (fold 9, before / after temperature scaling) | Risk-coverage (fold 10) |
|---|---|
| ![reliability diagrams](outputs/calibration/reliability_before_after.png) | ![risk coverage](outputs/evaluation/risk_coverage.png) |

| Grad-CAM: high-risk MI prediction | Grad-CAM: uncertain case referred to a cardiologist |
|---|---|
| ![Grad-CAM MI](outputs/interpretability/gradcam_high_risk_MI.png) | ![Grad-CAM uncertain](outputs/interpretability/gradcam_uncertain_referred.png) |

![training curves](outputs/training_curves.png)

These numbers are from the committed run in `outputs/`; re-running the pipeline will reproduce them closely, not bit-exactly.

## Setup

```powershell
pip install -r requirements.txt
```

PTB-XL is auto-detected: the code searches `./data/` (and sub-folders, e.g.
`data/ptb-xl-1.0.3/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/`) for `ptbxl_database.csv`
and `scp_statements.csv`. Override with `--data-dir PATH` or the `PTBXL_DIR` environment variable.

## Hardware notes (NVIDIA T1200 4 GB, 32 GB RAM, Windows)

* **Install the CUDA build of PyTorch.** A `+cpu` build silently falls back to the CPU (`train.py` prints a warning):
  `pip install torch --index-url https://download.pytorch.org/whl/cu128`, then check with
  `python -c "import torch; print(torch.cuda.is_available())"`.
* Defaults: `batch_size = 64`, `epochs = 30`, FP16 mixed precision (`torch.autocast('cuda', dtype=torch.float16)` +
  `GradScaler`, the current spelling of `torch.cuda.amp.autocast`) for training **and** MC-dropout inference -
  **but only if it passes a numerical self-test** (`utils.amp_selftest`, FP16 vs FP32 at the real batch sizes).
  On the T1200 with torch 2.8 / 2.11 (+cu128, cuDNN 9.10 / 9.19) it does *not*: FP16 `Conv1d` with 128 input
  channels and kernel 7 returned NaN / wrong values, so the code automatically uses FP32 (printed as
  `mixed precision ... False (disabled: failed FP16 self-test)`). FP32 is correct and fast here (~35-45 s/epoch,
  ~0.4 GB VRAM at batch 64), so nothing is lost. `Settings.amp = False` skips the test.
  The inference batch is 256 (`Settings.infer_batch_size`).
* All preprocessed waveforms (both sampling rates, about 2 GB) are loaded into system RAM, so epochs never read the
  disk (`Settings.ram_cache`).
* `DataLoader(num_workers=0)` is hard-coded, so there are no Windows multiprocessing hangs. The only multi-process step
  is the one-time cache build (`--cache-workers 1` makes it single-process).
* Only one checkpoint, `outputs/best_model.pt`, is ever written.

## Run

```powershell
# 1) sanity check: tiny subset, 1 epoch, ~1 min (outputs go to ./outputs_dryrun)
python run_pipeline.py --dry-run

# 2) full pipeline (GPU recommended): train -> calibrate -> evaluate -> interpret -> report
python run_pipeline.py

# 2b) CPU-friendly preset (base-width 32, 20 epochs, 10 MC samples)
python run_pipeline.py --cpu-fast

# individual stages
python -m src.train --epochs 30
python -m src.calibrate_refer
python -m src.evaluate
python -m src.interpretability
python run_pipeline.py --stages calibrate evaluate interpret     # re-use an existing checkpoint
```

The first run builds a cache of the resampled + normalised signals in `./cache/` (21 388 records x 2 sampling rates,
about 1 GB each, ~3-5 min with 8 processes); later runs reuse it.

Timing measured on a 16-core CPU (no GPU): ResNet18 width 64 ~3.4 min/epoch, width 32 ~2.1 min/epoch; MC inference on
fold 9 and fold 10 is `5 leads x 2 rates x (1 + S)` passes each (about 1500 records/s at width 32). On a GPU everything is
roughly 10-30x faster.

Useful flags: `--arch resnet34`, `--base-width`, `--epochs`, `--mc-samples`, `--batch-size`,
`--output-dir`, `--seed`; `python -m src.calibrate_refer --temperature-mode per_class --target-referral-rate 0.185`.

### Outputs (`./outputs/`)

| path | content |
|---|---|
| `best_model.pt` | the single checkpoint kept: best fold-9 macro AUROC (mean over 12/6/4/3/2 leads), overwritten on improvement |
| `train_history.json`, `training_curves.png` | per-epoch loss / validation AUROC |
| `calibration/reliability_before_after.png` | reliability diagrams before vs. after temperature scaling |
| `calibration/calibration_summary.csv` | T, NLL, ECE before/after, thresholds, fold-9 referral rate |
| `calibration/policy.json`, `policy_refs.npz` | fitted calibration + referral policy |
| `evaluation/results_by_leads_and_rate.csv`, `results_summary.md` | fold-10 table (5 lead configs x {100, 500, both} Hz) |
| `evaluation/policy_comparison.csv/.md` | composite policy vs. uncertainty-only / risk-only / random at equal referral budget |
| `evaluation/risk_coverage.png` | missed serious / MI rate vs. referral rate of the composite policy, per lead configuration (baselines are in `policy_comparison.md`) |
| `interpretability/gradcam_*.png`, `region_attribution.txt` | Grad-CAM for a high-risk MI case and an uncertain referred case |
| `REPORT.md` | everything above in one document |

## Methodology

**Labels.** All `scp_statements.csv` rows with `diagnostic == 1` are mapped to their `diagnostic_subclass`
(23 subclasses: AMI, CLBBB, CRBBB, ILBBB, IMI, IRBBB, ISCA, ISCI, ISC_, IVCD, LAFB/LPFB, LAO/LAE, LMI, LVH, NORM, NST_,
PMI, RAO/RAE, RVH, SEHYP, STTC, WPW, _AVB). A record has a subclass if any of its SCP codes maps to it (likelihood >= 0, as
in the PTB-XL benchmark; `Settings.min_likelihood`). The 411 records without any diagnostic statement are dropped
(`Settings.drop_unlabeled`), leaving 21 388 records.

**Signals.** `filename_lr` (100 Hz, 1000 samples) and `filename_hr` (500 Hz, 5000 samples) are read with `wfdb`, channels are
re-ordered **by lead name** into the canonical order `I, II, III, aVL, aVR, aVF, V1..V6` (the raw files store
`aVR, aVL`; re-ordering by name guarantees the index lists below are correct by name), resampled to 1000 samples with an
anti-aliasing polyphase filter and z-scored per lead. Leads with ~zero variance (flat or zero-masked) become exact zeros
instead of dividing by ~0.

**Lead / rate robustness.** Normalisation happens *before* masking. While training every sample draws a random sampling
rate (100/500 Hz, 50/50) and a random lead configuration (12 leads 30 %, 6/4/3/2 leads 17.5 % each); leads outside the
configuration are set to `0.0`. The model additionally receives a binary **lead-presence mask** (12 extra input channels),
so a *missing* lead (mask 0) is distinguishable from a *flat* lead (mask 1, signal 0):

| leads | indices | channels |
|---|---|---|
| 12 | 0-11 | all |
| 6 | `[0,1,2,4,3,5]` | I, II, III, aVR, aVL, aVF |
| 4 | `[0,1,2,7]` | I, II, III, V2 |
| 3 | `[0,1,7]` | I, II, V2 |
| 2 | `[0,1]` | I, II |

**Model.** ResNet1D-18 (or -34) with BatchNorm, ReLU, SE block in every residual block, dropout `p = 0.2` inside every block
and before the classifier (kept active at inference for MC-dropout), avg+max pooling, 23 raw logits. Input `(B, 12, 1000)`
plus `(B, 12)` lead mask (inferred from zeros if omitted).

**Training.** `BCEWithLogitsLoss(pos_weight = neg/pos on folds 1-8, clipped at 50)`, AdamW, cosine LR, AMP on CUDA
(CPU/MPS fall back to fp32), light augmentation (per-lead gain 0.9-1.1, Gaussian noise). Checkpoint = best fold-9 macro
AUROC averaged over the 12/6/4/3/2-lead evaluations.

**Calibration (fold 9).** One temperature `T` per lead configuration (or per class with `--temperature-mode per_class`)
minimising the BCE NLL. Because `pos_weight` inflates positive probabilities by a roughly constant odds factor, which a
temperature alone cannot undo, logits are first shifted by the fixed per-class offset `-log(pos_weight_c)`
(`Settings.prior_correction`, no extra fitted parameters). Reliability diagrams and ECE (15 equal-width bins over all
sample x class pairs) are reported before/after.

**Deferral Risk Score.** For every recording and lead configuration:

* `entropy` = mean over classes of the binary predictive entropy of the calibrated probabilities,
* `variance` = mean over classes of the variance of the MC-dropout probabilities (S passes),
* `risk` = max calibrated probability over the serious conditions, with the MI subclasses (AMI, IMI, LMI, PMI)
  weighted **2.0x** relative to the other serious conditions (`Settings.mi_risk_weight`; not clipped, so MI cases stay ordered),
* each part is mapped to [0, 1] by its empirical CDF on fold 9, `score = w_e*entropy + w_v*variance + w_r*risk`.

The weights come from a small grid search on fold 9 (each >= 0.1) minimising
`missed_serious + 2 * missed_MI` at the target rate. The referral threshold of each lead configuration is the fold-9
quantile giving an **18.5 %** referral rate (`Settings.target_referral_rate`, leaving head-room for fold 10). A hard cap
is also enforced at decision time: if more than 20 % of a batch/test set would be referred, only the top-20 % highest
scores are referred. The 18.5 % target makes the cap rare but does not rule it out: fold 10 is a different sample, so on
some lead configurations the fixed threshold refers slightly more than on fold 9.
`cap_triggered` in the result tables shows when that happened. Note this makes the cap a queue-level guarantee (it needs
the whole evaluated set); the threshold alone is the deployable per-case rule.

**Metrics (fold 10).** Macro AUROC, ECE, referral rate (checked <= 20 %), **missed serious rate** = share of *cleared*
(non-referred) cases that truly have a serious condition, **missed MI rate** = same for AMI/IMI/LMI/PMI. As context the
tables also list the share of true serious / MI cases that were referred and compare with uncertainty-only, risk-only and
random referral at an equal referral budget. Evaluated for each of 12/6/4/3/2 leads at 100 Hz, at 500 Hz and pooled.

**Interpretability.** 1D Grad-CAM on the last residual stage (`forward_features` / `classify`), up-sampled to the 1000-step
timeline, plus gradient x input saliency. QRS centres are detected from slope energy and fixed beat-relative windows
(P: -220..-80 ms, QRS: -50..+60 ms, ST: +80..+220 ms, T: +220..+400 ms) are used to report what share of the Grad-CAM mass
falls on each waveform region. Region windows are a heuristic, not a delineation algorithm.

## Serious conditions and clinical justification

Names are verified against `scp_statements.csv` at runtime and printed when the data loads (see `REPORT.md`). The task
names `AVB`; in PTB-XL the subclass is called `_AVB` (1st/2nd/3rd degree AV block) and the code resolves this alias.

| subclass | PTB-XL statements | why it must not be auto-cleared |
|---|---|---|
| AMI (MI) | ASMI, AMI, ALMI, INJAS, INJAL, INJLA | anterior (LAD) infarction: large myocardium at risk, pump failure / VT-VF, time-critical reperfusion |
| IMI (MI) | IMI, ILMI, IPLMI, IPMI, INJIN, INJIL | inferior (RCA/LCx) infarction: bradyarrhythmia, AV block, RV involvement |
| LMI (MI) | LMI | lateral infarction: electrically subtle but same mortality risk |
| PMI (MI) | PMI | posterior infarction: only reciprocal V1-V3 changes, classically missed |
| ISCA | ISCAL, ISCAS, ISCLA, ISCAN | anterior / anterolateral ischemia: possible unstable angina / NSTEMI |
| ISCI | ISCIN, ISCIL | inferior / inferolateral ischemia: possible ACS |
| ISC_ | ISC_ | non-specific ischemic changes: ACS cannot be excluded, conservative default |
| CLBBB | CLBBB | (new) LBBB with chest pain is an MI-equivalent, masks ischemia, often structural disease / HF |
| CRBBB | CRBBB | can indicate pulmonary embolism / right-heart strain or conduction disease, can mask ischemia |
| _AVB | 1AVB, 2AVB, 3AVB | higher grades cause syncope / asystole and need pacing; complication of inferior MI |

Edit `SERIOUS_CONDITIONS` / `MI_CONDITIONS` in `src/config.py` to change the list (not included on purpose: WPW, IVCD,
LAFB/LPFB, hypertrophy classes - add them if your clinical policy considers them serious).

## Caveats

* The calibration, composite weights and thresholds are all fitted on fold 9; fold 10 is a clean hold-out, but its referral
  rate can still differ slightly from fold 9 (that is what the 18.5 % target plus the 20 % hard cap are for; check the
  `cap_triggered` column).
* ECE is computed over all sample x class pairs, so it is dominated by confident negatives and looks very small; read it
  together with the reliability diagrams.
* Results are not bit-exact across machines (GPU kernels are non-deterministic) but should be very close.
* "Missed rate among cleared cases" depends on prevalence (serious conditions are common in PTB-XL, roughly 37 % of
  records), so compare it with the random-referral row in `policy_comparison.md`.
* Confidently predicted serious cases are referred as well (the policy's job is to decide what the system may clear on
  its own), so a high referral share is expected to be dominated by serious / uncertain ECGs.
* This is a research prototype on a public dataset, not a validated medical device.
