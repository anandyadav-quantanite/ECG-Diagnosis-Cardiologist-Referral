# Project 8 - ECG diagnosis that knows when to defer (run report)

Device: `cuda` | model: `resnet18` (width 64, dropout 0.2) | MC samples: 20 | target referral 18.5% (cap 20%)

## Serious conditions

```
SERIOUS CONDITIONS (verified against scp_statements.csv, diagnostic == 1)
------------------------------------------------------------------------------
* AMI [MI]
    SCP statements: ASMI = anteroseptal myocardial infarction; AMI = anterior myocardial infarction; ALMI = anterolateral myocardial infarction; INJAS = subendocardial injury in anteroseptal leads; INJAL = subendocardial injury in anterolateral leads; INJLA = subendocardial injury in lateral leads
    Why serious   : Anterior myocardial infarction (LAD territory): large myocardium at risk, high risk of pump failure and ventricular arrhythmia; outcome is time-critical (reperfusion).
* IMI [MI]
    SCP statements: IMI = inferior myocardial infarction; ILMI = inferolateral myocardial infarction; IPLMI = inferoposterolateral myocardial infarction; IPMI = inferoposterior myocardial infarction; INJIN = subendocardial injury in inferior leads; INJIL = subendocardial injury in inferolateral leads
    Why serious   : Inferior myocardial infarction (RCA/LCx): risk of bradyarrhythmia, AV block and right-ventricular involvement; needs urgent cath-lab / nitrate-caution decisions.
* LMI [MI]
    SCP statements: LMI = lateral myocardial infarction
    Why serious   : Lateral myocardial infarction (LCx/diagonal): can be electrically subtle yet carries the same mortality risk as other MI territories; a miss delays reperfusion.
* PMI [MI]
    SCP statements: PMI = posterior myocardial infarction
    Why serious   : Posterior myocardial infarction: classically under-recognised (only reciprocal V1-V3 changes), so false reassurance is especially dangerous.
* ISCA
    SCP statements: ISCAL = ischemic in anterolateral leads; ISCAS = ischemic in anteroseptal leads; ISCLA = ischemic in lateral leads; ISCAN = ischemic in anterior leads
    Why serious   : Anterior/anterolateral/anteroseptal ischemia (LAD): ST-T changes that may represent unstable angina or evolving NSTEMI; needs clinical correlation and troponin work-up.
* ISCI
    SCP statements: ISCIN = ischemic in inferior leads; ISCIL = ischemic in inferolateral leads
    Why serious   : Inferior / inferolateral ischemia: ischemic ST-T changes of the RCA/LCx territory; possible acute coronary syndrome that should not be auto-cleared.
* ISC_
    SCP statements: ISC_ = non-specific ischemic
    Why serious   : Non-specific ischemic changes: potential acute coronary syndrome when the territory is unclear; conservative handling is the safe default.
* CLBBB
    SCP statements: CLBBB = complete left bundle branch block
    Why serious   : Complete left bundle branch block: a (new) LBBB with chest pain is an MI-equivalent, it masks ST-segment interpretation of ischemia, and often signals structural heart disease / HF.
* CRBBB
    SCP statements: CRBBB = complete right bundle branch block
    Why serious   : Complete right bundle branch block: may indicate pulmonary embolism / right-heart strain or conduction-system disease, and can mask co-existing ischemia.
* _AVB (requested 'AVB', PTB-XL name '_AVB')
    SCP statements: 1AVB = first degree AV block; 3AVB = third degree AV block; 2AVB = second degree AV block
    Why serious   : Atrioventricular block (1st/2nd/3rd degree; subclass `_AVB` in PTB-XL): higher grades cause syncope or asystole and may require pacing; also a complication of inferior MI.
```

## Training

Best epoch 15 | fold-9 macro AUROC 0.8901 | 12L 0.902, 6L 0.882, 4L 0.898, 3L 0.894, 2L 0.875

![curves](training_curves.png)

## Calibration (fold 9)

| leads | temperature | nll_before | nll_after | ece_before | ece_after | macro_auroc | threshold | fold9_referral_rate_pct | fold9_missed_serious_pct | fold9_missed_mi_pct | cap_triggered |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 12 | 1.1037 | 0.2662 | 0.1097 | 0.1246 | 0.0074 | 0.9015 | 0.7965 | 18.4995 | 24.2424 | 14.5512 | False |
| 6 | 1.0676 | 0.2884 | 0.1168 | 0.1395 | 0.0061 | 0.8820 | 0.8025 | 18.4995 | 24.6712 | 15.2373 | False |
| 4 | 1.0796 | 0.2693 | 0.1108 | 0.1291 | 0.0067 | 0.8975 | 0.7994 | 18.4995 | 24.9285 | 14.5798 | False |
| 3 | 1.0947 | 0.2676 | 0.1127 | 0.1281 | 0.0066 | 0.8943 | 0.8006 | 18.4995 | 24.6427 | 14.7513 | False |
| 2 | 1.0926 | 0.2836 | 0.1192 | 0.1374 | 0.0064 | 0.8753 | 0.8050 | 18.4995 | 24.3282 | 15.9806 | False |

![reliability](calibration/reliability_before_after.png)

## Fold-10 results (pooled over 100/500 Hz; per-rate rows in `evaluation/results_summary.md`)

| leads | macro_auroc | ece | referral_rate_pct | missed_serious_pct | missed_mi_pct | serious_caught_pct | mi_caught_pct | cap_triggered |
|---|---|---|---|---|---|---|---|---|
| 12 | 0.906 | 0.007 | 18.397 | 24.162 | 14.906 | 46.343 | 52.273 | False |
| 6 | 0.886 | 0.007 | 19.648 | 24.308 | 15.456 | 46.847 | 51.273 | True |
| 4 | 0.906 | 0.007 | 18.327 | 24.794 | 14.752 | 44.893 | 52.727 | False |
| 3 | 0.902 | 0.007 | 18.675 | 24.188 | 14.786 | 46.469 | 52.818 | False |
| 2 | 0.878 | 0.007 | 19.926 | 23.206 | 15.596 | 49.433 | 51.000 | True |

Notes:
* Referral rate is <= 20% on every row (pass). The fold-9 threshold alone stayed under the cap on 8 of 10 per-rate rows; on the 2 rows flagged `cap_triggered` the threshold would have referred more than the cap, so only the top-scoring cases up to the cap were referred (see README).
* ECE is computed over all sample x class pairs (15 equal-width bins). Most predictions are near 0, so it is dominated by confident negatives and flatters the calibration; the reliability diagrams below show the full picture.
* Missed serious / MI = share of *cleared* cases that truly have the condition; serious conditions are ~37% of PTB-XL (MI ~25%), so even a perfect ranking cannot go below ~(prevalence - referral) / (1 - referral).

## Referral policy vs baselines (equal referral budget)

| leads | policy | referral_rate_pct | missed_serious_pct | missed_mi_pct |
|---|---|---|---|---|
| 12 | composite (ours) | 18.397 | 24.162 | 14.906 |
| 12 | uncertainty only | 18.397 | 26.718 | 19.307 |
| 12 | serious-risk only | 18.397 | 24.049 | 15.474 |
| 12 | random referral | 18.397 | 36.715 | 25.486 |
| 6 | composite (ours) | 19.648 | 24.308 | 15.456 |
| 6 | uncertainty only | 19.648 | 25.461 | 18.973 |
| 6 | serious-risk only | 19.648 | 24.308 | 16.205 |
| 6 | random referral | 19.648 | 36.742 | 25.475 |
| 4 | composite (ours) | 18.327 | 24.794 | 14.752 |
| 4 | uncertainty only | 18.327 | 26.837 | 19.489 |
| 4 | serious-risk only | 18.327 | 24.681 | 15.177 |
| 4 | random referral | 18.327 | 36.777 | 25.548 |
| 3 | composite (ours) | 18.675 | 24.188 | 14.786 |
| 3 | uncertainty only | 18.675 | 26.268 | 18.746 |
| 3 | serious-risk only | 18.675 | 23.989 | 15.328 |
| 3 | random referral | 18.675 | 36.715 | 25.461 |
| 2 | composite (ours) | 19.926 | 23.206 | 15.596 |
| 2 | uncertainty only | 19.926 | 25.666 | 18.663 |
| 2 | serious-risk only | 19.926 | 23.380 | 16.291 |
| 2 | random referral | 19.926 | 36.749 | 25.494 |

`risk_coverage.png` shows the composite policy for each lead configuration; the baselines are the table above.

![risk-coverage](evaluation/risk_coverage.png)

## Interpretability

![mi](interpretability/gradcam_high_risk_MI.png)

![unc](interpretability/gradcam_uncertain_referred.png)
