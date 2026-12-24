# Model Card — Student Attrition Prediction

> XGBoost · Binary classification (withdraws after week 6 vs. does not) · Week-6 snapshot

---

## Model Overview

| Attribute | Value |
|-----------|-------|
| Architecture | `XGBClassifier`, no resampling |
| Calibration | None needed: predicted and observed risk match on validation (`docs/figures/calibration.png`) |
| Output | Probability of withdrawing after day 42, × 100 = risk score |
| At-risk threshold | 20.3 (flags the riskiest 30% on validation) |
| High-risk threshold | 33.8 (riskiest 10%) |
| Artifact | `models/retention_model.pkl`, `models/model_metadata.json` |

---

## Training Data

| Item | Detail |
|------|--------|
| Source | OULAD (Open University Learning Analytics Dataset), CC BY 4.0 |
| Unit | `(code_module, code_presentation, id_student)` triplet |
| Cohort | 27,024 student-module pairs still enrolled at day 42. The 5,569 rows already withdrawn are excluded |
| Split | 70 / 15 / 15 train/val/test by `id_student`; CV folds grouped the same way |
| Feature cutoff | `date ≤ 42` strictly applied before any aggregation |
| Class balance | 17.0% withdrawn. SMOTE was tested and dropped (CV AUC 0.707 with, 0.718 without) |

---

## Features (27 total)

### VLE / Engagement (8)
| Feature | Description |
|---------|-------------|
| `total_clicks_w6` | Total VLE clicks up to day 42 |
| `active_days_w6` | Days with at least 1 VLE click, days 1–42 |
| `pre_course_clicks` | VLE clicks before course start (date < 0) |
| `vle_rolling_w6` | Sum of clicks in 7-day window ending day 42 |
| `vle_rolling_w4` | Sum of clicks in 7-day window ending day 28 |
| `days_since_last_vle` | Days elapsed since last click (at day 42) |
| `recent_silence_flag` | Binary: no VLE activity in past 14 days |
| `vle_delta_wow` | (w6 − w4) / (w4 + 1) — relative engagement trend |

### Assessment (7)
| Feature | Description |
|---------|-------------|
| `submission_count_w6` | Assignments submitted by day 42 |
| `submission_rate_w6` | Submitted / total non-exam assignments |
| `submission_rate_w4` | Same at week 4 |
| `submission_delta` | submission_rate_w6 − submission_rate_w4 |
| `avg_score_w6` | Mean score across submitted assessments |
| `gpa_trend` | OLS slope of scores across submission order |
| `early_submission_days` | Mean days before deadline (negative = late) |

### Enrollment (12)
`edu_num`, `num_of_prev_attempts`, `studied_credits`, `days_since_registration`, 7 module indicators, `feb_start`.

**Left out on purpose:** gender, age, disability, region and deprivation band (they add about 0.005 AUC and widen the false-alarm gap between deprivation bands), and the synthetic features (`financial_hold_flag` was generated from the outcome).

---

## Performance Metrics

Held-out test set: 4,050 enrollments, 680 withdrawals.

| Metric | Value |
|--------|-------|
| Recall | **0.559** (95% CI 0.523–0.595) |
| Precision | 0.321 |
| ROC-AUC | **0.734** |
| Average precision | 0.374 |
| FPR | 0.239 |
| Students flagged | 29.2% |
| TP / FP / TN / FN | 380 / 804 / 2566 / 300 |

**Recall depends on outreach capacity** (validation set):

| Students flagged | Recall | Precision |
|---|---|---|
| 10% | 0.257 | 0.452 |
| 20% | 0.428 | 0.373 |
| 30% | 0.555 | 0.322 |
| 40% | 0.667 | 0.292 |
| 50% | 0.735 | 0.257 |

**Model comparison** (average precision, 5-fold CV on training students): XGBoost 0.369, Random Forest 0.366, Logistic Regression 0.338.

### Correction to earlier results

This card previously reported recall 0.567, precision 0.782 and AUC 0.844. Two flaws inflated them:

1. 55% of withdrawals happen on or before day 42, and those students were scored as predictions. They made up 732 of the 859 test-set hits. On students still enrolled, that model had recall 0.187 and AUC 0.703.
2. `financial_hold_flag` was synthesized from the withdrawal label.

---

## Known Limitations

**Withdrawing and failing look alike at week 6.** Of all flagged students, 32% withdraw and 42% fail. This limits precision, though both groups may benefit from contact.

**Course GGG is not covered.** No GGG student who later withdrew is flagged (0 of 184), because nothing is due there before day 61 and its withdrawal rate is low. BBB recall is 0.27, against 0.80 in CCC. Flagging the top 30% *within each course* would lift GGG to 0.44, but lowers overall recall from 0.57 to 0.51 and widens the deprivation-band FPR gap from 0.10 to 0.18.

**Early withdrawals are out of reach.** Over half of withdrawals happen before week 6. Catching them needs an earlier snapshot.

**Later withdrawals are harder.** In cross-validation, recall was 0.68 for students leaving in the four weeks after the snapshot and about 0.50 for those leaving after day 98.

**Same-years validation.** Train and test share the same course presentations, so performance on a future year is untested.

**OULAD is UK Open University data.** Patterns may differ at other institutions.

---

## Bias Audit Summary

Out-of-fold predictions, all 27,024 rows. Limits: FPR gap ≤ 0.05, disparate impact ≤ 1.25×. **All three axes exceed both limits.**

| Axis | FPR gap | Recall gap | Disparate impact |
|---|---|---|---|
| Gender | 0.132 (men higher) | 0.171 | 1.67 |
| Age band | 0.100 | 0.085 | 1.49 |
| Deprivation band | 0.100 (most deprived higher) | 0.081 | 1.47 |

The gender gap mostly reflects course choice: within most courses it is 0.05 or less. Per-band thresholds (`notebooks/05_bias_audit.ipynb`) close the deprivation FPR gap, but cut recall for the most deprived band from 0.60 to 0.50. They are not applied.

---

## Intended Use

- **In scope:** Academic advisor decision support at week 6 of a course. Risk scores flag students for outreach; advisors retain full discretion over intervention decisions.
- **Out of scope:** Automated admission decisions, scholarship eligibility, or any high-stakes determination without human review.
- **Not a ground truth:** A high risk score indicates behavioral disengagement patterns consistent with historical withdrawals — it does not predict individual outcomes with certainty.

---

## Reproducibility

```bash
# Regenerate model artifact from scratch:
jupyter nbconvert --to notebook --execute notebooks/02_feature_engineering.ipynb
jupyter nbconvert --to notebook --execute notebooks/03_modeling.ipynb
jupyter nbconvert --to notebook --execute notebooks/04_explainability.ipynb
jupyter nbconvert --to notebook --execute notebooks/05_bias_audit.ipynb

# Leakage tests:
python -m pytest tests
```

All randomness seeded: `numpy.random.default_rng(42)`, XGBoost `random_state=42`, split `seed=42`.
