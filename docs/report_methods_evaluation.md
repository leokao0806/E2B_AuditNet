# E2B-AuditNet: Evaluation, Results and Discussion

**Group 14 — Deep Learning course, University of Cincinnati**  
**Role 6: evaluation and audit**  
**Evaluation date:** November 29, 2026

## 1. Evaluation methodology

The three systems—Baseline, Class-weighted baseline and E2B-AuditNet—were compared on the same held-out CB513 benchmark. The evaluation included 513 benchmark records, comprising 144,360 observations, of which 83,772 were scored. The evaluation summary records agreement between the prediction indexes and the ground-truth metadata.

The comparison reports Q8 and Q3 accuracy, Q8 macro F1, weighted F1 and Matthews correlation coefficient (MCC), along with class-level precision, recall and F1. Confusion matrices use true labels as rows and predicted labels as columns. The exact count matrices are included in the aggregate JSON.

The boundary audit reports a SecNet-inspired primary analysis and a direct-contact sensitivity analysis. The two analyses have different denominators and are reported separately. The definitions and rationale are documented in [boundary_methodology.md](boundary_methodology.md).

The correction audit compares the proposed system to the original baseline, separating beneficial, harmful and unresolved changed classifications. These are paired descriptive counts, not statistical significance tests.

## 2. Overall performance

**Table 1. CB513 overall metrics.** Accuracy and F1 values are percentages. MCC is unitless.

| Metric | Baseline | Class-weighted | E2B-AuditNet |
|---|---:|---:|---:|
| Q8 accuracy | 75.355 | 74.702 | 75.349 |
| Q3 accuracy | 86.44 | 86.36 | 86.44 |
| Q8 macro F1 | 58.81 | 59.04 | 58.83 |
| Q8 weighted F1 | 74.46 | 74.22 | 74.47 |
| Q8 MCC | 0.6865 | 0.6792 | 0.6865 |
| Q3 macro F1 | 86.20 | 86.16 | 86.20 |

The baseline had the highest Q8 accuracy, with 63,126 correct classifications compared with 63,121 for E2B-AuditNet. The class-weighted model had the highest macro F1 but the lowest Q8 accuracy.

Q3 accuracy was identical for the baseline and E2B-AuditNet. The latter increased Q8 macro F1 by 0.016 percentage points. These are descriptive differences.

## 3. G/H class performance

**Table 2. Class-specific precision, recall and F1 (percent).**

| Metric | Baseline | Class-weighted | E2B-AuditNet |
|---|---:|---:|---:|
| G precision | 46.37 | 45.49 | 46.15 |
| G recall | 47.64 | 48.55 | 48.13 |
| G F1 | 47.00 | 46.97 | 47.12 |
| H precision | 88.76 | 90.14 | 88.84 |
| H recall | 93.82 | 92.02 | 93.74 |
| H F1 | 91.22 | 91.07 | 91.23 |

E2B-AuditNet increased G F1 by 0.12 percentage points relative to baseline. G recall increased by 0.48 points and precision decreased by 0.22 points. The class-weighted model had the highest G recall, but its G F1 was slightly lower than the baseline.

## 4. Confusion matrices

The exact Q8 confusion matrices are available in [confusion_matrices.json](../results/role6/confusion_matrices.json).

Each matrix contains 83,772 scored observations. The class-level results are presented alongside overall accuracy because performance varies by class.

## 5. Boundary audit

**Table 3. G recall under the primary and sensitivity definitions.**

| Model | Primary correct / total | Primary recall | Sensitivity correct / total | Sensitivity recall |
|---|---:|---:|---:|---:|
| Baseline | 234 / 555 | 42.16% | 67 / 171 | 39.18% |
| Class-weighted | 242 / 555 | 43.60% | 70 / 171 | 40.94% |
| E2B-AuditNet | 236 / 555 | 42.52% | 65 / 171 | 38.01% |

E2B-AuditNet had slightly higher recall than the baseline in the primary analysis and lower recall in the sensitivity analysis. The class-weighted model had the highest recall in both. The results are descriptive and depend on the subgroup definition.

## 6. Correction audit

**Table 4. Paired changes in classifications relative to the original baseline.**

| Outcome | Count |
|---|---:|
| Total changed | 84 |
| Beneficial | 28 |
| Harmful | 33 |
| Unresolved | 23 |
| Net change in correct classifications | −5 |

The 84 changed classifications comprised 28 beneficial, 33 harmful and 23 unresolved changes. The net change of −5 agrees with the difference in total correct classifications and with the earlier Role 5 results.

## 7. Discussion

E2B-AuditNet produced a modest increase in G F1, while overall Q8 and Q3 accuracy remained nearly unchanged. The class-weighted model showed a different precision-recall trade-off. The boundary comparison was sensitive to the analytical definition, and the correction audit showed that beneficial changes were offset by new errors. Taken together, the results do not demonstrate a consistent overall improvement over the baseline.

## 8. Limitations

- The evaluation uses saved predictions from a single held-out benchmark. Training and inference were not independently repeated.
- Confidence intervals and significance tests were not calculated.
- The boundary definitions are project-specific interpretations of the published analysis, rather than a verified reproduction of the original SecNet implementation.
- Aggregate outputs were checked for arithmetic consistency. The execution summary records the alignment checks; individual predictions and checkpoints were not independently re-evaluated as part of the reporting review.
- The evaluation was reported to pass 37 synthetic tests. The scripts are retained, but the test and execution transcripts have not been archived with the results.

The numerical outputs are available in [results/role6](../results/role6/). The boundary analysis references are listed in [boundary_methodology.md](boundary_methodology.md).
