# Class-weighted baseline method and handoff (Role 4)

## Method

Role 4 tests whether reweighting the loss alone reduces 3-10 helix (G) errors,
as a comparison for the E2B-AuditNet specialist. The model is Role 3's final
baseline with one change: the loss is class-weighted. Everything else is the
same: frozen ESM-2 650M features (1,280 per residue), one bidirectional LSTM
layer with 256 units per direction, 0.2 dropout, and a linear Q8 head. It trains
on all five CV folds with AdamW (lr 0.001, weight decay 0.0001), batch size 16,
gradient clipping at 1.0, at most 20 epochs with patience 4, and seed 3026,
Role 3's final-model seed. Initialization and batch order therefore match Role
3, so any difference comes from the loss.

Class weights are a tempered inverse frequency:

    w_c = f_c^(-β),  rescaled so that Σ_c f_c · w_c = 1

Here f_c is the share of class c among valid residues in folds 0–4. β = 0 is
Role 3's unweighted loss and β = 1 is full inverse frequency. Because the
weights are rescaled to a mean of 1 per training residue, the loss stays on the
same scale as plain cross-entropy and the same learning rate applies. The loss
is the weighted mean over valid residues, Σ w_{y_i} ℓ_i / Σ w_{y_i}. Masked and
padded positions are excluded as before. Early stopping uses the class-weighted
validation loss.

| β | G | H | I | B | E | S | T | C |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 1.47 | 0.85 | 2.39 | 2.04 | 0.95 | 1.22 | 1.13 | 0.98 |
| 0.5 | 2.06 | 0.69 | 5.46 | 3.99 | 0.87 | 1.42 | 1.22 | 0.91 |
| 1.0 | 3.26 | 0.36 | 22.87 | 12.25 | 0.58 | 1.54 | 1.15 | 0.64 |

**Selection on validation only.** One model is trained for each β in
{0.25, 0.5, 1.0}. The selected β has the highest validation G F1 among
settings whose validation Q8 is at most 1.0 point below Role 3's baseline
(77.63%). This follows the project target of a G gain with less than 1 point of
Q8 loss. Ties go to the smaller β. If no setting meets the Q8 limit, the
highest-Q8 setting is kept and `constraint_met` is recorded as false. The choice
is written to `outputs/role4/selection.json` before CB513 is loaded. Only the
selected model predicts CB513.

## Results

The run used a Colab T4 GPU (about 37 s per epoch). All values are
percentages over residues where `valid_mask` is true; G→H is the share of true
G residues predicted as H.

**Validation (−1) sweep**

| Model | Best epoch | Q8 | Q3 | Macro F1 | G precision | G recall | G F1 | H F1 | G→H |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Role 3 baseline (β = 0) | — | 77.63 | 86.94 | 59.91 | 52.96 | 45.51 | 48.95 | 91.26 | 19.13 |
| β = 0.25 | 2 | 77.02 | 86.94 | 60.06 | 51.01 | 46.74 | 48.78 | 91.26 | 16.60 |
| β = 0.5 | 2 | 75.91 | 86.45 | 59.32 | 41.75 | 54.59 | 47.31 | 90.92 | 12.15 |
| β = 1 | 2 | 69.65 | 82.88 | 52.57 | 29.32 | 68.05 | 40.98 | 88.08 | 5.92 |

Only β = 0.25 stayed within 1 point of the baseline's validation Q8, so it was
selected (`constraint_met: true`).

**CB513 (−2), selected setting**

| Model | Q8 | Q3 | Macro F1 | G precision | G recall | G F1 | H F1 | G→H |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Role 3 baseline | 75.35 | 86.44 | 58.81 | 46.37 | 47.64 | 47.00 | 91.22 | 17.95 |
| Class-weighted (β = 0.25) | 74.70 | 86.36 | 59.04 | 45.49 | 48.55 | 46.97 | 91.07 | 15.20 |

**Interpretation.** Class weighting did not improve G F1 at any strength. On
validation every weighted setting scored below the unweighted baseline
(48.78, 47.31 and 40.98 vs. 48.95). Increasing β moved the model along a
precision–recall trade-off: G recall rose from 45.5% to 68.1% and the share of
G residues predicted as H fell from 19.1% to 5.9%, but G precision fell from
53.0% to 29.3% and Q8 from 77.63% to 69.65%. The weights shift the decision
threshold towards G rather than improving the separation of G from H. On
CB513 the selected β = 0.25 leaves G F1 unchanged (46.97% vs. 47.00%) and
lowers G→H confusion from 17.95% to 15.20%, at a cost of 0.65 points of Q8.
This matches the observation from ShuffleNet-SS that global loss reweighting
gives inconsistent minority-class gains, and supports a targeted H/G correction
such as the Role 5 specialist.

In every run the class-weighted validation loss was lowest at epoch 2 and rose
afterwards while training loss kept falling, so early stopping ended training
at epoch 6 (patience 4). Training was stopped by overfitting, not by the epoch
limit. Validation Q8 and G recall fluctuate between epochs at this learning
rate; the checkpoint was chosen by validation loss, as for Role 3, not by G
metrics.

## Prediction handoff (for Role 6)

`outputs/role4/class_weighted_cb513.npy` and `class_weighted_val.npy` use the
same format as the baseline files (`indexed_protein_probabilities_v1`, float32
softmax in GHIBESTC order, one row per residue, keyed by `uid`). Read them with
`e2b.baseline.PredictionStore`, take `argmax(axis=1)`, and score only where
`valid_mask` is true. Unlike Role 5's exports, these are real softmax
probabilities. The index metadata records β, the class weights and the
checkpoint name. Validation predictions for every β are in
`outputs/role4/sweep/` for a sweep figure; `sweep_validation.png` is generated
automatically.

## Reproducing

```sh
python scripts/train_class_weighted.py            # all three β, selection, CB513 export
python scripts/train_class_weighted.py --help     # options, e.g. --betas 0.25 0.5
```

Completed checkpoints in `checkpoints/role4/` are reused on reruns, so an
interrupted run resumes from the next β.
