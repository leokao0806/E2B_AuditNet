# Role 5 handoff for evaluation

## What to give Role 6

Extract `role5_handoff.zip` from the team file share at the repository root. Role 6 can score the saved decisions immediately. The two files needed for CB513 are `outputs/role5/auditnet_cb513.npy` and `outputs/role5/auditnet_cb513.index.json`. For comparison, use Sujal’s `outputs/baseline_cb513.npy` and its index, and the ground truth and masks in `data/processed/cb513.npz`.

Read each array with `e2b.baseline.PredictionStore`, match chains by `uid`, take `argmax(axis=1)` for the Q8 labels in `GHIBESTC` order, and score only positions where `valid_mask` is true. The export includes masked residues so that row positions match the original chains. Role 4’s class-weighted predictions are a separate comparison.

The archive also contains the validation prediction pair, the fitted head in `checkpoints/hg_specialist.pt`, the frozen rule in `outputs/role5/routing.json`, the validation selection results, and metrics for each split. This package was reproduced locally with the original training code and seed. Its Q8, G F1 and H F1 match the saved Colab run at the precision reported there.

## How the specialist makes a decision

The eight-state baseline supplies one probability vector per residue. The specialist sees the frozen ESM-2 embedding at the central residue and five baseline vectors, one at each position from two residues before to two after. A 64-unit hidden layer estimates the probability of G given H or G. Training used true H and G examples among eligible positions, with out-of-fold baseline predictions from all five training folds. Validation selected the epoch and the rule; we then froze both before evaluating CB513.

For the selected rule, H and G must be the two highest baseline scores, with distinct values and a gap of at most 0.35. A baseline H changes to G when the specialist’s G probability is above 0.50. A baseline G changes to H when that probability is below 0.30. In all other cases, the baseline decision stands. On a change, the export swaps just the two baseline scores. Use the exported values for decisions. They are not calibrated estimates of the specialist’s confidence.

## Results to check

| Partition | Scored residues | Baseline G F1 | With specialist | Errors fixed | New errors | Wrong before and after |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 245,405 | 48.95% | 49.12% | 95 | 92 | 86 |
| CB513 | 83,772 | 47.00% | 47.12% | 28 | 33 | 23 |

On CB513, 84 scored residues changed label. The specialist identified 15 more true G residues and 20 fewer true H residues, for five fewer correct Q8 predictions overall. Q8 accuracy went from 75.355% to 75.349%. The 23 changes that stayed wrong had a true label outside H/G. Q3 decisions are identical because H and G both map to helix. For the poster, the supported conclusion is a small gain in G detection with a cost in H accuracy.

## Reproducing the exports

With Leo’s four 650M embedding files and Sujal’s three baseline prediction pairs in the locations specified in the README, run the following at the repository root.

```sh
python scripts/train_specialist.py
python scripts/train_specialist.py --export-cb513
```

To regenerate only the CB513 decisions with the packaged weights, extract the archive and run the second command. It reads the saved checkpoint and its frozen rule.

## ESM-C follow-up, December 9

The follow-up uses frozen ESM-C 600M features for the specialist's central residue and the original ESM-2 BiLSTM probability vectors for its five-position window. The input changes from 1,320 to 1,192 values. Both heads use 64 hidden units, ReLU, dropout 0.2, binary cross-entropy with logits, AdamW (learning rate 0.001, weight decay 0.01), batches of 512, at most 20 epochs, and patience 4.

The matched training set contains 44,312 valid H/G examples (27,745 H and 16,567 G). Both configurations use the same OOF inputs, 7,099 scored validation candidates, validation-loss checkpoint selection, and original 37-rule validation search. ESM-C extraction uses `biohub/ESMC-600M` at revision `45ba85f9664ac065e37fe130fae1ecf43ba92b01`, the same 1,022-residue windows and 256-residue overlap as ESM-2, and maximum bilateral context assignment. Extraction ran in fp16 on an Apple M5 GPU through MPS; specialist training ran on the CPU.

| Seed | ESM-2 validation G F1 | ESM-C validation G F1 | ESM-2 net correct | ESM-C net correct |
|---|---:|---:|---:|---:|
| 2026 | 49.123% | 49.791% | +3 | +148 |
| 2027 | 49.077% | 49.805% | +10 | +162 |
| 2028 | 49.045% | 49.788% | +1 | +121 |

Mean validation G F1 rises from 49.08% to 49.79%. With the original fixed routing rule, ESM-C also improves validation G F1 in all three runs.

Seed 2026 was selected for the CB513 comparison before evaluating ESM-C on it. Its best checkpoint is epoch 9. Validation selected maximum H/G gap 0.80, H-to-G threshold 0.60, and G-to-H threshold 0.30. The original specialist's corresponding values were epoch 3, gap 0.35, H-to-G 0.50, and G-to-H 0.30.

| CB513 metric | Baseline | ESM-2 specialist | ESM-C specialist |
|---|---:|---:|---:|
| G F1 | 47.00% | 47.12% | 47.52% |
| Q8 accuracy | 75.355% | 75.349% | 75.398% |
| Errors fixed | 0 | 28 | 67 |
| New errors | 0 | 33 | 31 |
| Net correct G | 0 | +15 | +18 |
| Net correct H | 0 | -20 | +18 |
| Net correct overall | 0 | -5 | +36 |

The ESM-C head changes 127 scored labels, with 29 changes remaining wrong. Both variants screen 2,229 candidates; 927 meet the original specialist's final gap rule, while all 2,229 meet ESM-C's selected gap rule. The ESM-C variant produces 41 more correct predictions than the original specialist.

This is exploratory because CB513 had already been inspected. A paired bootstrap of 10,000 samples of 434 whole PDB chains gives ESM-C-minus-ESM-2 intervals of [-0.013, +0.834] percentage points for G F1 and [+0.019, +0.081] for Q8. The G interval includes zero. These intervals are conditional on one seed and the selected rules. They exclude seed and rule-selection uncertainty. The original boundary audit and poster examples concern the ESM-2 specialist.

### Reproducing the follow-up

Use Python 3.12 in a separate environment, install the PyTorch build for your hardware, then run:

```sh
pip install -r requirements-esmc.txt
python scripts/compare_esmc_specialist.py extract
python scripts/compare_esmc_specialist.py train
python scripts/compare_esmc_specialist.py test
```

Place Leo's standard ESM-2 embedding arrays and indexes in `data/embeddings/`, and Sujal's OOF, validation, and CB513 prediction pairs in `outputs/`. The training command builds its compact ESM-2 control cache directly from those shared files. An already prepared compact cache can be supplied with `--esm2-cache PATH`. ESM-C extraction selects CUDA, MPS, or CPU according to availability; `--device` overrides the choice. The script downloads the pinned pretrained encoder from Hugging Face.

Generated embeddings, per-seed specialist checkpoints, validation decisions, frozen rules, and CB513 decisions are written under `outputs/role5_experiments/esmc600m_20261209/`. A fresh comparison can use `--output PATH` consistently for all three commands. Training defaults to the three reported seeds; test evaluation uses the predeclared seed 2026.

Small recorded results are versioned in [`results/esmc_specialist/`](../results/esmc_specialist/). The revised report and its TeX source are in [`docs/report/`](report/). Model weights and embedding arrays follow the team's shared-Drive workflow and the existing Git ignore rules.
