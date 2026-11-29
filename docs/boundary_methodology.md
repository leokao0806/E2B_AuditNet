# H/G Boundary Analysis: Method Selection and Rationale

## Decision

**Primary analysis:** recall across all scored G residues belonging to a contiguous G-labeled stretch that directly abuts a contiguous H-labeled stretch within the same protein.

**Sensitivity analysis:** recall across only the scored G residue(s) at the direct G/H interface (the terminal G residue at each G/H contact).

This choice is based on the published SecNet methodology, not on which definition yields a more favorable result for any model.

## Source-based rationale

Shapovalov, Dunbrack, and Vucetic (2020), *Multifaceted analysis of training and testing convolutional neural networks for protein secondary structure prediction*, PLOS ONE 15(5): e0232528, Section “Practicality of secondary structure prediction: Which and how many labels,” Table 10, separates true G residues into three structural subclasses:

1. G stretches that abut H stretches (`GG...G abut HH...H`);
2. isolated stretches of three G residues in loops;
3. isolated stretches of four or more G residues in loops.

The table reports recall/true-positive rate for each G subclass. The unit of the abutting-H subclass is therefore the G stretch, not merely the G residue at the point of contact. This supports scoring all benchmark-eligible G residues in a qualifying G stretch as the primary measure.

The related Shapovalov, Vucetic, and Dunbrack (2019) beta-turn study explains that short G stretches directly adjoining H stretches are treated as continuations/distortions of alpha-helical regions rather than loop GGG segments. It gives examples such as `HHHHGGG` and `GGGHHHH`. This further supports using segment context to define the primary subclass.

## Operational implementation

- Use the original, unfiltered Q8 label order and protein offsets.
- Within each protein, identify maximal contiguous runs of true G labels.
- A G run qualifies for the primary subclass when the immediately preceding or following original residue in that same protein is labeled H.
- All G positions in the qualifying run are members of the biological subclass; only positions selected by `valid_mask` enter the recall denominator and numerator.
- A neighboring H label can define the biological context even if that H position is not itself selected by `valid_mask`. It does not enter the scoring denominator.
- Unknown or invalid labels (`-1`) break runs and cannot establish adjacency.
- Never infer adjacency across protein boundaries.
- No extra minimum G-run or H-run length is imposed. The cited SecNet article describes the `GG...G abut HH...H` subclass but does not specify a numeric minimum run length for that category. This is an explicit reproducible operationalization, not a claim that every implementation detail exactly reproduces the original authors' code.

## Sensitivity analysis

The sensitivity analysis uses the narrower direct-contact definition: only the scored terminal G residue(s) that immediately touch an H-labeled residue are counted. For example:

- `HH-GGG-CC`: primary counts all three G residues; sensitivity counts the first G residue.
- `HH-GGG-HH`: primary counts all three G residues; sensitivity counts the first and last G residues.

The same protein-boundary, context-label, and `valid_mask` scoring rules apply.

## CB513 results

The evaluation used `q8_label` and `valid_mask` (83,772 scored positions) from `data/processed/cb513.npz`.

| Model | Primary: full G stretches | Primary recall | Sensitivity: direct-contact G | Sensitivity recall |
|---|---:|---:|---:|---:|
| Baseline | 555 | 42.16% | 171 | 39.18% |
| Class-weighted | 555 | 43.60% | 171 | 40.94% |
| E2B-AuditNet | 555 | 42.52% | 171 | 38.01% |

The results correspond to the stated definitions. The primary definition follows the published analysis; the direct-contact result is included for comparison.

## References

1. Shapovalov M, Dunbrack RL Jr, Vucetic S. (2020). Multifaceted analysis of training and testing convolutional neural networks for protein secondary structure prediction. *PLOS ONE*, 15(5), e0232528. https://doi.org/10.1371/journal.pone.0232528. See Table 10 and the section “Practicality of secondary structure prediction: Which and how many labels.”
2. Shapovalov M, Vucetic S, Dunbrack RL Jr. (2019). A new clustering and nomenclature for beta turns derived from high-resolution protein structures. *PLOS Computational Biology*, 15(3), e1006844. https://doi.org/10.1371/journal.pcbi.1006844. See “A census of loops, turns, and 3_10 helices.”
