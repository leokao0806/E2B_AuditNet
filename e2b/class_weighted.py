"""Role 4: class-weighted cross-entropy for the Role 3 BiLSTM baseline.

The architecture, folds, optimizer and seed of the Role 3 final model are kept;
only the loss changes. Class weights follow a tempered inverse frequency

    w_c = f_c ** (-beta),  rescaled so that sum_c f_c * w_c = 1,

where f_c is the share of class c among valid residues in training folds 0-4.
beta = 0 is the unweighted baseline and beta = 1 is full inverse frequency. The
rescaling keeps the average weight per training residue at 1, so the loss stays
on the same scale as unweighted cross-entropy and the Role 3 learning rate
remains appropriate.

The weighting strength is chosen on validation (-1) only. CB513 (-2) is read
after the choice is frozen.
"""

from __future__ import annotations

import numpy as np

from .constants import G_IDX, H_IDX, Q8_ORDER, Q8_TO_Q3


def class_counts(records, folds_of: dict | None = None, folds=None) -> np.ndarray:
    """Valid-residue count per Q8 class over ``records`` (optionally filtered by fold)."""
    counts = np.zeros(8, dtype=np.int64)
    for record in records:
        if folds is not None and folds_of.get(record.uid) not in folds:
            continue
        counts += np.bincount(record.q8_label[record.valid_mask], minlength=8)
    return counts


def class_weights(counts, beta: float) -> np.ndarray:
    """Tempered inverse-frequency weights with frequency-weighted mean 1."""
    counts = np.asarray(counts, dtype=np.float64)
    if counts.shape != (8,) or (counts <= 0).any():
        raise ValueError("Need a positive count for each of the 8 classes")
    if beta < 0:
        raise ValueError("beta must be non-negative")
    freq = counts / counts.sum()
    weights = freq ** (-beta)
    return weights / float((weights * freq).sum())


def _percent(numerator, denominator):
    return float(round(100 * numerator / denominator, 2)) if denominator else None


def detailed_metrics(confusion) -> dict:
    """Q8/Q3, per-class precision/recall/F1 and H/G confusion (truth on rows)."""
    c = np.asarray(confusion, dtype=np.int64)
    n = int(c.sum())
    if c.shape != (8, 8) or n == 0:
        raise ValueError("Expected a non-empty 8x8 confusion matrix")
    q3 = np.zeros((3, 3), dtype=np.int64)
    for truth in range(8):
        for pred in range(8):
            q3[Q8_TO_Q3[truth], Q8_TO_Q3[pred]] += c[truth, pred]
    per_class = {}
    f1s = []
    for i, name in enumerate(Q8_ORDER):
        tp, true_n, pred_n = c[i, i], c[i].sum(), c[:, i].sum()
        precision = tp / pred_n if pred_n else 0.0
        recall = tp / true_n if true_n else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1s.append(f1)
        per_class[name] = {"precision": round(100 * precision, 2), "recall": round(100 * recall, 2),
                           "f1": round(100 * f1, 2), "support": int(true_n), "predicted": int(pred_n)}
    return {
        "residues": n,
        "Q8": _percent(np.trace(c), n),
        "Q3": _percent(np.trace(q3), n),
        "macro_F1": round(100 * float(np.mean(f1s)), 2),
        "G_precision": per_class["G"]["precision"],
        "G_recall": per_class["G"]["recall"],
        "G_F1": per_class["G"]["f1"],
        "H_precision": per_class["H"]["precision"],
        "H_recall": per_class["H"]["recall"],
        "H_F1": per_class["H"]["f1"],
        "G_predicted_as_H": _percent(c[G_IDX, H_IDX], c[G_IDX].sum()),
        "H_predicted_as_G": _percent(c[H_IDX, G_IDX], c[H_IDX].sum()),
        "per_class": per_class,
        "confusion": c.tolist(),
    }


def score_store(store, records) -> np.ndarray:
    """8x8 confusion of argmax predictions in a PredictionStore against records' valid residues."""
    confusion = np.zeros((8, 8), dtype=np.int64)
    for record in records:
        probs = store.get(record.uid)
        if probs.shape[0] != record.length:
            raise ValueError(f"{record.uid}: prediction length does not match the sequence")
        pred = probs.argmax(axis=-1)
        valid = record.valid_mask
        confusion += np.bincount(record.q8_label[valid] * 8 + pred[valid], minlength=64).reshape(8, 8)
    return confusion


def select_setting(candidates: list[dict], reference_q8: float, max_q8_drop: float) -> dict:
    """Pick the validation winner.

    ``candidates`` hold ``beta``, ``Q8`` and ``G_F1`` (validation, percent). The
    rule is the project's target: the highest G F1 among settings whose Q8 is at
    most ``max_q8_drop`` points below the unweighted reference. Ties go to the
    smaller beta. If no setting meets the Q8 limit, the setting with the highest
    Q8 is returned and ``constraint_met`` is False.
    """
    if not candidates:
        raise ValueError("No candidate settings")
    eligible = [c for c in candidates if c["Q8"] >= reference_q8 - max_q8_drop - 1e-9]
    if eligible:
        best = max(eligible, key=lambda c: (c["G_F1"], -c["beta"]))
        met = True
    else:
        best = max(candidates, key=lambda c: (c["Q8"], -c["beta"]))
        met = False
    return {"beta": best["beta"], "constraint_met": met,
            "rule": (f"max validation G F1 subject to validation Q8 >= reference "
                     f"({reference_q8:.2f}) - {max_q8_drop:.2f}; ties -> smaller beta; "
                     f"if none qualify, highest validation Q8"),
            "reference_val_Q8": reference_q8, "max_q8_drop": max_q8_drop,
            "eligible_betas": [c["beta"] for c in eligible]}
