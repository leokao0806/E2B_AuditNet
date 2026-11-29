
"""Unified evaluation for CB513 secondary-structure prediction.

Compares Baseline, Class-weighted, and E2B-AuditNet predictions against the
CB513 ground truth. The five reporting files are written only after every
result has been calculated and serialized successfully.

Usage:
    python evaluation.py --base C:/Users/tenzin/Desktop/project
    python evaluation.py --base . --truth-key labels --mask-key mask

Important methodology notes:
- Q8 class order is fixed to G, H, I, B, E, S, T, C.
- Q8 macro-F1 always averages all eight classes. An absent class receives
  F1=0 (zero_division=0). Q3 macro-F1 always averages H, E, and C.
- Primary H/G analysis follows the SecNet paper's segment-level category:
  whole contiguous true-G stretches that directly abut a true-H stretch.
  Direct-contact G residues are reported separately as a sensitivity analysis.
- Protein boundaries are respected. The valid_mask selects G residues that
  contribute to recall; valid but unscored Q8 labels may provide sequence
  context for identifying adjacent H/G stretches, but never enter a metric
  denominator. Unknown/sentinel labels break a stretch.
- Index agreement between prediction files does not by itself prove that the
  ground-truth rows use the same order. The script checks ground-truth IDs and
  offsets if those metadata fields are present; otherwise team confirmation
  of truth-to-prediction row alignment is still required.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
)



Q8_ORDER = ["G", "H", "I", "B", "E", "S", "T", "C"]
Q3_ORDER = ["H", "E", "C"]
Q8_TO_Q3 = {
    "G": "H", "H": "H", "I": "H",
    "B": "E", "E": "E",
    "S": "C", "T": "C", "C": "C",
}

EXPECTED_TOTAL = 144_360
EXPECTED_SCORED = 83_772

MODELS = {
    "baseline": "role3/baseline_cb513.npy",
    "class_weighted": "role4/class_weighted_cb513.npy",
    "auditnet": "role5/auditnet_cb513.npy",
}

INDEX_FILES = {
    "baseline": "role3/baseline_cb513.index.json",
    "class_weighted": "role4/class_weighted_cb513.index.json",
    "auditnet": "role5/auditnet_cb513.index.json",
}

REQUIRED_INDEX_KEYS = {
    "format", "probabilities", "shape", "q8_order", "uids", "offsets",
    "fold_ids", "metadata",
}
TRUTH_METADATA_KEYS = ("uids", "uid", "offsets", "fold_ids")


class EvaluationError(ValueError):
    """Raised when an evaluation input violates the expected data contract."""




def _require_1d_class_vector(values: np.ndarray, name: str) -> np.ndarray:
    """Return a validated 1-D integer vector containing Q8 class IDs."""
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise EvaluationError(f"{name} must be one-dimensional; received shape {arr.shape}.")
    if arr.size == 0:
        raise EvaluationError(f"{name} is empty; at least one observation is required.")
    if arr.dtype.kind not in "iu":
        raise EvaluationError(f"{name} must contain integer class IDs; received dtype {arr.dtype}.")
    if np.any((arr < 0) | (arr >= len(Q8_ORDER))):
        bad = np.unique(arr[(arr < 0) | (arr >= len(Q8_ORDER))]).tolist()
        raise EvaluationError(f"{name} contains class IDs outside 0..7: {bad}.")
    return arr.astype(np.int64, copy=False)


def normalize_mask(raw_mask: np.ndarray, expected_size: int, source: str = "scored mask") -> np.ndarray:
    """Validate a mask without silently converting values such as 2 or NaN."""
    arr = np.asarray(raw_mask)
    if arr.size == 0:
        raise EvaluationError(f"{source} is empty; expected {expected_size} mask entries.")
    if arr.size != expected_size:
        raise EvaluationError(
            f"{source} has {arr.size} entries, expected {expected_size}."
        )
    if arr.dtype.kind == "b":
        return arr.reshape(-1).astype(bool, copy=False)
    if arr.dtype.kind not in "iuf":
        raise EvaluationError(
            f"{source} must contain only boolean or numeric 0/1 values; got dtype {arr.dtype}."
        )
    flat = arr.reshape(-1)
    if arr.dtype.kind == "f" and not np.isfinite(flat).all():
        raise EvaluationError(f"{source} contains NaN or infinity.")
    if not np.isin(flat, (0, 1)).all():
        bad = np.unique(flat[~np.isin(flat, (0, 1))]).tolist()
        raise EvaluationError(f"{source} must contain only 0 and 1; found {bad[:10]}.")
    return flat.astype(bool)


def _decode_label(value: Any) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        try:
            return value.decode("utf-8").strip().upper()
        except UnicodeDecodeError as exc:
            raise EvaluationError(f"Could not decode a ground-truth label: {value!r}.") from exc
    return str(value).strip().upper()


def normalize_ground_truth_labels(
    raw_labels: np.ndarray,
    mask: np.ndarray,
    source: str = "ground-truth labels",
) -> np.ndarray:
    """Convert labels to Q8 IDs while retaining valid unscored sequence context.

    Scored positions are strictly validated and must contain valid Q8 labels.
    Unscored positions are never used in metric denominators, but a valid Q8
    label is retained because SecNet-style segment classification depends on
    the original biological sequence context. Invalid/unavailable unscored
    values remain -1 and therefore break a run rather than being guessed.
    """
    raw = np.asarray(raw_labels)
    valid_mask = np.asarray(mask)
    if raw.size == 0:
        raise EvaluationError(f"{source} is empty; expected a non-empty label array.")
    if valid_mask.ndim != 1 or valid_mask.size == 0 or valid_mask.dtype.kind != "b":
        raise EvaluationError("The scored mask must be a non-empty, validated one-dimensional boolean array.")

    numeric = raw.dtype.kind in "iufb"
    is_one_hot = numeric and raw.ndim >= 2 and raw.shape[-1] == len(Q8_ORDER)
    n_observations = int(np.prod(raw.shape[:-1])) if is_one_hot else raw.size
    if n_observations == 0:
        raise EvaluationError(f"{source} contains zero observations.")
    if valid_mask.size != n_observations:
        raise EvaluationError(
            f"Scored mask has {valid_mask.size} entries but {source} represents "
            f"{n_observations} observations."
        )

    mask_flat = valid_mask.astype(bool, copy=False)
    if not mask_flat.any():
        raise EvaluationError("The scored mask contains no scored observations.")

    labels = np.full(n_observations, -1, dtype=np.int64)

    if is_one_hot:
        matrix = raw.reshape(-1, len(Q8_ORDER))

        scored_rows = matrix[mask_flat]
        if not np.isfinite(scored_rows).all():
            raise EvaluationError(f"{source} contains NaN or infinity in a scored one-hot row.")
        if not np.isin(scored_rows, (0, 1)).all():
            raise EvaluationError(f"{source} must use strict one-hot encoding (only 0/1) in scored rows.")
        row_sums = scored_rows.sum(axis=1)
        if not np.all(row_sums == 1):
            bad_rows = np.flatnonzero(row_sums != 1)[:10].tolist()
            raise EvaluationError(
                f"{source} contains scored one-hot rows that do not contain exactly "
                f"one active class; scored-row indices: {bad_rows}."
            )
        labels[mask_flat] = np.argmax(scored_rows, axis=1)


        unscored = ~mask_flat
        if unscored.any():
            rows = matrix[unscored]
            row_valid = np.isfinite(rows).all(axis=1)
            row_valid &= np.isin(rows, (0, 1)).all(axis=1)
            row_valid &= rows.sum(axis=1) == 1
            unscored_positions = np.flatnonzero(unscored)
            labels[unscored_positions[row_valid]] = np.argmax(rows[row_valid], axis=1)
        return labels

    flat = raw.reshape(-1)
    if raw.dtype.kind in "USO":
        label_to_idx = {label: i for i, label in enumerate(Q8_ORDER)}
        for position, value in enumerate(flat):
            label = _decode_label(value)
            if mask_flat[position] and label not in label_to_idx:
                raise EvaluationError(
                    f"{source} contains unrecognized scored label {label!r} "
                    f"at flattened position {position}; expected one of {Q8_ORDER}."
                )
            if label in label_to_idx:
                labels[position] = label_to_idx[label]
        return labels

    if raw.dtype.kind not in "iuf":
        raise EvaluationError(f"{source} has unsupported dtype {raw.dtype}.")

    scored_values = flat[mask_flat]
    if raw.dtype.kind == "f":
        if not np.isfinite(scored_values).all():
            raise EvaluationError(f"{source} contains NaN or infinity at scored positions.")
        if not np.equal(scored_values, np.floor(scored_values)).all():
            raise EvaluationError(f"{source} contains non-integer values at scored positions.")
    if np.any((scored_values < 0) | (scored_values > 7)):
        bad = np.unique(scored_values[(scored_values < 0) | (scored_values > 7)]).tolist()
        raise EvaluationError(f"{source} contains scored class IDs outside 0..7: {bad}.")
    labels[mask_flat] = scored_values.astype(np.int64)



    unscored = ~mask_flat
    if unscored.any():
        unscored_values = flat[unscored]
        context_valid = np.isfinite(unscored_values) if raw.dtype.kind == "f" else np.ones(unscored_values.shape, dtype=bool)
        if raw.dtype.kind == "f":
            context_valid &= np.equal(unscored_values, np.floor(unscored_values))
        context_valid &= (unscored_values >= 0) & (unscored_values <= 7)
        positions = np.flatnonzero(unscored)
        labels[positions[context_valid]] = unscored_values[context_valid].astype(np.int64)
    return labels


def _resolve_npz_key(keys: list[str], requested: str | None,
                     candidates: tuple[str, ...], role: str) -> str:
    if requested is not None:
        if requested not in keys:
            raise EvaluationError(
                f"Ground-truth archive has no {role} key {requested!r}. Available keys: {keys}."
            )
        return requested
    for candidate in candidates:
        if candidate in keys:
            return candidate
    raise EvaluationError(
        f"Could not identify the {role} key in cb513.npz. "
        f"Available keys: {keys}. Specify it on the command line."
    )




def load_predictions(base: Path, model_name: str) -> np.ndarray:
    path = base / MODELS[model_name]
    if not path.is_file():
        raise EvaluationError(f"Prediction file not found: {path}")
    try:
        arr = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise EvaluationError(f"Could not load prediction file {path}: {exc}") from exc
    if not isinstance(arr, np.ndarray):
        raise EvaluationError(f"{path} is not a standalone .npy prediction array.")
    if arr.shape != (EXPECTED_TOTAL, len(Q8_ORDER)):
        raise EvaluationError(
            f"{model_name} predictions in {path} have shape {arr.shape}; "
            f"expected ({EXPECTED_TOTAL}, {len(Q8_ORDER)})."
        )
    if not np.issubdtype(arr.dtype, np.floating):
        raise EvaluationError(f"{model_name} predictions in {path} must be floating point; got {arr.dtype}.")
    if not np.isfinite(arr).all():
        count = int((~np.isfinite(arr)).sum())
        raise EvaluationError(f"{model_name} predictions in {path} contain {count} NaN/Inf values.")
    return arr


def load_index(base: Path, model_name: str) -> dict:
    path = base / INDEX_FILES[model_name]
    if not path.is_file():
        raise EvaluationError(f"Prediction index file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            index = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationError(f"Could not read JSON index {path}: {exc}") from exc
    if not isinstance(index, dict):
        raise EvaluationError(f"Index file {path} must contain a JSON object.")
    missing = REQUIRED_INDEX_KEYS - set(index)
    if missing:
        raise EvaluationError(f"Index file {path} is missing required keys: {sorted(missing)}.")
    return index


def load_ground_truth(
    base: Path,
    truth_key: str | None = None,
    mask_key: str | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Load labels, validated scored mask, and optional row-alignment metadata."""
    path = base / "data" / "processed" / "cb513.npz"
    if not path.is_file():
        raise EvaluationError(f"Ground-truth file not found: {path}")

    try:
        with np.load(path, allow_pickle=False) as archive:
            keys = list(archive.files)
            label_key = _resolve_npz_key(
                keys, truth_key,
                ("labels", "y", "truth", "ground_truth", "q8_labels", "q8_label"),
                "label",
            )
            scored_mask_key = _resolve_npz_key(
                keys, mask_key,
                ("mask", "scored_mask", "valid_mask", "scored", "valid"),
                "scored-mask",
            )
            raw_labels = np.asarray(archive[label_key])
            raw_mask = np.asarray(archive[scored_mask_key])

            truth_metadata = {
                key: np.asarray(archive[key]).copy()
                for key in TRUTH_METADATA_KEYS if key in keys
            }



            uid_source_key = "uids" if "uids" in truth_metadata else ("uid" if "uid" in truth_metadata else None)
            if "uids" not in truth_metadata and "uid" in truth_metadata:
                truth_metadata["uids"] = truth_metadata["uid"]

            truth_metadata["_label_key"] = label_key
            truth_metadata["_mask_key"] = scored_mask_key
            truth_metadata["_uid_source_key"] = uid_source_key
    except EvaluationError:
        raise
    except (OSError, ValueError, KeyError) as exc:
        raise EvaluationError(f"Could not read ground-truth archive {path}: {exc}") from exc

    if raw_labels.size == 0:
        raise EvaluationError(f"Ground-truth label array {label_key!r} in {path} is empty.")

    numeric = raw_labels.dtype.kind in "iufb"
    one_hot = numeric and raw_labels.ndim >= 2 and raw_labels.shape[-1] == len(Q8_ORDER)
    sample_shape = raw_labels.shape[:-1] if one_hot else raw_labels.shape
    n_observations = int(np.prod(sample_shape))
    if raw_mask.shape not in (sample_shape, (n_observations,)):
        raise EvaluationError(
            f"Mask {scored_mask_key!r} in {path} has shape {raw_mask.shape}; "
            f"expected {sample_shape} (or flattened {(n_observations,)})."
        )
    mask = normalize_mask(raw_mask, n_observations, f"mask {scored_mask_key!r} in {path}")

    if n_observations != EXPECTED_TOTAL:
        raise EvaluationError(
            f"Ground-truth labels in {path} represent {n_observations} observations; "
            f"expected {EXPECTED_TOTAL}."
        )
    n_scored = int(mask.sum())
    if n_scored != EXPECTED_SCORED:
        raise EvaluationError(
            f"Scored mask {scored_mask_key!r} in {path} selects {n_scored} observations; "
            f"expected {EXPECTED_SCORED}. Check the key and data contract."
        )

    labels = normalize_ground_truth_labels(raw_labels, mask, f"labels {label_key!r} in {path}")
    print(
        f"[ground truth] Loaded {n_observations} observations, {n_scored} scored "
        f"(labels={label_key!r}, mask={scored_mask_key!r})."
    )
    return labels, mask, truth_metadata




def normalize_sequence_offsets(
    raw_offsets: Any,
    n_sequences: int,
    n_observations: int,
    source: str = "index offsets",
) -> list[int]:
    """Normalize per-sequence offsets to [0, ..., n_observations].

    Accepted representations:
    1. Boundary array of length n_sequences + 1 (includes final endpoint).
    2. Start-offset array of length n_sequences (final endpoint is array length).
    3. Contiguous [start, end] ranges with shape (n_sequences, 2).

    Ambiguous or non-contiguous representations are rejected rather than guessed.
    """
    offsets = np.asarray(raw_offsets)
    if offsets.dtype.kind not in "iu" or offsets.dtype.kind == "b":
        raise EvaluationError(f"{source} must contain integer offsets; received dtype {offsets.dtype}.")
    if offsets.ndim == 1:
        values = offsets.astype(np.int64, copy=False).tolist()
        if len(values) == n_sequences + 1:
            boundaries = values
        elif len(values) == n_sequences:
            boundaries = values + [n_observations]
        else:
            raise EvaluationError(
                f"{source} has {len(values)} values for {n_sequences} sequences; "
                f"expected {n_sequences} start offsets or {n_sequences + 1} boundaries."
            )
    elif offsets.ndim == 2 and offsets.shape == (n_sequences, 2):
        ranges = offsets.astype(np.int64, copy=False)
        if ranges[0, 0] != 0:
            raise EvaluationError(f"{source} must start at observation 0.")
        if not np.array_equal(ranges[1:, 0], ranges[:-1, 1]):
            raise EvaluationError(f"{source} contains gaps or overlaps between protein ranges.")
        boundaries = [int(ranges[0, 0])] + ranges[:, 1].astype(int).tolist()
    else:
        raise EvaluationError(
            f"{source} has shape {offsets.shape}; expected a 1-D offset array or "
            f"({n_sequences}, 2) start/end ranges."
        )

    boundary_array = np.asarray(boundaries, dtype=np.int64)
    if boundary_array.size != n_sequences + 1:
        raise EvaluationError(f"{source} could not be normalized to {n_sequences + 1} boundaries.")
    if boundary_array[0] != 0 or boundary_array[-1] != n_observations:
        raise EvaluationError(
            f"{source} must span observations 0 through {n_observations}; "
            f"got {boundary_array[0]} through {boundary_array[-1]}."
        )
    if np.any(np.diff(boundary_array) <= 0):
        raise EvaluationError(f"{source} must define non-empty, strictly increasing protein ranges.")
    return boundary_array.tolist()


def _stable_values(values: Any, name: str) -> list[Any]:
    if not isinstance(values, list):
        raise EvaluationError(f"Index field {name!r} must be a JSON array.")
    return values


def _unique_json_values(values: list[Any]) -> bool:
    try:
        encoded = [json.dumps(value, sort_keys=True, separators=(",", ":")) for value in values]
    except (TypeError, ValueError):
        return False
    return len(encoded) == len(set(encoded))


def verify_alignment(
    indices: list[dict],
    prediction_shape: tuple[int, int] = (EXPECTED_TOTAL, len(Q8_ORDER)),
) -> dict:
    """Verify all model indexes against the fixed class order and one another."""
    if len(indices) != len(MODELS):
        raise EvaluationError(f"Expected {len(MODELS)} prediction indexes; received {len(indices)}.")
    if (len(prediction_shape) != 2 or prediction_shape[0] <= 0
            or prediction_shape[1] != len(Q8_ORDER)):
        raise EvaluationError(
            f"Prediction arrays must have a positive row count and {len(Q8_ORDER)} class columns; "
            f"received shape {prediction_shape}."
        )

    normalized = []
    reference_uids: list[Any] | None = None
    reference_offsets: list[int] | None = None
    reference_folds: list[Any] | None = None

    for position, index in enumerate(indices):
        model_name = list(MODELS)[position]
        missing = REQUIRED_INDEX_KEYS - set(index)
        if missing:
            raise EvaluationError(f"{model_name} index is missing required keys: {sorted(missing)}.")

        raw_shape = index["shape"]
        if not isinstance(raw_shape, list) or tuple(raw_shape) != prediction_shape:
            raise EvaluationError(
                f"{model_name} index declares shape {raw_shape!r}; "
                f"prediction array shape is {prediction_shape}."
            )

        raw_class_order = index["q8_order"]
        if isinstance(raw_class_order, str):
            class_order = list(raw_class_order)
        elif isinstance(raw_class_order, list):
            class_order = raw_class_order
        else:
            class_order = None
        if class_order != Q8_ORDER:
            raise EvaluationError(
                f"{model_name} index Q8 class order is {raw_class_order!r}; "
                f"required order is {Q8_ORDER}. Refusing to interpret score columns."
            )

        uids = _stable_values(index["uids"], f"{model_name}.uids")
        if not uids or not _unique_json_values(uids):
            raise EvaluationError(f"{model_name} index UIDs must be non-empty and unique.")
        fold_ids = _stable_values(index["fold_ids"], f"{model_name}.fold_ids")
        if len(fold_ids) != len(uids):
            raise EvaluationError(
                f"{model_name} has {len(uids)} UIDs but {len(fold_ids)} fold IDs; "
                "expected one fold ID per protein record."
            )
        if not isinstance(index["metadata"], dict):
            raise EvaluationError(f"{model_name} index metadata must be a JSON object.")

        offsets = normalize_sequence_offsets(
            index["offsets"], len(uids), prediction_shape[0], f"{model_name}.offsets"
        )

        if reference_uids is None:
            reference_uids = uids
            reference_offsets = offsets
            reference_folds = fold_ids
        else:
            if uids != reference_uids:
                raise EvaluationError(f"{model_name} UIDs differ from the baseline index.")
            if offsets != reference_offsets:
                raise EvaluationError(f"{model_name} sequence offsets differ from the baseline index.")
            if fold_ids != reference_folds:
                raise EvaluationError(f"{model_name} fold IDs differ from the baseline index.")
        normalized.append({"model": model_name, "shape": list(prediction_shape), "q8_order": class_order})

    if reference_uids is None or reference_offsets is None:
        raise EvaluationError("Could not establish a reference prediction index for alignment.")
    return {
        "models_aligned": True,
        "class_order_verified": True,
        "n_sequences": len(reference_uids),
        "n_observations": prediction_shape[0],
        "sequence_boundaries": reference_offsets,
        "models": normalized,
        "note": "Prediction indexes agree with one another and with the required Q8 class order.",
    }


def verify_truth_alignment(
    truth_metadata: dict[str, np.ndarray],
    reference_index: dict,
    sequence_boundaries: list[int],
    n_observations: int = EXPECTED_TOTAL,
) -> dict:
    """Check truth row-order metadata when the NPZ supplies it.

    If the archive has no UID/offset metadata, row-order alignment cannot be
    established from array lengths alone. The result explicitly says so.
    """
    checked: list[str] = []
    for key in ("uids", "fold_ids"):
        if key in truth_metadata:
            truth_values = np.asarray(truth_metadata[key]).reshape(-1).tolist()
            if truth_values != reference_index[key]:
                raise EvaluationError(
                    f"Ground-truth {key} do not match the prediction index. "
                    "The label rows may not correspond to the prediction rows."
                )
            checked.append(key)

    if "offsets" in truth_metadata:
        truth_offsets = normalize_sequence_offsets(
            truth_metadata["offsets"],
            len(reference_index["uids"]),
            n_observations,
            "ground-truth offsets",
        )
        if truth_offsets != sequence_boundaries:
            raise EvaluationError(
                "Ground-truth sequence offsets do not match the prediction indexes."
            )
        checked.append("offsets")

    has_ids_and_boundaries = "uids" in checked and "offsets" in checked
    return {
        "verified": has_ids_and_boundaries,
        "metadata_fields_checked": checked,
        "requires_team_confirmation": not has_ids_and_boundaries,
        "note": (
            "Ground-truth UIDs and sequence offsets match the prediction index."
            if has_ids_and_boundaries else
            "The NPZ does not provide both UIDs and offsets; equal array lengths "
            "cannot prove truth-to-prediction row alignment. Confirm row order with the team."
        ),
    }




def compute_metrics(truth_idx: np.ndarray, pred_idx: np.ndarray) -> dict:
    """Compute Q8 and Q3 metrics with fixed, documented macro-F1 class sets."""
    truth = _require_1d_class_vector(truth_idx, "truth_idx")
    pred = _require_1d_class_vector(pred_idx, "pred_idx")
    if truth.shape != pred.shape:
        raise EvaluationError(f"Truth and prediction shapes differ: {truth.shape} vs {pred.shape}.")

    q8_acc = accuracy_score(truth, pred)
    q8_macro_f1 = f1_score(
        truth, pred, labels=list(range(8)), average="macro", zero_division=0
    )
    q8_weighted_f1 = f1_score(
        truth, pred, labels=list(range(8)), average="weighted", zero_division=0
    )
    q8_mcc = matthews_corrcoef(truth, pred)

    truth3 = np.asarray([Q8_TO_Q3[Q8_ORDER[value]] for value in truth])
    pred3 = np.asarray([Q8_TO_Q3[Q8_ORDER[value]] for value in pred])
    q3_acc = accuracy_score(truth3, pred3)
    q3_macro_f1 = f1_score(
        truth3, pred3, labels=Q3_ORDER, average="macro", zero_division=0
    )

    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, pred, labels=list(range(8)), zero_division=0
    )
    per_class = {
        Q8_ORDER[i]: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
        }
        for i in range(8)
    }
    matrix = confusion_matrix(truth, pred, labels=list(range(8)))

    return {
        "q8_accuracy": float(q8_acc),
        "q8_macro_f1": float(q8_macro_f1),
        "q8_macro_f1_classes": Q8_ORDER.copy(),
        "q8_weighted_f1": float(q8_weighted_f1),
        "q8_mcc": float(q8_mcc),
        "q3_accuracy": float(q3_acc),
        "q3_macro_f1": float(q3_macro_f1),
        "q3_macro_f1_classes": Q3_ORDER.copy(),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_rows": "true labels",
        "confusion_matrix_columns": "predicted labels",
    }




def _boundary_metric_summary(
    target_mask: np.ndarray,
    truth_full: np.ndarray,
    pred_full: np.ndarray,
    method_id: str,
    definition: str,
    qualifying_run_count: int | None = None,
) -> dict:
    """Summarize G recall and predicted-label counts for a selected subgroup."""
    g_id = Q8_ORDER.index("G")
    h_id = Q8_ORDER.index("H")
    target_positions = np.asarray(target_mask, dtype=bool)
    n_positions = int(target_positions.sum())
    if n_positions:
        target_truth = truth_full[target_positions]
        target_pred = pred_full[target_positions]
        correct = int((target_pred == target_truth).sum())
        pred_g = int((target_pred == g_id).sum())
        pred_h = int((target_pred == h_id).sum())
        pred_other = n_positions - pred_g - pred_h
        recall = correct / n_positions
    else:
        correct = pred_g = pred_h = pred_other = 0
        recall = None

    result = {
        "method_id": method_id,
        "definition": definition,
        "scored_G_positions": n_positions,
        "correct_G_positions": correct,
        "G_recall": float(recall) if recall is not None else None,
        "prediction_counts": {
            "predicted_G": pred_g,
            "predicted_H": pred_h,
            "predicted_other": pred_other,
            "count_check": pred_g + pred_h + pred_other,
        },
        "confusion_matrix": {
            "row_labels": ["G"],
            "column_labels": ["G", "H", "OTHER"],
            "matrix": [[pred_g, pred_h, pred_other]],
        },
    }
    if qualifying_run_count is not None:
        result["qualifying_G_runs"] = int(qualifying_run_count)
    return result


def hg_boundary_analysis(
    truth_full: np.ndarray,
    pred_full: np.ndarray,
    mask: np.ndarray,
    sequence_boundaries: list[int],
) -> dict:
    """Return SecNet-style primary G-stretch recall and direct-contact sensitivity.

    Primary definition:
      - Find maximal contiguous runs of true G labels within each protein.
      - A complete G run qualifies if the immediately preceding or following
        original residue in that same protein is labeled H.
      - Every valid_mask-scored G residue in a qualifying G run enters recall.

    Sensitivity definition:
      - Count only valid_mask-scored true-G residues that themselves touch an
        immediately adjacent true-H residue (the terminal G residue at a
        G/H interface).

    Neighbor labels are read from the full Q8 context, including valid Q8
    labels at unscored positions. Unscored positions never enter the recall
    denominator. Invalid/sentinel labels (-1) break runs. No protein boundary
    is crossed. No minimum run-length threshold is added because the SecNet
    article describes the G...G/H...H subclasses but does not give a numeric
    threshold for the abutting subclass.
    """
    truth_array = np.asarray(truth_full)
    predictions_full = np.asarray(pred_full)
    mask_array = np.asarray(mask)
    if truth_array.ndim != 1:
        raise EvaluationError(f"Full truth must be one-dimensional; got shape {truth_array.shape}.")
    if predictions_full.ndim != 1 or predictions_full.size != truth_array.size:
        raise EvaluationError(
            f"Full predictions must be a one-dimensional array of length "
            f"{truth_array.size}; got shape {predictions_full.shape}."
        )
    if mask_array.ndim != 1 or mask_array.size != truth_array.size or mask_array.dtype.kind != "b":
        raise EvaluationError("Boundary mask must be a one-dimensional boolean array matching the full arrays.")
    if truth_array.dtype.kind not in "iu" or np.any((truth_array[mask_array] < 0) | (truth_array[mask_array] >= 8)):
        raise EvaluationError("Scored truth labels must be integer Q8 IDs in the range 0..7.")
    if predictions_full.dtype.kind not in "iu" or np.any((predictions_full[mask_array] < 0) | (predictions_full[mask_array] >= 8)):
        raise EvaluationError("Scored prediction labels must be integer Q8 IDs in the range 0..7.")
    boundaries = np.asarray(sequence_boundaries)
    if boundaries.ndim != 1 or boundaries.size < 2 or boundaries.dtype.kind not in "iu":
        raise EvaluationError("Sequence boundaries must be a one-dimensional integer offset array.")
    boundaries = boundaries.astype(np.int64, copy=False)
    if boundaries[0] != 0 or boundaries[-1] != truth_array.size or np.any(np.diff(boundaries) <= 0):
        raise EvaluationError("Sequence boundaries must span the arrays with strictly increasing values.")

    g_id = Q8_ORDER.index("G")
    h_id = Q8_ORDER.index("H")
    g_context_mask = truth_array == g_id
    h_context_mask = truth_array == h_id
    primary_g_run_mask = np.zeros(truth_array.size, dtype=bool)
    direct_contact_g_mask = np.zeros(truth_array.size, dtype=bool)
    qualifying_g_run_count = 0
    qualifying_g_run_count_with_scored_g = 0
    total_g_run_count = 0

    for protein_start, protein_end in zip(boundaries[:-1], boundaries[1:]):
        start_i, end_i = int(protein_start), int(protein_end)
        position = start_i
        while position < end_i:
            if not g_context_mask[position]:
                position += 1
                continue
            run_start = position
            while position < end_i and g_context_mask[position]:
                position += 1
            run_end = position
            total_g_run_count += 1

            left_is_h = run_start > start_i and h_context_mask[run_start - 1]
            right_is_h = run_end < end_i and h_context_mask[run_end]
            if left_is_h or right_is_h:
                primary_g_run_mask[run_start:run_end] = True
                qualifying_g_run_count += 1
                if mask_array[run_start:run_end].any():
                    qualifying_g_run_count_with_scored_g += 1
                if left_is_h:
                    direct_contact_g_mask[run_start] = True
                if right_is_h:
                    direct_contact_g_mask[run_end - 1] = True

    primary_target = mask_array & g_context_mask & primary_g_run_mask
    direct_target = mask_array & direct_contact_g_mask
    all_g_target = mask_array & g_context_mask

    primary = _boundary_metric_summary(
        primary_target,
        truth_array,
        predictions_full,
        method_id="secnet_g_stretch_abutting_h_stretch",
        definition=(
            "Primary: all scored true-G residues in each maximal contiguous G run "
            "that directly abuts an H-labeled residue/run within the same protein."
        ),
        qualifying_run_count=qualifying_g_run_count,
    )
    primary["qualifying_G_runs_with_scored_G"] = int(qualifying_g_run_count_with_scored_g)
    sensitivity = _boundary_metric_summary(
        direct_target,
        truth_array,
        predictions_full,
        method_id="direct_g_h_contact_residues",
        definition=(
            "Sensitivity: only the scored terminal G residue(s) immediately "
            "touching an H-labeled residue at a G/H interface."
        ),
    )
    overall = _boundary_metric_summary(
        all_g_target,
        truth_array,
        predictions_full,
        method_id="all_scored_g_positions",
        definition="All valid_mask-scored true-G residues, regardless of H adjacency.",
    )
    overall["total_G_runs_in_sequence_context"] = int(total_g_run_count)

    decision = {
        "primary_method_id": "secnet_g_stretch_abutting_h_stretch",
        "primary_basis": (
            "Shapovalov et al. (2020), PLOS ONE 15(5):e0232528, Section 'Practicality "
            "of secondary structure prediction: Which and how many labels', Table 10. "
            "The paper subdivides true G residues into G stretches abutting H stretches "
            "('GG...G abut HH...H'), isolated GGG stretches, and isolated GGGG+ stretches."
        ),
        "primary_rationale": (
            "The whole G stretch is the unit in the original SecNet subclass, so recall "
            "is calculated across all scored G residues in a qualifying G stretch, not "
            "only the terminal G residue(s) at the contact."
        ),
        "sensitivity_method_id": "direct_g_h_contact_residues",
        "sensitivity_rationale": (
            "Reports only the G residue(s) at the direct G/H interface to show how "
            "results change under a narrower residue-level boundary definition."
        ),
        "operational_rules": {
            "segments": "Maximal contiguous runs in the original Q8 label sequence, separately within each protein.",
            "minimum_run_length": "No additional length threshold; the paper does not state a numeric minimum for the G-abutting-H subclass.",
            "neighbor_labels": "Use valid Q8 ground-truth context labels even when the neighbor is excluded by valid_mask.",
            "scoring_mask": "valid_mask selects target G residues for recall denominators; unscored residues never enter metrics.",
            "unknown_unscored_labels": "Unknown/sentinel labels (-1) break a run and do not count as H neighbors.",
            "protein_boundaries": "Never infer adjacency across protein boundaries.",
        },
        "selection_policy": "Primary definition selected from the published SecNet methodology, not from model performance.",
        "paper_does_not_specify": [
            "A numeric minimum length for the G or H run in the abutting subclass.",
            "A special rule for benchmark positions excluded by valid_mask.",
        ],
    }

    return {
        "methodology_decision": decision,
        "primary_secnet_style_g_stretch": primary,
        "sensitivity_direct_contact_g_residues": sensitivity,
        "overall_all_scored_g": overall,
    }


def hg_boundary_audit(
    truth_full: np.ndarray,
    pred_full: np.ndarray,
    mask: np.ndarray,
    sequence_boundaries: list[int],
) -> dict:
    """Backward-compatible flat view of the direct-contact sensitivity metric."""
    analysis = hg_boundary_analysis(truth_full, pred_full, mask, sequence_boundaries)
    result = analysis["sensitivity_direct_contact_g_residues"]
    overall = analysis["overall_all_scored_g"]
    return {
        "total_G_positions": overall["scored_G_positions"],
        "correct_G_positions": overall["correct_G_positions"],
        "G_recall_all": overall["G_recall"],
        "G_adjoining_H_positions": result["scored_G_positions"],
        "correct_adjoining": result["correct_G_positions"],
        "G_recall_adjoining_H": result["G_recall"],
        "G_vs_H_confusion_adjoining": result["confusion_matrix"],
        "G_adjoining_H_prediction_counts": result["prediction_counts"],
        "neighbor_rule": analysis["methodology_decision"]["operational_rules"],
        "note": result["definition"],
    }




def correction_audit(
    baseline_pred: np.ndarray,
    auditnet_pred: np.ndarray,
    truth_idx: np.ndarray,
) -> dict:
    """Compare AuditNet with Baseline and enforce partition invariants at runtime."""
    baseline = _require_1d_class_vector(baseline_pred, "baseline_pred")
    auditnet = _require_1d_class_vector(auditnet_pred, "auditnet_pred")
    truth = _require_1d_class_vector(truth_idx, "truth_idx")
    if baseline.shape != auditnet.shape or baseline.shape != truth.shape:
        raise EvaluationError(
            "Correction audit requires equal one-dimensional shapes; received "
            f"baseline={baseline.shape}, auditnet={auditnet.shape}, truth={truth.shape}."
        )

    changed = baseline != auditnet
    baseline_correct = baseline == truth
    auditnet_correct = auditnet == truth

    beneficial_mask = changed & ~baseline_correct & auditnet_correct
    harmful_mask = changed & baseline_correct & ~auditnet_correct
    unresolved_mask = changed & ~baseline_correct & ~auditnet_correct

    n_changed = int(changed.sum())
    beneficial = int(beneficial_mask.sum())
    harmful = int(harmful_mask.sum())
    unresolved = int(unresolved_mask.sum())
    net = beneficial - harmful

    if n_changed != beneficial + harmful + unresolved:
        raise RuntimeError(
            "Correction partition invariant failed: changed must equal beneficial + harmful + unresolved."
        )
    if net != beneficial - harmful:
        raise RuntimeError("Correction net invariant failed: net must equal beneficial - harmful.")

    def class_breakdown(mask: np.ndarray) -> dict[str, int]:
        return {
            f"truth_{label}": int(np.sum(mask & (truth == class_id)))
            for class_id, label in enumerate(Q8_ORDER)
            if np.any(mask & (truth == class_id))
        }

    return {
        "total_changed": n_changed,
        "beneficial": beneficial,
        "harmful": harmful,
        "unresolved": unresolved,
        "net_corrections": net,
        "beneficial_by_truth_class": class_breakdown(beneficial_mask),
        "harmful_by_truth_class": class_breakdown(harmful_mask),
        "reference": "baseline",
        "invariants_verified": True,
    }




def _metrics_csv_text(all_metrics: dict[str, dict]) -> str:
    rows: list[dict[str, Any]] = []
    for model_name, metrics in all_metrics.items():
        row: dict[str, Any] = {"model": model_name}
        for key, value in metrics.items():
            if key not in ("per_class", "confusion_matrix", "q8_macro_f1_classes", "q3_macro_f1_classes",
                           "confusion_matrix_rows", "confusion_matrix_columns"):
                row[key] = value
        for label, class_metrics in metrics["per_class"].items():
            row[f"{label}_precision"] = class_metrics["precision"]
            row[f"{label}_recall"] = class_metrics["recall"]
            row[f"{label}_f1"] = class_metrics["f1"]
        rows.append(row)

    if not rows:
        raise EvaluationError("No model metrics were supplied for CSV export.")
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def write_outputs_atomically(output_dir: Path, outputs: dict[str, tuple[str, Any]]) -> None:
    """Serialize, stage, and commit all outputs with recoverable rollback.

    Each mapping value is ("json"|"csv", data). Every artifact is serialized
    before any existing result is moved. New files and backups are kept on the
    destination filesystem so os.replace remains atomic for each individual
    file operation.

    A backup is registered only after the original file has successfully moved
    into its backup location. If rollback cannot restore an original, its backup
    is deliberately preserved and its recovery path is included in the error.
    """
    output_dir.mkdir(parents=True, exist_ok=True)



    serialized: dict[str, str] = {}
    for filename, (format_name, data) in outputs.items():
        if Path(filename).name != filename or filename in {".", ".."}:
            raise EvaluationError(f"Output filename must not contain a directory: {filename!r}.")
        if format_name == "json":
            serialized[filename] = json.dumps(data, indent=2, allow_nan=False) + "\n"
        elif format_name == "csv":
            if not isinstance(data, dict):
                raise EvaluationError(f"CSV output {filename} must contain a metrics dictionary.")
            serialized[filename] = _metrics_csv_text(data)
        else:
            raise EvaluationError(f"Unsupported output format {format_name!r} for {filename}.")

    temporary_paths: dict[str, Path] = {}
    backup_paths: dict[str, Path] = {}
    backup_dir: Path | None = None
    committed: list[str] = []

    try:

        for filename, content in serialized.items():
            fd, temp_name = tempfile.mkstemp(
                prefix=f".{filename}.", suffix=".tmp", dir=output_dir
            )
            temp_path = Path(temp_name)
            temporary_paths[filename] = temp_path
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())

        try:




            for filename in serialized:
                target = output_dir / filename
                if target.exists():
                    if not target.is_file():
                        raise EvaluationError(f"Output path exists but is not a file: {target}")
                    if backup_dir is None:
                        backup_dir = Path(tempfile.mkdtemp(
                            prefix=".evaluation-backups-", dir=output_dir
                        ))
                    backup_path = backup_dir / filename
                    try:
                        os.replace(target, backup_path)
                    except Exception:



                        if backup_path.exists() and not target.exists():
                            backup_paths[filename] = backup_path
                        raise
                    else:

                        backup_paths[filename] = backup_path


            for filename, temp_path in temporary_paths.items():
                os.replace(temp_path, output_dir / filename)
                committed.append(filename)

        except Exception as commit_error:
            rollback_errors: list[str] = []



            for filename in reversed(committed):
                try:
                    (output_dir / filename).unlink(missing_ok=True)
                except OSError as rollback_error:
                    rollback_errors.append(
                        f"Could not remove newly published {filename}: {rollback_error}"
                    )



            for filename, backup_path in reversed(list(backup_paths.items())):
                if not backup_path.exists():
                    continue
                try:
                    os.replace(backup_path, output_dir / filename)
                except OSError as rollback_error:
                    rollback_errors.append(
                        f"Could not restore {filename}: {rollback_error}. "
                        f"Original file is preserved at: {backup_path}"
                    )
                else:
                    backup_paths.pop(filename, None)

            if rollback_errors:
                raise RuntimeError(
                    f"Output commit failed ({commit_error}); rollback also had errors: "
                    + "; ".join(rollback_errors)
                ) from commit_error
            raise




        for filename, backup_path in list(backup_paths.items()):
            try:
                backup_path.unlink(missing_ok=True)
            except OSError as cleanup_error:
                print(
                    f"[warning] New outputs were committed, but old backup for {filename} "
                    f"could not be removed: {backup_path} ({cleanup_error})"
                )
            else:
                backup_paths.pop(filename, None)

    finally:
        for temp_path in temporary_paths.values():
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass



        if backup_dir is not None:
            try:
                backup_dir.rmdir()
            except OSError:

                pass




def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CB513 secondary-structure evaluation.")
    parser.add_argument(
        "--base", required=True,
        help="Project directory containing role3/, role4/, role5/, and data/.",
    )
    parser.add_argument("--truth-key", default=None, help="Ground-truth label key in cb513.npz.")
    parser.add_argument("--mask-key", default=None, help="Scored-mask key in cb513.npz.")
    parser.add_argument(
        "--output-dir", default=None,
        help="Output directory (default: BASE/evaluation_results/).",
    )
    args = parser.parse_args(argv)

    base = Path(args.base).expanduser().resolve()
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir else base / "evaluation_results"
    )

    print("=" * 64)
    print("CB513 Secondary-Structure Evaluation")
    print("=" * 64)

    try:
        truth_full, mask, truth_metadata = load_ground_truth(base, args.truth_key, args.mask_key)

        predictions: dict[str, np.ndarray] = {}
        indexes: list[dict] = []
        for model_name in MODELS:
            predictions[model_name] = load_predictions(base, model_name)
            indexes.append(load_index(base, model_name))
            print(
                f"[loaded] {model_name}: {predictions[model_name].shape}, "
                f"dtype={predictions[model_name].dtype}"
            )

        alignment = verify_alignment(indexes, predictions["baseline"].shape)
        reference_index = indexes[0]
        truth_alignment = verify_truth_alignment(
            truth_metadata, reference_index, alignment["sequence_boundaries"], len(truth_full)
        )
        print("[alignment] Prediction indexes and expected Q8 class order: PASS")
        if truth_alignment["verified"]:
            print("[alignment] Ground-truth UIDs and sequence offsets: PASS")
        else:
            print("[alignment] WARNING: truth-to-prediction row order is not independently verified.")
            print("             Confirm the CB513 row order with the team before interpreting results.")


        pred_full = {
            model_name: np.argmax(score_array, axis=1).astype(np.int64)
            for model_name, score_array in predictions.items()
        }
        truth_scored = truth_full[mask]
        pred_scored = {
            model_name: values[mask]
            for model_name, values in pred_full.items()
        }

        all_metrics: dict[str, dict] = {}
        for model_name in MODELS:
            all_metrics[model_name] = compute_metrics(truth_scored, pred_scored[model_name])
            metrics = all_metrics[model_name]
            print(
                f"\n[{model_name}] Q8 acc={metrics['q8_accuracy']:.4f}  "
                f"Q3 acc={metrics['q3_accuracy']:.4f}  "
                f"Q8 macro-F1={metrics['q8_macro_f1']:.4f}  MCC={metrics['q8_mcc']:.4f}"
            )

        boundary_results: dict[str, dict] = {}
        for model_name in MODELS:
            boundary_results[model_name] = hg_boundary_analysis(
                truth_full, pred_full[model_name], mask, alignment["sequence_boundaries"]
            )
            boundary = boundary_results[model_name]
            primary = boundary["primary_secnet_style_g_stretch"]
            sensitivity = boundary["sensitivity_direct_contact_g_residues"]
            print(
                f"[{model_name}] PRIMARY SecNet-style G-stretch recall="
                f"{'N/A' if primary['G_recall'] is None else f"{primary['G_recall']:.4f}"} "
                f"(n={primary['scored_G_positions']}); "
                f"SENSITIVITY direct-contact recall="
                f"{'N/A' if sensitivity['G_recall'] is None else f"{sensitivity['G_recall']:.4f}"} "
                f"(n={sensitivity['scored_G_positions']})"
            )

        corrections = correction_audit(
            pred_scored["baseline"], pred_scored["auditnet"], truth_scored
        )
        print(
            f"[corrections] changed={corrections['total_changed']}  "
            f"beneficial={corrections['beneficial']}  harmful={corrections['harmful']}  "
            f"unresolved={corrections['unresolved']}  net={corrections['net_corrections']:+d}"
        )


        reference = {"total_changed": 84, "beneficial": 28, "harmful": 33, "net": -5}
        reference_match = (
            corrections["total_changed"] == reference["total_changed"]
            and corrections["beneficial"] == reference["beneficial"]
            and corrections["harmful"] == reference["harmful"]
            and corrections["net_corrections"] == reference["net"]
        )
        print(
            "[corrections] Matches preliminary Role 5 figures: "
            f"{'YES' if reference_match else 'NO — investigate'}"
        )

        confusion_payload = {
            model_name: {
                "labels": Q8_ORDER,
                "rows": "true labels",
                "columns": "predicted labels",
                "matrix": all_metrics[model_name]["confusion_matrix"],
            }
            for model_name in MODELS
        }
        summary = {
            "alignment": alignment,
            "truth_row_alignment": truth_alignment,
            "ground_truth_label_key": truth_metadata.get("_label_key"),
            "scored_mask_key": truth_metadata.get("_mask_key"),
            "ground_truth_uid_field": truth_metadata.get("_uid_source_key"),
            "n_scored": int(mask.sum()),
            "n_total": int(len(truth_full)),
            "q8_class_order": Q8_ORDER,
            "q8_macro_f1_policy": "Mean over all eight Q8 classes; absent classes receive 0 (zero_division=0).",
            "q3_macro_f1_policy": "Mean over H, E, C; absent classes receive 0 (zero_division=0).",
            "boundary_methodology_decision": boundary_results[next(iter(MODELS))]["methodology_decision"],
            "boundary_primary_method_id": "secnet_g_stretch_abutting_h_stretch",
            "boundary_sensitivity_method_id": "direct_g_h_contact_residues",
            "boundary_method_selection_based_on_model_performance": False,
            "models": {
                model_name: {
                    key: value for key, value in metrics.items()
                    if key not in ("per_class", "confusion_matrix")
                }
                for model_name, metrics in all_metrics.items()
            },
            "corrections_match_preliminary_role5_reference": reference_match,
            "preliminary_role5_reference": reference,
        }

        outputs = {
            "metrics.csv": ("csv", all_metrics),
            "confusion_matrices.json": ("json", confusion_payload),
            "boundary_audit.json": ("json", boundary_results),
            "correction_audit.json": ("json", corrections),
            "evaluation_summary.json": ("json", summary),
        }
        write_outputs_atomically(output_dir, outputs)

    except (EvaluationError, OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"ERROR: {exc}\n")

    print("\n" + "=" * 64)
    print(f"All five outputs written to: {output_dir}")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
