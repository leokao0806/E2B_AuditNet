
"""Synthetic regression tests for evaluation.py.

Run with either:
    python -m pytest test_evaluation.py -v
    python test_evaluation.py

Tests use synthetic inputs only; they do not validate the real CB513 archive,
biological boundary definition, or team-provided row-order contract.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from scripts import evaluation as ev


def _index(
    q8_order=None,
    offsets=None,
    uids=None,
    fold_ids=None,
    shape=(4, 8),
):
    uids = ["protein-a", "protein-b"] if uids is None else uids
    offsets = [0, 2, 4] if offsets is None else offsets
    fold_ids = [0, 0] if fold_ids is None else fold_ids
    return {
        "format": "synthetic-v1",
        "probabilities": "synthetic.npy",
        "shape": list(shape),
        "q8_order": ev.Q8_ORDER.copy() if q8_order is None else q8_order,
        "uids": list(uids),
        "offsets": offsets,
        "fold_ids": list(fold_ids),
        "metadata": {},
    }


def test_compute_metrics_perfect():
    """Perfect predictions produce 1.0 metrics and an 8x8 identity matrix."""
    truth = np.array([0, 1, 2, 3, 4, 5, 6, 7] * 10)
    metrics = ev.compute_metrics(truth, truth.copy())
    assert metrics["q8_accuracy"] == 1.0
    assert metrics["q8_macro_f1"] == 1.0
    assert metrics["q8_weighted_f1"] == 1.0
    assert metrics["q8_mcc"] == 1.0
    assert metrics["q3_accuracy"] == 1.0
    assert metrics["q3_macro_f1"] == 1.0
    assert np.array_equal(np.asarray(metrics["confusion_matrix"]), np.eye(8, dtype=int) * 10)
    print("  PASS: test_compute_metrics_perfect")


def test_compute_metrics_all_wrong():
    truth = np.array([0, 1, 2, 3, 4, 5, 6, 7] * 10)
    pred = (truth + 1) % 8
    metrics = ev.compute_metrics(truth, pred)
    assert metrics["q8_accuracy"] == 0.0
    assert metrics["q8_macro_f1"] == 0.0
    print("  PASS: test_compute_metrics_all_wrong")


def test_compute_metrics_q3_mapping():
    """G and H differ in Q8 but map to the same Q3 class."""
    truth = np.full(10, ev.Q8_ORDER.index("G"))
    pred = np.full(10, ev.Q8_ORDER.index("H"))
    metrics = ev.compute_metrics(truth, pred)
    assert metrics["q8_accuracy"] == 0.0
    assert metrics["q3_accuracy"] == 1.0
    assert metrics["q3_macro_f1"] == pytest.approx(1 / 3)
    print("  PASS: test_compute_metrics_q3_mapping")


def test_compute_metrics_known_f1():
    """Per-class F1 remains correct when other Q8 classes are absent."""
    truth = np.array([0] * 5 + [1] * 5)
    pred = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 1])
    metrics = ev.compute_metrics(truth, pred)
    assert metrics["per_class"]["G"]["f1"] == pytest.approx(0.8)
    assert metrics["per_class"]["H"]["f1"] == pytest.approx(0.8)
    assert metrics["q8_macro_f1"] == pytest.approx(0.2)
    assert metrics["q8_macro_f1_classes"] == ev.Q8_ORDER
    print("  PASS: test_compute_metrics_known_f1")


def test_compute_metrics_rejects_bad_vectors():
    with pytest.raises(ev.EvaluationError, match="one-dimensional"):
        ev.compute_metrics(np.array([[0, 1]]), np.array([0, 1]))
    with pytest.raises(ev.EvaluationError, match="shapes differ"):
        ev.compute_metrics(np.array([0, 1]), np.array([0]))
    with pytest.raises(ev.EvaluationError, match="empty"):
        ev.compute_metrics(np.array([], dtype=int), np.array([], dtype=int))
    print("  PASS: test_compute_metrics_rejects_bad_vectors")


def test_boundary_audit_basic():
    h, g = ev.Q8_ORDER.index("H"), ev.Q8_ORDER.index("G")
    truth = np.array([h, h, g, h, h])
    pred = np.array([h, h, h, h, h])
    mask = np.ones(5, dtype=bool)
    result = ev.hg_boundary_audit(truth, pred, mask, [0, 5])
    assert result["total_G_positions"] == 1
    assert result["G_adjoining_H_positions"] == 1
    assert result["G_recall_adjoining_H"] == 0.0
    assert result["G_recall_all"] == 0.0
    print("  PASS: test_boundary_audit_basic")


def test_boundary_audit_correct():
    h, g = ev.Q8_ORDER.index("H"), ev.Q8_ORDER.index("G")
    truth = np.array([h, h, g, h, h])
    pred = truth.copy()
    result = ev.hg_boundary_audit(truth, pred, np.ones(5, dtype=bool), [0, 5])
    assert result["G_recall_adjoining_H"] == 1.0
    assert result["G_recall_all"] == 1.0
    print("  PASS: test_boundary_audit_correct")


def test_boundary_audit_empty_subgroup_keeps_overall_recall():
    """A correct isolated G retains overall recall 1.0 when subgroup is empty."""
    h, g, c = (ev.Q8_ORDER.index(x) for x in ("H", "G", "C"))
    truth = np.array([c, c, g, c, c])
    pred = truth.copy()
    result = ev.hg_boundary_audit(truth, pred, np.ones(5, dtype=bool), [0, 5])
    assert result["G_adjoining_H_positions"] == 0
    assert result["G_recall_adjoining_H"] is None
    assert result["G_recall_all"] == 1.0
    print("  PASS: test_boundary_audit_empty_subgroup_keeps_overall_recall")


def test_boundary_audit_does_not_bridge_masked_gap():
    """Filtering out an unscored residue must not make its neighbors adjacent."""
    h, g, c = (ev.Q8_ORDER.index(x) for x in ("H", "G", "C"))

    truth = np.array([g, c, h])
    pred = truth.copy()
    mask = np.array([True, False, True])
    result = ev.hg_boundary_audit(truth, pred, mask, [0, 3])
    assert result["G_adjoining_H_positions"] == 0
    assert result["G_recall_all"] == 1.0
    assert result["G_recall_adjoining_H"] is None
    print("  PASS: test_boundary_audit_does_not_bridge_masked_gap")


def test_boundary_audit_does_not_cross_protein_boundary():
    """Last residue of one protein is not adjacent to first residue of next."""
    h, g = ev.Q8_ORDER.index("H"), ev.Q8_ORDER.index("G")
    c = ev.Q8_ORDER.index("C")
    truth = np.array([c, g, h, c])
    pred = truth.copy()

    result = ev.hg_boundary_audit(truth, pred, np.ones(4, dtype=bool), [0, 2, 4])
    assert result["G_adjoining_H_positions"] == 0
    assert result["G_recall_all"] == 1.0
    print("  PASS: test_boundary_audit_does_not_cross_protein_boundary")


def test_boundary_audit_counts_predictions_outside_g_h():
    """An I prediction is counted as OTHER instead of disappearing from matrix."""
    h, g, i = (ev.Q8_ORDER.index(x) for x in ("H", "G", "I"))
    truth = np.array([h, g, h])
    pred = np.array([h, i, h])
    result = ev.hg_boundary_audit(truth, pred, np.ones(3, dtype=bool), [0, 3])
    counts = result["G_adjoining_H_prediction_counts"]
    assert counts == {
        "predicted_G": 0,
        "predicted_H": 0,
        "predicted_other": 1,
        "count_check": 1,
    }
    assert sum(result["G_vs_H_confusion_adjoining"]["matrix"][0]) == 1
    print("  PASS: test_boundary_audit_counts_predictions_outside_g_h")


def test_secnet_primary_uses_entire_g_stretch_sensitivity_uses_contact_residues():
    """SecNet-style primary scores the full abutting G run, not only its endpoints."""
    h, g, c = (ev.Q8_ORDER.index(x) for x in ("H", "G", "C"))
    truth = np.array([h, h, g, g, g, h, h])
    pred = np.array([h, h, g, h, g, h, h])
    mask = np.ones(truth.size, dtype=bool)

    result = ev.hg_boundary_analysis(truth, pred, mask, [0, truth.size])
    primary = result["primary_secnet_style_g_stretch"]
    sensitivity = result["sensitivity_direct_contact_g_residues"]

    assert primary["qualifying_G_runs"] == 1
    assert primary["scored_G_positions"] == 3
    assert primary["correct_G_positions"] == 2
    assert primary["G_recall"] == pytest.approx(2 / 3)
    assert sensitivity["scored_G_positions"] == 2
    assert sensitivity["correct_G_positions"] == 2
    assert sensitivity["G_recall"] == 1.0
    assert result["methodology_decision"]["primary_method_id"] == "secnet_g_stretch_abutting_h_stretch"
    assert result["methodology_decision"]["selection_policy"].endswith("not from model performance.")
    print("  PASS: test_secnet_primary_uses_entire_g_stretch_sensitivity_uses_contact_residues")


def test_unscored_but_valid_h_neighbor_provides_biological_context():
    """A true H label may define the segment even when it is not scored itself."""
    h, g, c = (ev.Q8_ORDER.index(x) for x in ("H", "G", "C"))
    truth = np.array([h, g, g, g, c])
    pred = truth.copy()
    mask = np.array([False, True, True, True, True])

    result = ev.hg_boundary_analysis(truth, pred, mask, [0, truth.size])
    primary = result["primary_secnet_style_g_stretch"]
    sensitivity = result["sensitivity_direct_contact_g_residues"]
    assert primary["scored_G_positions"] == 3
    assert primary["G_recall"] == 1.0
    assert sensitivity["scored_G_positions"] == 1
    assert sensitivity["G_recall"] == 1.0
    print("  PASS: test_unscored_but_valid_h_neighbor_provides_biological_context")


def test_single_h_label_is_not_given_an_undocumented_length_cutoff():
    """No H-run length threshold is added because the reference does not specify one."""
    h, g = ev.Q8_ORDER.index("H"), ev.Q8_ORDER.index("G")
    truth = np.array([h, g, g])
    result = ev.hg_boundary_analysis(truth, truth.copy(), np.ones(3, dtype=bool), [0, 3])
    assert result["primary_secnet_style_g_stretch"]["scored_G_positions"] == 2
    assert result["primary_secnet_style_g_stretch"]["G_recall"] == 1.0
    print("  PASS: test_single_h_label_is_not_given_an_undocumented_length_cutoff")


def test_primary_g_runs_never_bridge_unknown_labels_or_protein_boundaries():
    """Unknown labels and protein offsets break G/H segment adjacency."""
    h, g, c = (ev.Q8_ORDER.index(x) for x in ("H", "G", "C"))
    truth = np.array([g, -1, h, c, g, h])
    mask = np.array([True, False, True, True, True, True])



    result = ev.hg_boundary_analysis(truth, np.array([g, 0, h, c, g, h]), mask, [0, 4, 6])
    primary = result["primary_secnet_style_g_stretch"]
    assert primary["scored_G_positions"] == 1
    assert primary["qualifying_G_runs"] == 1
    print("  PASS: test_primary_g_runs_never_bridge_unknown_labels_or_protein_boundaries")


def test_normalize_mask_rejects_nonbinary_values():
    with pytest.raises(ev.EvaluationError, match="only 0 and 1"):
        ev.normalize_mask(np.array([0, 2, 1]), 3)
    with pytest.raises(ev.EvaluationError, match="NaN or infinity"):
        ev.normalize_mask(np.array([0.0, np.nan, 1.0]), 3)
    assert ev.normalize_mask(np.array([False, True, False]), 3).tolist() == [False, True, False]
    print("  PASS: test_normalize_mask_rejects_nonbinary_values")


def test_one_hot_labels_reject_all_zero_and_nan_rows():
    mask = np.array([True, True])
    all_zero = np.zeros((2, 8), dtype=float)
    with pytest.raises(ev.EvaluationError, match="exactly one active class"):
        ev.normalize_ground_truth_labels(all_zero, mask)
    nan_row = np.zeros((2, 8), dtype=float)
    nan_row[0, 0] = np.nan
    with pytest.raises(ev.EvaluationError, match="NaN or infinity"):
        ev.normalize_ground_truth_labels(nan_row, mask)
    print("  PASS: test_one_hot_labels_reject_all_zero_and_nan_rows")


def test_one_hot_labels_ignore_invalid_unscored_rows():
    one_hot = np.zeros((2, 8), dtype=float)
    one_hot[0, 3] = 1
    one_hot[1, :] = np.nan
    labels = ev.normalize_ground_truth_labels(one_hot, np.array([True, False]))
    assert labels.tolist() == [3, -1]
    print("  PASS: test_one_hot_labels_ignore_invalid_unscored_rows")


def test_ground_truth_labels_validate_only_scored_values():
    labels = ev.normalize_ground_truth_labels(
        np.array([2.0, np.nan, 4.0]), np.array([True, False, True])
    )
    assert labels.tolist() == [2, -1, 4]
    with pytest.raises(ev.EvaluationError, match="non-integer"):
        ev.normalize_ground_truth_labels(np.array([1.5]), np.array([True]))
    with pytest.raises(ev.EvaluationError, match="outside 0..7"):
        ev.normalize_ground_truth_labels(np.array([8]), np.array([True]))
    print("  PASS: test_ground_truth_labels_validate_only_scored_values")



def test_load_ground_truth_supports_cb513_archive_field_names():
    """CB513 uses q8_label and uid (singular), not q8_labels/uids."""
    with tempfile.TemporaryDirectory() as temp_dir:
        base = Path(temp_dir)
        data_dir = base / "data" / "processed"
        data_dir.mkdir(parents=True)
        original_total = ev.EXPECTED_TOTAL
        original_scored = ev.EXPECTED_SCORED
        ev.EXPECTED_TOTAL = 4
        ev.EXPECTED_SCORED = 2
        try:
            np.savez(
                data_dir / "cb513.npz",
                q8_label=np.array([0, 7, 1, 6], dtype=np.int8),
                valid_mask=np.array([True, False, True, False]),
                uid=np.array(["protein-a", "protein-b"]),
                offsets=np.array([0, 2, 4], dtype=np.int64),
            )
            truth, mask, metadata = ev.load_ground_truth(base)
        finally:
            ev.EXPECTED_TOTAL = original_total
            ev.EXPECTED_SCORED = original_scored

        assert truth.tolist() == [0, 7, 1, 6]
        assert mask.tolist() == [True, False, True, False]
        assert metadata["uids"].tolist() == ["protein-a", "protein-b"]
        assert metadata["offsets"].tolist() == [0, 2, 4]
    print("  PASS: test_load_ground_truth_supports_cb513_archive_field_names")

def test_resolve_npz_key_reports_missing_requested_key():
    with pytest.raises(ev.EvaluationError, match="no label key 'typo'"):
        ev._resolve_npz_key(["labels", "mask"], "typo", ("labels",), "label")
    print("  PASS: test_resolve_npz_key_reports_missing_requested_key")


def test_empty_ground_truth_is_reported_before_reduction():
    with pytest.raises(ev.EvaluationError, match="is empty"):
        ev.normalize_ground_truth_labels(np.array([], dtype=int), np.array([], dtype=bool))
    print("  PASS: test_empty_ground_truth_is_reported_before_reduction")


def test_alignment_rejects_shared_wrong_class_order():
    reversed_order = list(reversed(ev.Q8_ORDER))
    indexes = [_index(q8_order=reversed_order) for _ in range(3)]
    with pytest.raises(ev.EvaluationError, match="required order"):
        ev.verify_alignment(indexes, prediction_shape=(4, 8))
    print("  PASS: test_alignment_rejects_shared_wrong_class_order")



def test_alignment_accepts_project_compact_q8_order_string():
    """The project JSON stores the class order as the compact string GHIBESTC."""
    indexes = [_index() for _ in range(3)]
    for index in indexes:
        index["q8_order"] = "GHIBESTC"
    result = ev.verify_alignment(indexes, prediction_shape=(4, 8))
    assert result["class_order_verified"] is True
    assert all(item["q8_order"] == ev.Q8_ORDER for item in result["models"])
    print("  PASS: test_alignment_accepts_project_compact_q8_order_string")

def test_alignment_checks_offsets_and_folds():
    indexes = [_index() for _ in range(3)]
    indexes[2]["offsets"] = [0, 1, 4]
    with pytest.raises(ev.EvaluationError, match="offsets differ"):
        ev.verify_alignment(indexes, prediction_shape=(4, 8))

    indexes = [_index() for _ in range(3)]
    indexes[1]["fold_ids"] = [1, 0]
    with pytest.raises(ev.EvaluationError, match="fold IDs differ"):
        ev.verify_alignment(indexes, prediction_shape=(4, 8))
    print("  PASS: test_alignment_checks_offsets_and_folds")


def test_normalize_sequence_offsets_supported_forms():
    assert ev.normalize_sequence_offsets([0, 2], 2, 5) == [0, 2, 5]
    assert ev.normalize_sequence_offsets([0, 2, 5], 2, 5) == [0, 2, 5]
    assert ev.normalize_sequence_offsets([[0, 2], [2, 5]], 2, 5) == [0, 2, 5]
    with pytest.raises(ev.EvaluationError, match="gaps or overlaps"):
        ev.normalize_sequence_offsets([[0, 2], [3, 5]], 2, 5)
    with pytest.raises(ev.EvaluationError, match="strictly increasing"):
        ev.normalize_sequence_offsets([0, 0, 5], 2, 5)
    print("  PASS: test_normalize_sequence_offsets_supported_forms")


def test_correction_audit_basic():
    h, t, c, g = (ev.Q8_ORDER.index(x) for x in ("H", "T", "C", "G"))
    truth = np.array([h] * 10)
    baseline = np.array([h, h, h, t, t, h, h, c, g, g])
    auditnet = np.array([h, h, h, h, h, t, t, g, g, g])
    result = ev.correction_audit(baseline, auditnet, truth)
    assert result["total_changed"] == 5
    assert result["beneficial"] == 2
    assert result["harmful"] == 2
    assert result["unresolved"] == 1
    assert result["net_corrections"] == 0
    assert result["invariants_verified"] is True
    print("  PASS: test_correction_audit_basic")


def test_correction_audit_random_invariants():
    rng = np.random.default_rng(42)
    truth = rng.integers(0, 8, 10_000)
    baseline = rng.integers(0, 8, 10_000)
    auditnet = rng.integers(0, 8, 10_000)
    result = ev.correction_audit(baseline, auditnet, truth)
    assert result["total_changed"] == result["beneficial"] + result["harmful"] + result["unresolved"]
    assert result["net_corrections"] == result["beneficial"] - result["harmful"]
    print("  PASS: test_correction_audit_random_invariants")


def test_correction_audit_all_same():
    truth = np.random.default_rng(7).integers(0, 8, 100)
    result = ev.correction_audit(truth.copy(), truth.copy(), truth)
    assert result["total_changed"] == 0
    assert result["beneficial"] == 0
    assert result["harmful"] == 0
    assert result["unresolved"] == 0
    assert result["net_corrections"] == 0
    print("  PASS: test_correction_audit_all_same")


def test_correction_audit_rejects_broadcastable_shapes():
    with pytest.raises(ev.EvaluationError, match="one-dimensional"):
        ev.correction_audit(np.array([0, 1]), np.array([[0], [1]]), np.array([0, 1]))
    with pytest.raises(ev.EvaluationError, match="equal one-dimensional shapes"):
        ev.correction_audit(np.array([0, 1]), np.array([0]), np.array([0, 1]))
    print("  PASS: test_correction_audit_rejects_broadcastable_shapes")


def test_truth_alignment_requires_uids_and_offsets():
    index = _index()
    boundaries = [0, 2, 4]
    absent = ev.verify_truth_alignment({}, index, boundaries)
    assert absent["verified"] is False
    assert absent["requires_team_confirmation"] is True

    matched = ev.verify_truth_alignment(
        {"uids": np.array(["protein-a", "protein-b"]), "offsets": np.array([0, 2, 4])},
        index,
        boundaries,
        n_observations=4,
    )
    assert matched["verified"] is True
    assert matched["requires_team_confirmation"] is False

    with pytest.raises(ev.EvaluationError, match="uids"):
        ev.verify_truth_alignment(
            {"uids": np.array(["protein-b", "protein-a"]), "offsets": np.array([0, 2, 4])},
            index,
            boundaries,
            n_observations=4,
        )
    print("  PASS: test_truth_alignment_requires_uids_and_offsets")


def test_atomic_output_serialization_failure_preserves_existing_file():
    with tempfile.TemporaryDirectory() as temp_dir:
        out_dir = Path(temp_dir)
        existing = out_dir / "evaluation_summary.json"
        existing.write_text('{"old": true}\n', encoding="utf-8")
        with pytest.raises(TypeError):
            ev.write_outputs_atomically(
                out_dir,
                {
                    "evaluation_summary.json": ("json", {"not_serializable": object()}),
                    "metrics.csv": ("csv", {"baseline": {"per_class": {}}}),
                },
            )
        assert existing.read_text(encoding="utf-8") == '{"old": true}\n'
        assert not (out_dir / "metrics.csv").exists()
    print("  PASS: test_atomic_output_serialization_failure_preserves_existing_file")



def test_atomic_output_commit_failure_rolls_back_existing_files():
    """A mid-commit os.replace failure restores the complete previous output set."""
    with tempfile.TemporaryDirectory() as temp_dir:
        out_dir = Path(temp_dir)
        old_json = out_dir / "evaluation_summary.json"
        old_csv = out_dir / "metrics.csv"
        old_json.write_text('{"old": "json"}\n', encoding="utf-8")
        old_csv.write_text("old,csv\n1,2\n", encoding="utf-8")

        original_replace = ev.os.replace
        call_count = 0

        def fail_once_on_second_publish(source, destination):
            nonlocal call_count
            call_count += 1


            if call_count == 4:
                raise OSError("synthetic replacement failure")
            return original_replace(source, destination)

        ev.os.replace = fail_once_on_second_publish
        try:
            with pytest.raises(OSError, match="synthetic replacement failure"):
                ev.write_outputs_atomically(
                    out_dir,
                    {
                        "evaluation_summary.json": ("json", {"new": "json"}),
                        "metrics.csv": ("csv", {
                            "baseline": {"q8_accuracy": 1.0, "per_class": {}}
                        }),
                    },
                )
        finally:
            ev.os.replace = original_replace

        assert old_json.read_text(encoding="utf-8") == '{"old": "json"}\n'
        assert old_csv.read_text(encoding="utf-8") == "old,csv\n1,2\n"
        assert not list(out_dir.glob("*.tmp"))
        assert not list(out_dir.glob("*.backup"))
    print("  PASS: test_atomic_output_commit_failure_rolls_back_existing_files")


def test_atomic_output_backup_move_failure_preserves_existing_file():
    """A failure moving an old file to backup must not replace it with an empty file."""
    with tempfile.TemporaryDirectory() as temp_dir:
        out_dir = Path(temp_dir)
        existing = out_dir / "evaluation_summary.json"
        original_content = '{"previous": "important"}\n'
        existing.write_text(original_content, encoding="utf-8")

        original_replace = ev.os.replace

        def fail_initial_backup_move(source, destination):
            if Path(source) == existing:
                raise OSError("synthetic initial backup move failure")
            return original_replace(source, destination)

        ev.os.replace = fail_initial_backup_move
        try:
            with pytest.raises(OSError, match="synthetic initial backup move failure"):
                ev.write_outputs_atomically(
                    out_dir,
                    {"evaluation_summary.json": ("json", {"new": "generation"})},
                )
        finally:
            ev.os.replace = original_replace

        assert existing.read_text(encoding="utf-8") == original_content
        backup_dirs = list(out_dir.glob(".evaluation-backups-*"))
        assert backup_dirs == []
        assert not list(out_dir.glob("*.tmp"))
    print("  PASS: test_atomic_output_backup_move_failure_preserves_existing_file")


def test_atomic_output_restore_failure_preserves_recovery_backup():
    """If restore fails, the original report remains in a recoverable backup."""
    with tempfile.TemporaryDirectory() as temp_dir:
        out_dir = Path(temp_dir)
        existing = out_dir / "evaluation_summary.json"
        original_content = '{"previous": "important"}\n'
        existing.write_text(original_content, encoding="utf-8")

        original_replace = ev.os.replace
        call_count = 0

        def fail_publish_and_restore(source, destination):
            nonlocal call_count
            call_count += 1
            source_path = Path(source)
            destination_path = Path(destination)



            if call_count == 2:
                raise OSError("synthetic publish failure")
            if call_count == 3:
                raise OSError("synthetic restore failure")
            return original_replace(source_path, destination_path)

        ev.os.replace = fail_publish_and_restore
        try:
            with pytest.raises(RuntimeError) as error:
                ev.write_outputs_atomically(
                    out_dir,
                    {"evaluation_summary.json": ("json", {"new": "generation"})},
                )
        finally:
            ev.os.replace = original_replace

        message = str(error.value)
        assert "synthetic publish failure" in message
        assert "synthetic restore failure" in message
        assert "Original file is preserved at:" in message

        backup_dirs = list(out_dir.glob(".evaluation-backups-*"))
        assert len(backup_dirs) == 1
        backup_files = list(backup_dirs[0].iterdir())
        assert len(backup_files) == 1
        assert backup_files[0].read_text(encoding="utf-8") == original_content
        assert not existing.exists()
        assert not list(out_dir.glob("*.tmp"))
    print("  PASS: test_atomic_output_restore_failure_preserves_recovery_backup")


def test_atomic_output_success_writes_json_and_csv():
    metrics = {
        "baseline": {
            "q8_accuracy": 0.75,
            "per_class": {"G": {"precision": 1.0, "recall": 0.5, "f1": 0.6667}},
        }
    }
    with tempfile.TemporaryDirectory() as temp_dir:
        out_dir = Path(temp_dir)
        ev.write_outputs_atomically(
            out_dir,
            {
                "metrics.csv": ("csv", metrics),
                "evaluation_summary.json": ("json", {"ok": True}),
            },
        )
        parsed = json.loads((out_dir / "evaluation_summary.json").read_text(encoding="utf-8"))
        assert parsed == {"ok": True}
        csv_text = (out_dir / "metrics.csv").read_text(encoding="utf-8")
        assert "0.75" in csv_text
        assert "model" in csv_text.splitlines()[0]
    print("  PASS: test_atomic_output_success_writes_json_and_csv")



def test_main_end_to_end_synthetic_project():
    """CLI pipeline creates all five files with verified synthetic metadata."""
    with tempfile.TemporaryDirectory() as temp_dir:
        base = Path(temp_dir)
        original_total = ev.EXPECTED_TOTAL
        original_scored = ev.EXPECTED_SCORED
        original_models = ev.MODELS
        original_index_files = ev.INDEX_FILES
        ev.EXPECTED_TOTAL = 4
        ev.EXPECTED_SCORED = 4
        ev.MODELS = {
            "baseline": "role3/baseline_cb513.npy",
            "class_weighted": "role4/class_weighted_cb513.npy",
            "auditnet": "role5/auditnet_cb513.npy",
        }
        ev.INDEX_FILES = {
            "baseline": "role3/baseline_cb513.index.json",
            "class_weighted": "role4/class_weighted_cb513.index.json",
            "auditnet": "role5/auditnet_cb513.index.json",
        }

        labels = np.array([0, 1, 2, 0], dtype=np.int64)
        mask = np.ones(4, dtype=np.uint8)
        data_dir = base / "data" / "processed"
        data_dir.mkdir(parents=True)
        np.savez(
            data_dir / "cb513.npz",
            labels=labels,
            mask=mask,
            uids=np.array(["protein-a", "protein-b"]),
            offsets=np.array([0, 2, 4]),
        )

        scores = np.zeros((4, 8), dtype=np.float32)
        scores[np.arange(4), labels] = 1.0
        for model_name, rel_path in ev.MODELS.items():
            model_dir = base / Path(rel_path).parent
            model_dir.mkdir(parents=True, exist_ok=True)
            np.save(base / rel_path, scores)
            index = _index(shape=(4, 8))
            (base / ev.INDEX_FILES[model_name]).write_text(
                json.dumps(index), encoding="utf-8"
            )

        exit_code = ev.main(["--base", str(base)])
        assert exit_code == 0
        output_dir = base / "evaluation_results"
        expected_files = {
            "metrics.csv",
            "confusion_matrices.json",
            "boundary_audit.json",
            "correction_audit.json",
            "evaluation_summary.json",
        }
        assert {path.name for path in output_dir.iterdir()} == expected_files
        summary = json.loads((output_dir / "evaluation_summary.json").read_text(encoding="utf-8"))
        assert summary["truth_row_alignment"]["verified"] is True
        assert summary["n_scored"] == 4
        assert summary["boundary_primary_method_id"] == "secnet_g_stretch_abutting_h_stretch"
        boundary_payload = json.loads((output_dir / "boundary_audit.json").read_text(encoding="utf-8"))
        assert "primary_secnet_style_g_stretch" in boundary_payload["baseline"]
        assert "sensitivity_direct_contact_g_residues" in boundary_payload["baseline"]
        print("  PASS: test_main_end_to_end_synthetic_project")
        ev.EXPECTED_TOTAL = original_total
        ev.EXPECTED_SCORED = original_scored
        ev.MODELS = original_models
        ev.INDEX_FILES = original_index_files

def run_all():
    tests = [
        value for name, value in sorted(globals().items())
        if name.startswith("test_") and callable(value)
    ]
    print(f"Running {len(tests)} synthetic tests...\n")
    for test in tests:
        test()
    print(f"\n{'=' * 48}")
    print(f"All {len(tests)} synthetic tests PASSED.")
    print("=" * 48)


if __name__ == "__main__":
    run_all()
