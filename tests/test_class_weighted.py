import numpy as np
import pytest
import torch
import torch.nn.functional as F

from e2b.baseline import BaselineConfig, BaselineModel, masked_loss, run_epoch
from e2b.class_weighted import class_counts, class_weights, detailed_metrics, select_setting
from e2b.dataset import MockProteinDataset, make_loader

COUNTS = np.array([86405, 773672, 12304, 22979, 488533, 182658, 245457, 439596])


def test_weights_have_unit_mean_and_follow_rarity():
    freq = COUNTS / COUNTS.sum()
    assert np.allclose(class_weights(COUNTS, 0.0), 1.0)
    for beta in (0.25, 0.5, 1.0):
        w = class_weights(COUNTS, beta)
        assert np.isclose((w * freq).sum(), 1.0)
        order = np.argsort(COUNTS)
        assert np.all(np.diff(w[order]) < 0)  # rarer class -> larger weight
    w = class_weights(COUNTS, 1.0)
    assert np.isclose(w[0] / w[1], COUNTS[1] / COUNTS[0])  # inverse frequency at beta = 1
    with pytest.raises(ValueError):
        class_weights(np.r_[COUNTS[:7], 0], 0.5)


def test_weighted_loss_matches_manual_and_ignores_masked():
    logits = torch.randn(1, 5, 8, requires_grad=True)
    target = torch.tensor([[0, -100, 1, 7, -100]])
    w = torch.tensor(class_weights(COUNTS, 0.5), dtype=torch.float32)
    keep = [0, 2, 3]
    per = F.cross_entropy(logits[0, keep], target[0, keep], reduction="none")
    expected = (w[target[0, keep]] * per).sum() / w[target[0, keep]].sum()
    loss = masked_loss(logits, target, w)
    assert torch.allclose(loss, expected, atol=1e-6)
    loss.backward()
    assert torch.count_nonzero(logits.grad[0, [1, 4]]) == 0
    assert torch.allclose(masked_loss(logits, target, None), masked_loss(logits, target))


def test_run_epoch_reports_exact_weighted_mean():
    torch.manual_seed(3)
    ds = MockProteinDataset(n=7, dim=10, min_len=4, max_len=12, seed=5)
    loader = make_loader([0], batch_size=3, dataset=ds, bucket_by_length=False)
    model = BaselineModel(BaselineConfig(input_dim=10, hidden_dim=4, dropout=0)).eval()
    w = torch.tensor(class_weights(COUNTS, 1.0), dtype=torch.float32)
    num, den = 0.0, 0.0
    with torch.no_grad():
        for batch in loader:
            logits = model(batch["esm_emb"], batch["pad_mask"])
            valid = batch["valid_mask"]
            y = batch["q8_label"][valid]
            per = F.cross_entropy(logits[valid], y, reduction="none")
            num += float((w[y] * per).sum())
            den += float(w[y].sum())
        weighted = run_epoch(model, loader, torch.device("cpu"), class_weights=w)
        plain = run_epoch(model, loader, torch.device("cpu"))
    assert weighted["loss"] == pytest.approx(num / den, abs=1e-5)
    assert weighted["Q8"] == plain["Q8"]  # weights change the loss, not the scoring


def test_class_counts_uses_valid_residues():
    ds = MockProteinDataset(n=4, dim=4, seed=2)

    class R:
        def __init__(self, item):
            self.uid = item["uid"]
            self.q8_label = item["q8_label"].numpy()
            self.valid_mask = item["valid_mask"].numpy()

    records = [R(ds[i]) for i in range(len(ds))]
    counts = class_counts(records)
    assert counts.sum() == sum(int(r.valid_mask.sum()) for r in records)


def test_detailed_metrics_on_known_confusion():
    c = np.zeros((8, 8), dtype=int)
    c[0, 0], c[0, 1] = 6, 4      # G: 6 right, 4 called H
    c[1, 1], c[1, 0] = 18, 2     # H: 18 right, 2 called G
    c[4, 4] = 10
    m = detailed_metrics(c)
    assert m["Q8"] == pytest.approx(100 * 34 / 40)
    assert m["Q3"] == 100.0       # G and H are both helix
    assert m["G_recall"] == 60.0 and m["G_precision"] == 75.0
    assert m["G_F1"] == pytest.approx(round(100 * 2 * 0.75 * 0.6 / 1.35, 2))
    assert m["G_predicted_as_H"] == 40.0 and m["H_predicted_as_G"] == 10.0


def test_selection_rule():
    cands = [{"beta": 0.25, "Q8": 77.5, "G_F1": 50.0},
             {"beta": 0.5, "Q8": 77.0, "G_F1": 53.0},
             {"beta": 1.0, "Q8": 75.0, "G_F1": 56.0}]
    sel = select_setting(cands, reference_q8=77.6, max_q8_drop=1.0)
    assert sel["beta"] == 0.5 and sel["constraint_met"] and sel["eligible_betas"] == [0.25, 0.5]
    tie = select_setting([{"beta": 0.25, "Q8": 77.5, "G_F1": 53.0}] + cands[1:], 77.6, 1.0)
    assert tie["beta"] == 0.25
    none = select_setting(cands, reference_q8=80.0, max_q8_drop=1.0)
    assert none["beta"] == 0.25 and not none["constraint_met"]
