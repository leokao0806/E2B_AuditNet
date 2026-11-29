"""Role 4: train the Role 3 baseline with class-weighted cross-entropy.

For each weighting strength beta (w_c proportional to f_c ** -beta), train the
Role 3 final-model setup (same BiLSTM, all five CV folds, same seed, optimizer
and early stopping) with the class-weighted loss, export validation
probabilities and score them. Validation alone picks beta: the highest G F1
whose Q8 is at most --max-q8-drop points below the unweighted Role 3 baseline.
The choice is written to disk before CB513 is loaded; then only the selected
model predicts CB513.

Outputs (gitignored):
  checkpoints/role4/class_weighted_beta{b}.pt        one model per beta
  outputs/role4/sweep/beta{b}_val.npy (+ .index.json) validation probabilities per beta
  outputs/role4/selection.json                        frozen validation choice
  outputs/role4/class_weighted_val.npy / _cb513.npy   selected model (+ .index.json)
  outputs/role4/class_weighted_summary.json, results.md, sweep_validation.png
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from e2b.baseline import (  # noqa: E402
    BaselineConfig,
    BaselineModel,
    PredictionStore,
    PredictionWriter,
    checkpoint_payload,
    dataset_entries,
    export_predictions,
    run_epoch,
    save_checkpoint,
)
from e2b.class_weighted import (  # noqa: E402
    class_counts,
    class_weights,
    detailed_metrics,
    score_store,
    select_setting,
)
from e2b.constants import Q8_ORDER  # noqa: E402
from e2b.dataset import DEFAULT_MODEL, ProteinDataset, make_loader  # noqa: E402
from e2b.splits import load_splits  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ARCHITECTURE = "frozen_esm2_1layer_bilstm_q8"


def beta_tag(beta: float) -> str:
    return f"beta{beta:.2f}"


def fit(model, train_loader, val_loader, weights, args, device, log):
    """Role 3's fit loop with the weighted loss for training and early stopping."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    best_loss, best_state, best_epoch, best_validation = float("inf"), None, 0, None
    stale, history = 0, []
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        train = run_epoch(model, train_loader, device, optimizer, scaler, class_weights=weights)
        with torch.no_grad():
            validation = run_epoch(model, val_loader, device, class_weights=weights)
        seconds = round(time.perf_counter() - start, 1)
        history.append({"epoch": epoch, "seconds": seconds, "train": train, "validation": validation})
        log(f"  epoch {epoch:02d} train wloss={train['loss']:.4f} val wloss={validation['loss']:.4f} "
            f"val Q8={validation['Q8']:.2f} G recall={validation['G_recall']:.2f} "
            f"G->H={validation['G_predicted_as_H']:.2f} ({seconds:.0f}s)")
        if validation["loss"] < best_loss - 1e-4:
            best_loss, best_epoch, best_validation = validation["loss"], epoch, validation
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    model.load_state_dict(best_state)
    return best_epoch, best_validation, history


def load_or_fit(beta, weights, train_loader, val_loader, args, device, config, split_sha256,
                training_settings, log):
    path = args.checkpoint_dir / f"class_weighted_{beta_tag(beta)}.pt"
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    model = BaselineModel(config).to(device)
    expected = {"architecture": ARCHITECTURE, "config": vars(config), "seed": args.seed,
                "split_sha256": split_sha256, "esm_model": args.model,
                "training": training_settings, "beta": beta}
    if path.exists() and not args.force:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        for key, value in expected.items():
            if payload.get(key) != value:
                raise ValueError(f"{path} has a different {key}; use --force to retrain")
        model.load_state_dict(payload["model_state"])
        log(f"reused {path.name} (best epoch {payload['epoch']})")
        return model, path, payload
    log(f"training beta={beta:.2f}: weights "
        + " ".join(f"{c}={w:.2f}" for c, w in zip(Q8_ORDER, weights.tolist())))
    epoch, validation, history = fit(model, train_loader, val_loader,
                                     torch.tensor(weights, dtype=torch.float32), args, device, log)
    payload = checkpoint_payload(model, fold_id="final", seed=args.seed, epoch=epoch,
                                 validation=validation, split_sha256=split_sha256, esm_model=args.model)
    payload.update(training=training_settings, beta=beta,
                   class_weights=[float(w) for w in weights], history=history)
    save_checkpoint(payload, path)
    log(f"saved {path.name} (best epoch {epoch})")
    return model, path, payload


def write_predictions(model, loader, dataset, path, meta, device):
    writer = PredictionWriter(path, dataset_entries(dataset), meta)
    export_predictions(model, loader, writer, device)
    writer.finish()
    return detailed_metrics(score_store(PredictionStore(path), dataset.records))


def reference_metrics(path: Path, records):
    if not path.exists():
        return None
    return detailed_metrics(score_store(PredictionStore(path), records))


def plot_sweep(rows, reference, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    pts = ([(0.0, reference["Q8"], reference["G_F1"])] if reference else []) + \
          [(r["beta"], r["Q8"], r["G_F1"]) for r in rows]
    ax.plot([p[1] for p in pts], [p[2] for p in pts], "o-", color="#2a6f97")
    for beta, q8, gf1 in pts:
        ax.annotate(f"β={beta:g}", (q8, gf1), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.set_xlabel("Validation Q8 (%)")
    ax.set_ylabel("Validation G F1 (%)")
    ax.set_title("Class weighting sweep (β = 0 is the Role 3 baseline)", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def results_markdown(summary) -> str:
    def row(name, m):
        return (f"| {name} | {m['Q8']:.2f} | {m['Q3']:.2f} | {m['macro_F1']:.2f} | {m['G_precision']:.2f} | "
                f"{m['G_recall']:.2f} | {m['G_F1']:.2f} | {m['H_F1']:.2f} | {m['G_predicted_as_H']:.2f} |")
    head = ("| Model | Q8 | Q3 | Macro F1 | G precision | G recall | G F1 | H F1 | G→H |\n"
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    lines = ["# Role 4 class-weighted baseline results", "",
             "All values are percentages over residues where `valid_mask` is true.", "",
             "## Validation (−1) sweep", "", head]
    if summary["reference"]["validation"]:
        lines.append(row("Role 3 baseline (β = 0)", summary["reference"]["validation"]))
    for r in summary["sweep"]:
        lines.append(row(f"β = {r['beta']:g} (epoch {r['best_epoch']})", r["validation"]))
    sel = summary["selection"]
    lines += ["", f"Selected: **β = {sel['beta']:g}** ({sel['rule']}; constraint met: {sel['constraint_met']}).",
              "", "## CB513 (−2), selected setting", "", head]
    if summary["reference"]["cb513"]:
        lines.append(row("Role 3 baseline", summary["reference"]["cb513"]))
    lines.append(row(f"Class-weighted (β = {sel['beta']:g})", summary["cb513"]))
    lines += ["", "Class weights (Q8 order " + Q8_ORDER + "):", ""]
    for r in summary["sweep"]:
        lines.append(f"- β = {r['beta']:g}: " + ", ".join(
            f"{c} {w:.2f}" for c, w in zip(Q8_ORDER, r["class_weights"])))
    return "\n".join(lines) + "\n"


def args_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--betas", type=float, nargs="+", default=[0.25, 0.5, 1.0],
                   help="weighting strengths to compare (0 = unweighted, 1 = inverse frequency)")
    p.add_argument("--max-q8-drop", type=float, default=1.0,
                   help="largest allowed validation Q8 loss vs. the Role 3 baseline (points)")
    p.add_argument("--reference-dir", type=Path, default=ROOT / "outputs",
                   help="folder with Role 3's baseline_val.npy / baseline_cb513.npy")
    p.add_argument("--reference-val-q8", type=float, default=None,
                   help="Role 3 validation Q8 if baseline_val.npy is not available")
    p.add_argument("--splits-path", type=Path, default=ROOT / "splits/splits.json")
    p.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed")
    p.add_argument("--emb-dir", type=Path, default=ROOT / "data/embeddings")
    p.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints/role4")
    p.add_argument("--output-dir", type=Path, default=ROOT / "outputs/role4")
    p.add_argument("--model", default=DEFAULT_MODEL)
    # Role 3 defaults; keep them unless Role 3's run used different values.
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--predict-batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=2026 + 1000,
                   help="same seed as Role 3's final model (2026 + 1000)")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--force", action="store_true", help="retrain and overwrite completed checkpoints")
    args = p.parse_args()
    if not args.betas or any(b <= 0 for b in args.betas) or len(set(args.betas)) != len(args.betas):
        p.error("--betas must be distinct positive values (beta = 0 is Role 3's baseline)")
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1 or args.predict_batch_size < 1:
        p.error("epochs, patience, and batch sizes must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is not available")
    args.betas = sorted(args.betas)
    return args


def main():
    args = args_parser()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "sweep").mkdir(exist_ok=True)
    log_file = (args.output_dir / "train_log.txt").open("a", encoding="utf-8")

    def log(message):
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    log(f"=== Role 4 run {time.strftime('%Y-%m-%d %H:%M:%S')} on {device}; betas {args.betas}")
    split_sha256 = hashlib.sha256(args.splits_path.read_bytes()).hexdigest()
    splits = load_splits(args.splits_path)
    k_folds = int(splits["params"]["k_folds"])
    data_args = dict(splits_path=args.splits_path, processed_dir=args.processed_dir,
                     emb_dir=args.emb_dir, model=args.model)

    train_ds = ProteinDataset(range(k_folds), **data_args)
    val_ds = ProteinDataset([-1], **data_args)
    counts = class_counts(train_ds.records)
    log("training class counts: " + " ".join(f"{c}={n}" for c, n in zip(Q8_ORDER, counts.tolist())))
    config = BaselineConfig(input_dim=train_ds.dim, hidden_dim=args.hidden_dim, dropout=args.dropout)
    training_settings = dict(epochs=args.epochs, patience=args.patience, lr=args.lr,
                             weight_decay=args.weight_decay, batch_size=args.batch_size)
    val_loader = make_loader([-1], args.predict_batch_size, dataset=val_ds, num_workers=args.num_workers)

    # Unweighted reference on validation (Role 3's final model).
    ref_val = reference_metrics(args.reference_dir / "baseline_val.npy", val_ds.records)
    if ref_val is not None:
        reference_q8 = ref_val["Q8"]
        log(f"Role 3 validation reference: Q8={ref_val['Q8']:.2f} G F1={ref_val['G_F1']:.2f}")
    elif args.reference_val_q8 is not None:
        reference_q8 = args.reference_val_q8
        log(f"Role 3 baseline_val.npy not found; using --reference-val-q8 {reference_q8}")
    else:
        raise SystemExit(f"Need {args.reference_dir / 'baseline_val.npy'} (Role 3) or --reference-val-q8")

    common_meta = {"architecture": ARCHITECTURE, "loss": "class_weighted_cross_entropy",
                   "esm_model": args.model, "split_sha256": split_sha256, "model_config": vars(config),
                   "training": training_settings, "seed": args.seed}
    sweep, models = [], {}
    for beta in args.betas:
        weights = class_weights(counts, beta)
        train_loader = make_loader(range(k_folds), args.batch_size, shuffle=True, dataset=train_ds,
                                   num_workers=args.num_workers, seed=args.seed)
        model, checkpoint, payload = load_or_fit(beta, weights, train_loader, val_loader, args, device,
                                                 config, split_sha256, training_settings, log)
        val_path = args.output_dir / "sweep" / f"{beta_tag(beta)}_val.npy"
        val_metrics = write_predictions(model, val_loader, val_ds, val_path,
                                        {**common_meta, "kind": "validation", "beta": beta,
                                         "class_weights": weights.tolist(), "checkpoint": checkpoint.name},
                                        device)
        log(f"beta={beta:.2f} validation: Q8={val_metrics['Q8']:.2f} G F1={val_metrics['G_F1']:.2f} "
            f"G recall={val_metrics['G_recall']:.2f} G precision={val_metrics['G_precision']:.2f}")
        sweep.append({"beta": beta, "class_weights": weights.tolist(), "checkpoint": checkpoint.name,
                      "best_epoch": payload["epoch"], "validation": val_metrics,
                      "history": payload.get("history")})
        models[beta] = (model.cpu(), checkpoint)
        del train_loader
        if device.type == "cuda":
            torch.cuda.empty_cache()

    selection = select_setting([{"beta": r["beta"], **r["validation"]} for r in sweep],
                               reference_q8, args.max_q8_drop)
    selection["frozen_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (args.output_dir / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    log(f"selected beta={selection['beta']:.2f} on validation (constraint met: {selection['constraint_met']})")

    # CB513 is loaded only now, after the selection is on disk.
    beta = selection["beta"]
    model, checkpoint = models[beta]
    model.to(device)
    weights = class_weights(counts, beta).tolist()
    final_meta = {**common_meta, "beta": beta, "class_weights": weights, "checkpoint": checkpoint.name}
    sel_val = args.output_dir / "sweep" / f"{beta_tag(beta)}_val.npy"
    shutil.copyfile(sel_val, args.output_dir / "class_weighted_val.npy")
    index = json.loads(sel_val.with_suffix(".index.json").read_text(encoding="utf-8"))
    index["probabilities"] = "class_weighted_val.npy"
    (args.output_dir / "class_weighted_val.index.json").write_text(json.dumps(index, indent=2) + "\n",
                                                                   encoding="utf-8")
    cb_ds = ProteinDataset([-2], **data_args)
    cb_loader = make_loader([-2], args.predict_batch_size, dataset=cb_ds, num_workers=args.num_workers)
    cb_metrics = write_predictions(model, cb_loader, cb_ds, args.output_dir / "class_weighted_cb513.npy",
                                   {**final_meta, "kind": "cb513"}, device)
    ref_cb = reference_metrics(args.reference_dir / "baseline_cb513.npy", cb_ds.records)
    log(f"CB513 class-weighted: Q8={cb_metrics['Q8']:.2f} G F1={cb_metrics['G_F1']:.2f}"
        + (f" | Role 3: Q8={ref_cb['Q8']:.2f} G F1={ref_cb['G_F1']:.2f}" if ref_cb else ""))

    summary = {**common_meta, "class_counts_folds_0_4": dict(zip(Q8_ORDER, counts.tolist())),
               "weighting": "w_c = f_c**-beta, rescaled so sum_c f_c*w_c = 1 (f_c from folds 0-4)",
               "early_stopping": "class-weighted validation loss, patience as in training settings",
               "reference": {"validation": ref_val, "cb513": ref_cb},
               "sweep": [{k: v for k, v in r.items() if k != "history"} for r in sweep],
               "selection": selection, "cb513": cb_metrics,
               "prediction_files": ["class_weighted_val.npy", "class_weighted_cb513.npy"]}
    (args.output_dir / "class_weighted_summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                                                 encoding="utf-8")
    (args.output_dir / "training_history.json").write_text(
        json.dumps({beta_tag(r["beta"]): r["history"] for r in sweep}, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "results.md").write_text(results_markdown(summary), encoding="utf-8")
    plot_sweep([{"beta": r["beta"], **r["validation"]} for r in sweep], ref_val,
               args.output_dir / "sweep_validation.png")
    log(f"wrote {args.output_dir}")
    log_file.close()


if __name__ == "__main__":
    main()
