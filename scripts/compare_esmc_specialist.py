"""Compare frozen ESM-2 and ESM-C features for the H/G specialist."""

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e2b.baseline import PredictionStore, save_checkpoint
from e2b.dataset import ROOT, DEFAULT_MODEL
from e2b.esm_embed import assign_positions, plan_windows
from e2b.netsurfp import load_records
from e2b.specialist import HGSpecialist, audit, candidate_positions, confusion, override_mask, predict_g, select_rule
from scripts.train_specialist import write_json

MODEL = "biohub/ESMC-600M"
REVISION = "45ba85f9664ac065e37fe130fae1ecf43ba92b01"
DEFAULT_OUTPUT = ROOT / "outputs/role5_experiments/esmc600m_20261209"


def candidate_data(kind):
    """Keep the original OOF/validation protocol and stable protein/residue order."""
    manifest = ROOT / "splits/splits.json"
    split = {x["uid"]: x for x in json.loads(manifest.read_text())["proteins"]}
    store = PredictionStore(ROOT / f"outputs/baseline_{kind}.npy")
    expected_kind = {"oof": "out_of_fold", "val": "validation", "cb513": "cb513"}[kind]
    expected_folds = {"oof": set(range(5)), "val": {-1}, "cb513": {-2}}[kind]
    expected_uids = {u for u, r in split.items() if r["fold_id"] in expected_folds}
    if (store.metadata["kind"] != expected_kind
            or store.metadata["esm_model"] != DEFAULT_MODEL
            or store.metadata["split_sha256"] != hashlib.sha256(manifest.read_bytes()).hexdigest()
            or set(store.uids) != expected_uids):
        raise ValueError("Prediction source or split does not match the original experiment")
    source = "cb513" if kind == "cb513" else "train"
    raw = json.loads((ROOT / f"data/embeddings/{source}.{DEFAULT_MODEL}.L33.index.json").read_text())
    offsets = dict(zip(raw["uids"], raw["offsets"]))
    items, windows, truth, base, gaps, groups, positions = [], [], [], [], [], [], []
    matrices = {}
    for record in load_records(ROOT / f"data/processed/{source}.npz"):
        if record.uid not in store.row:
            continue
        p = store.get(record.uid)
        if (len(p) != record.length or store.fold_ids[store.row[record.uid]] != split[record.uid]["fold_id"]
                or not np.isfinite(p).all() or not np.allclose(p.sum(1), 1, atol=1e-4)):
            raise ValueError(f"Invalid baseline probabilities for {record.uid}")
        valid = record.valid_mask
        group = split[record.uid]["group"] if kind != "cb513" else record.pdb_id
        matrices.setdefault(group, np.zeros((8, 8), dtype=np.int64))
        matrices[group] += confusion(record.q8_label[valid], p.argmax(1)[valid])
        pos = candidate_positions(p)
        keep = valid[pos]
        if kind == "oof":
            keep &= np.isin(record.q8_label[pos], [0, 1])
        pos = pos[keep]
        if not len(pos):
            continue
        padded = np.pad(p, ((2, 2), (0, 0)))
        windows.append(padded[pos[:, None] + np.arange(5)].reshape(len(pos), 40))
        truth.append(record.q8_label[pos])
        base.append(p[pos].argmax(1))
        gaps.append(np.abs(p[pos, 0] - p[pos, 1]))
        groups.append(np.full(len(pos), group))
        positions.append(pos + store.offsets[store.row[record.uid]])
        items.append((record, pos, offsets[record.uid] + pos))
    data = SimpleNamespace(
        store=store, items=items, window=np.concatenate(windows), truth=np.concatenate(truth),
        base_labels=np.concatenate(base), gaps=np.concatenate(gaps), group=np.concatenate(groups),
        positions=np.concatenate(positions), matrices=matrices,
        baseline_confusion=sum(matrices.values()),
        raw_rows=np.concatenate([x[2] for x in items]),
    )
    return data


def cache_indices(data, cache_ids):
    ix = np.searchsorted(cache_ids, data.raw_rows)
    if np.any(ix >= len(cache_ids)) or not np.array_equal(cache_ids[ix], data.raw_rows):
        raise ValueError("Embedding cache is missing required residues")
    return ix


def prepare_control_cache(train, val, destination, source_dir=ROOT / "data/embeddings"):
    """Gather candidate ESM-2 features from the standard shared embedding cache."""
    needed = np.sort(np.concatenate((train.raw_rows, val.raw_rows)))
    if len(np.unique(needed)) != len(needed):
        raise ValueError("Training and validation candidate rows overlap")
    destination.mkdir(parents=True, exist_ok=True)
    index_path = destination / "index.npy"
    values_path = destination / "rows.f16.npy"
    if index_path.exists() and values_path.exists():
        ids = np.load(index_path, mmap_mode="r")
        values = np.load(values_path, mmap_mode="r")
        if not np.array_equal(ids, needed) or values.shape != (len(needed), 1280):
            raise ValueError("Existing ESM-2 candidate cache belongs to different inputs")
        if values.dtype != np.float16 or not np.isfinite(values).all():
            raise ValueError("Invalid ESM-2 candidate cache values")
        return destination
    stem = f"train.{DEFAULT_MODEL}.L33"
    source = source_dir / (stem + ".f16.npy")
    if not source.exists():
        raise FileNotFoundError(
            f"Place Leo's complete {source.name} in {source_dir}, "
            "or pass --esm2-cache pointing to a prepared candidate cache")
    metadata = json.loads((source_dir / (stem + ".index.json")).read_text())
    array = np.load(source, mmap_mode="r")
    if (array.shape != (metadata["offsets"][-1], 1280) or array.dtype != np.float16
            or needed.min() < 0 or needed.max() >= len(array)):
        raise ValueError("ESM-2 source shape or dtype does not match its index")
    temporary = destination / "rows.partial.npy"
    output = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float16, shape=(len(needed), 1280))
    for start in range(0, len(needed), 4096):
        rows = array[needed[start:start + 4096]]
        if not np.isfinite(rows).all():
            raise ValueError("ESM-2 source contains non-finite candidate features")
        output[start:start + len(rows)] = rows
    output.flush()
    del output
    temporary.replace(values_path)
    temporary_index = destination / "index.partial.npy"
    np.save(temporary_index, needed)
    temporary_index.replace(index_path)
    return destination


def extract(args, train, val=None):
    from transformers import AutoModel, AutoTokenizer

    dest = args.output / ("cache" if val is not None else "cache_cb513")
    dest.mkdir(exist_ok=True)
    needed = np.sort(np.concatenate((train.raw_rows, val.raw_rows))) if val is not None else np.sort(train.raw_rows)
    ids = needed
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Embedding candidate rows must be unique")
    metadata = {
        "model": MODEL, "revision": REVISION, "embedding_dim": 1152,
        "window_size": 1022, "overlap": 256, "device": args.device,
        "dtype": "float16", "candidate_index_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
        "split_sha256": hashlib.sha256((ROOT / "splits/splits.json").read_bytes()).hexdigest(),
    }
    meta_path = dest / "metadata.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) != metadata:
        raise ValueError("Existing cache uses different model or extraction settings")
    write_json(meta_path, metadata)
    path = dest / "rows.f16.npy"
    if path.exists():
        cache = np.load(path, mmap_mode="r+")
        if (cache.shape != (len(ids), 1152)
                or not np.array_equal(np.load(dest / "index.npy"), ids)):
            raise ValueError("Existing ESM-C cache shape or index does not match the candidates")
    else:
        cache = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(len(ids), 1152))
        cache[:] = np.nan
        cache.flush()
        np.save(dest / "index.npy", ids)
    jobs = []
    items = train.items + val.items if val is not None else train.items
    for record, pos, rows in items:
        ix = np.searchsorted(ids, rows)
        windows = plan_windows(record.length, 1022, 256)
        selected = assign_positions(record.length, windows)[pos]
        for wi, (start, stop) in enumerate(windows):
            take = selected == wi
            if take.any() and not np.isfinite(cache[ix[take]]).all():
                jobs.append((record.uid, record.seq[start:stop], ix[take], pos[take] - start))
    jobs.sort(key=lambda x: len(x[1]))
    print(f"Need {len(jobs)} sequence windows, {sum(len(j[1]) for j in jobs):,} residues", flush=True)
    if not jobs:
        if not np.isfinite(cache).all():
            raise ValueError("Candidate cache is incomplete")
        if not (dest / "complete.json").exists():
            write_json(dest / "complete.json", {**metadata, "rows": len(ids), "seconds_this_run": 0})
        return
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModel.from_pretrained(
        MODEL, revision=REVISION,
        dtype=torch.float32 if args.device == "cpu" else torch.float16,
        attn_implementation="sdpa"
    ).eval().requires_grad_(False).to(args.device)
    started, done = time.monotonic(), 0
    batches, batch = [], []
    for job in jobs:
        length = len(job[1]) + 2
        if batch and ((len(batch) + 1) * length > args.tokens_per_batch
                      or (len(batch) + 1) * length * length > 2 * 1024**2):
            batches.append(batch)
            batch = []
        batch.append(job)
    if batch:
        batches.append(batch)
    with torch.inference_mode():
        for bi, batch in enumerate(batches):
            tokens = tokenizer([j[1] for j in batch], return_tensors="pt", padding=True)
            if any(int(tokens["attention_mask"][i].sum()) != len(j[1]) + 2 for i, j in enumerate(batch)):
                raise ValueError("Tokenizer does not preserve one token per amino acid")
            tokens = {k: v.to(args.device) for k, v in tokens.items()}
            output = model(**tokens).last_hidden_state
            for i, (_, sequence, rows, pos) in enumerate(batch):
                values = output[i, torch.as_tensor(pos + 1, device=args.device)].float().cpu().numpy()
                if values.shape != (len(rows), 1152) or not np.isfinite(values).all():
                    raise ValueError("Invalid ESM-C representations")
                cache[rows] = values.astype(np.float16)
            cache.flush()
            done += len(batch)
            elapsed = time.monotonic() - started
            if bi % 10 == 0 or bi + 1 == len(batches):
                print(f"Embedding {done}/{len(jobs)} windows, {elapsed:.1f}s, "
                      f"estimated remaining {elapsed / done * (len(jobs) - done):.1f}s", flush=True)
            if args.pilot_batches and bi + 1 >= args.pilot_batches:
                return
    if not np.isfinite(cache).all():
        raise ValueError("Extraction finished with incomplete candidate rows")
    write_json(dest / "complete.json", {**metadata, "rows": len(ids), "seconds_this_run": time.monotonic() - started})


def inputs(data, cache_dir):
    ids = np.load(cache_dir / "index.npy", mmap_mode="r")
    values = np.load(cache_dir / "rows.f16.npy", mmap_mode="r")
    rows = values[cache_indices(data, ids)]
    if not np.isfinite(rows).all():
        raise ValueError("Candidate cache is incomplete")
    return torch.from_numpy(np.column_stack((rows, data.window))).float()


def fit(train, val, seed):
    torch.manual_seed(seed)
    model = HGSpecialist(train.inputs.shape[1] - 40)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    y = torch.tensor(train.truth == 0, dtype=torch.float32)
    known = np.isin(val.truth, [0, 1])
    vx = val.inputs[known]
    vy = torch.tensor(val.truth[known] == 0, dtype=torch.float32)
    history, best_loss, best_epoch, best_state = [], float("inf"), 0, None
    for epoch in range(1, 21):
        model.train()
        for batch in torch.randperm(len(y)).split(512):
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(train.inputs[batch]), y[batch])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = F.binary_cross_entropy_with_logits(model(vx), vy).item()
        if not np.isfinite(val_loss):
            raise ValueError("Non-finite loss")
        history.append(val_loss)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= 4:
            break
    model.load_state_dict(best_state)
    return model, {"best_epoch": best_epoch, "validation_loss": history}


def train_comparison(args, train, val):
    all_results = {}
    control_cache = args.esm2_cache or args.output / "cache_esm2"
    if "esm2" in args.encoders:
        prepare_control_cache(train, val, control_cache)
    for encoder, cache in [("esm2", control_cache), ("esmc600m", args.output / "cache")]:
        if encoder not in args.encoders:
            continue
        train.inputs, val.inputs = inputs(train, cache), inputs(val, cache)
        for seed in args.seeds:
            target = args.output / encoder / str(seed)
            target.mkdir(parents=True, exist_ok=True)
            result_path = target / "results.json"
            if result_path.exists():
                result = json.loads(result_path.read_text())
                if "original_fixed_rule" not in result:
                    checkpoint = torch.load(target / "head.pt", map_location="cpu", weights_only=True)
                    model = HGSpecialist(train.inputs.shape[1] - 40)
                    model.load_state_dict(checkpoint["model_state"])
                    pg = predict_g(model, val.inputs)
                    original_rule = {"enabled": True, "max_gap": 0.35, "g_threshold": 0.5, "h_threshold": 0.7}
                    result["original_fixed_rule"] = audit(
                        val, override_mask(val.base_labels, val.gaps, pg, original_rule))
                    write_json(result_path, result)
            else:
                start = time.monotonic()
                model, history = fit(train, val, seed)
                pg = predict_g(model, val.inputs)
                rule, trials = select_rule(val, pg)
                flip = override_mask(val.base_labels, val.gaps, pg, rule)
                result = {"encoder": encoder, "seed": seed, "training_H": int((train.truth == 1).sum()),
                          "training_G": int((train.truth == 0).sum()), "validation_candidates": len(val.truth),
                          "baseline": audit(val, np.zeros(len(pg), dtype=bool)), "combined": audit(val, flip),
                          "rule": rule, "fit": history, "seconds": time.monotonic() - start}
                original_rule = {"enabled": True, "max_gap": 0.35, "g_threshold": 0.5, "h_threshold": 0.7}
                result["original_fixed_rule"] = audit(
                    val, override_mask(val.base_labels, val.gaps, pg, original_rule))
                save_checkpoint({"model_state": model.state_dict(), "rule": rule, "seed": seed,
                                 "embedding_dim": train.inputs.shape[1] - 40, "encoder": encoder}, target / "head.pt")
                np.savez_compressed(target / "validation_decisions.npz", p_g=pg, flip=flip,
                                    truth=val.truth, group=val.group, positions=val.positions)
                write_json(target / "validation_trials.json", trials)
                write_json(result_path, result)
            all_results[f"{encoder}/{seed}"] = result
            print(encoder, seed, json.dumps(result["combined"]), flush=True)
    if set(args.encoders) == {"esm2", "esmc600m"}:
        for seed in args.seeds:
            a, b = all_results[f"esm2/{seed}"], all_results[f"esmc600m/{seed}"]
            print(f"Seed {seed}: ESM-C minus ESM-2 G F1 = "
                  f"{100 * (b['combined']['G_F1'] - a['combined']['G_F1']):+.4f} pp", flush=True)
        write_json(args.output / "validation_comparison.json", all_results)


def paired_intervals(data, decisions):
    """Paired descriptive intervals, resampling whole PDB chains rather than residues."""
    groups = sorted(data.matrices)
    matrix = np.stack([data.matrices[g] for g in groups])
    row_group = np.searchsorted(groups, data.group)
    true_g = matrix[:, 0].sum(1)
    baseline_tp = matrix[:, 0, 0]
    baseline_pred_g = matrix[:, :, 0].sum(1)
    baseline_correct = matrix.trace(axis1=1, axis2=2)
    totals = matrix.sum((1, 2))
    draws = np.random.default_rng(4821).integers(0, len(groups), size=(10000, len(groups)))
    tp, pred_g, correct = {}, {}, {}
    for encoder, flip in decisions.items():
        new = np.where(flip, 1 - data.base_labels, data.base_labels)
        delta_tp = np.zeros(len(groups), dtype=np.int64)
        delta_pred = np.zeros_like(delta_tp)
        delta_correct = np.zeros_like(delta_tp)
        np.add.at(delta_tp, row_group, ((new == 0) & (data.truth == 0)).astype(int)
                  - ((data.base_labels == 0) & (data.truth == 0)).astype(int))
        np.add.at(delta_pred, row_group, (new == 0).astype(int) - (data.base_labels == 0).astype(int))
        np.add.at(delta_correct, row_group, (new == data.truth).astype(int)
                  - (data.base_labels == data.truth).astype(int))
        tp[encoder] = baseline_tp + delta_tp
        pred_g[encoder] = baseline_pred_g + delta_pred
        correct[encoder] = baseline_correct + delta_correct
    f1_a = 2 * tp["esm2"][draws].sum(1) / (true_g + pred_g["esm2"])[draws].sum(1)
    f1_b = 2 * tp["esmc600m"][draws].sum(1) / (true_g + pred_g["esmc600m"])[draws].sum(1)
    q8_delta = (correct["esmc600m"] - correct["esm2"])[draws].sum(1) / totals[draws].sum(1)
    return {"sampling_unit": "PDB chain (shared across repeated CB513 regions)", "chains": len(groups),
            "resamples": 10000, "G_F1_delta_pp_95pct": (100 * np.quantile(f1_b - f1_a, [.025, .975])).tolist(),
            "Q8_delta_pp_95pct": (100 * np.quantile(q8_delta, [.025, .975])).tolist(),
            "limits": "Fixed seed and validation-selected rules; previously inspected benchmark"}


def evaluate_cb513(args):
    """One predeclared seed, frozen validation rules; no test-based model selection."""
    comparison = args.output / "validation_comparison.json"
    if not comparison.exists():
        raise ValueError("Complete the validation comparison before evaluating CB513")
    lock = args.output / "validation_lock.json"
    digest = hashlib.sha256(comparison.read_bytes()).hexdigest()
    if lock.exists() and json.loads(lock.read_text())["comparison_sha256"] != digest:
        raise ValueError("Validation results changed after the test protocol was locked")
    write_json(lock, {"comparison_sha256": digest, "primary_seed": 2026,
                      "interpretation": "Exploratory comparison on a previously inspected benchmark"})
    data = candidate_data("cb513")
    extract(args, data)
    result, decisions = {}, {}
    for encoder in ["esm2", "esmc600m"]:
        if encoder == "esm2":
            raw = json.loads((ROOT / f"data/embeddings/cb513.{DEFAULT_MODEL}.L33.index.json").read_text())
            values = np.load(ROOT / f"data/embeddings/cb513.{DEFAULT_MODEL}.L33.f16.npy", mmap_mode="r")
            if int(raw["dim"]) != 1280:
                raise ValueError("Invalid CB513 ESM-2 cache")
            data.inputs = torch.from_numpy(np.column_stack((values[data.raw_rows], data.window))).float()
        else:
            data.inputs = inputs(data, args.output / "cache_cb513")
        checkpoint = torch.load(args.output / encoder / "2026/head.pt", map_location="cpu", weights_only=True)
        model = HGSpecialist(checkpoint["embedding_dim"])
        model.load_state_dict(checkpoint["model_state"])
        pg = predict_g(model, data.inputs)
        flip = override_mask(data.base_labels, data.gaps, pg, checkpoint["rule"])
        metrics = audit(data, flip)
        metrics["reviewed"] = len(data.truth)
        metrics["final_rule_eligible"] = int((data.gaps <= checkpoint["rule"].get("max_gap", 0)).sum())
        new = np.where(flip, 1 - data.base_labels, data.base_labels)
        for name, label in [("G", 0), ("H", 1)]:
            target = data.truth == label
            metrics[f"fixed_true_{name}"] = int((target & (data.base_labels != label) & (new == label)).sum())
            metrics[f"harmed_true_{name}"] = int((target & (data.base_labels == label) & (new != label)).sum())
        metrics["baseline"] = audit(data, np.zeros(len(pg), dtype=bool))
        result[encoder] = metrics
        decisions[encoder] = flip
        np.savez_compressed(args.output / encoder / "2026/cb513_decisions.npz", p_g=pg, flip=flip,
                            truth=data.truth, base=data.base_labels, group=data.group, positions=data.positions)
        print("CB513", encoder, json.dumps(metrics), flush=True)
    write_json(args.output / "cb513_comparison.json", result)
    write_json(args.output / "cb513_paired_intervals.json", paired_intervals(data, decisions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["extract", "train", "test"])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    default_device = "cpu"
    if torch.cuda.is_available():
        default_device = "cuda"
    elif torch.backends.mps.is_available():
        default_device = "mps"
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"], default=default_device)
    parser.add_argument("--esm2-cache", type=Path, help="Optional prepared candidate cache; otherwise build from shared embeddings")
    parser.add_argument("--tokens-per-batch", type=int, default=2048)
    parser.add_argument("--pilot-batches", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    parser.add_argument("--encoders", nargs="+", choices=["esm2", "esmc600m"], default=["esm2", "esmc600m"])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if args.stage == "test":
        evaluate_cb513(args)
        return
    train, val = candidate_data("oof"), candidate_data("val")
    print(f"Training examples {len(train.truth):,}, validation candidates {len(val.truth):,}", flush=True)
    write_json(args.output / "environment.json", {"python": sys.version, "torch": torch.__version__,
                                                "numpy": np.__version__, "platform": platform.platform()})
    if args.stage == "extract":
        extract(args, train, val)
    else:
        train_comparison(args, train, val)


if __name__ == "__main__":
    main()
