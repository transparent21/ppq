#!/usr/bin/env python3
import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ppq_tcn_dataset.data_loaders import (
    build_train_val_datasets,
    collate_skeleton_batch,
    list_joint_sets,
    list_split_methods,
)
from src.action_models import build_model, list_models


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Train body-skeleton action classifier")
    parser.add_argument("--project_root", type=str, default=".")
    parser.add_argument(
        "--annotation_files",
        type=str,
        nargs="+",
        default=[
            "ppq_tcn_dataset/annotations/dataset.json",
        ],
    )
    parser.add_argument(
        "--val_plan",
        type=str,
        default="",
        help="Fixed val split definition with video_ids",
    )
    parser.add_argument("--explicit_val_video_ids", nargs="*", default=None)
    parser.add_argument(
        "--split_method",
        type=str,
        default="stratified_group",
        choices=list_split_methods(),
        help="Train/val split strategy",
    )
    parser.add_argument("--val_ratio", type=float, default=0.2, help="Validation ratio for ratio-based splits")
    parser.add_argument("--n_splits", type=int, default=5, help="Number of folds for K-fold splits")
    parser.add_argument("--fold_index", type=int, default=0, help="Fold index for K-fold splits in [0, n_splits)")
    parser.add_argument("--group_key", type=str, default="video_id", help="Group field for group-based splits")
    parser.add_argument("--seq_len", type=int, default=48)
    parser.add_argument("--conf_threshold", type=float, default=0.2)
    parser.add_argument("--joint_set", type=str, default="all", choices=list_joint_sets())
    parser.add_argument("--deduplicate", action="store_true")

    parser.add_argument("--model", type=str, default="tcn", choices=["tcn", "stgcn", "mstgcn", "transformer", "tskel_mamba", "tt_pamamba", "tt_pamamba_v4"])
    parser.add_argument("--model_kwargs", type=str, default="{}", help="JSON dict, e.g. '{\"width\":256}'")

    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "sgd"])
    parser.add_argument("--momentum", type=float, default=0.9, help="Momentum for SGD optimizer")
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--use_weighted_sampler", action="store_true")
    parser.add_argument("--disable_class_weight", action="store_true")

    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output_dir", type=str, default="runs/skeleton_action")
    parser.add_argument("--save_every", type=int, default=5)
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--resume_auto", action="store_true", help="Resume from latest epoch checkpoint in output_dir")
    return parser.parse_args()


def prepare_dataloaders(args: argparse.Namespace):
    root = Path(args.project_root).resolve()
    ann_files = [root / p for p in args.annotation_files]
    val_plan = root / args.val_plan if args.val_plan else None

    train_ds, val_ds, bundle = build_train_val_datasets(
        project_root=root,
        annotation_paths=ann_files,
        val_plan_path=val_plan,
        seq_len=args.seq_len,
        conf_threshold=args.conf_threshold,
        deduplicate=args.deduplicate,
        seed=args.seed,
        explicit_val_video_ids=args.explicit_val_video_ids,
        split_method=args.split_method,
        val_ratio=args.val_ratio,
        n_splits=args.n_splits,
        fold_index=args.fold_index,
        group_key=args.group_key,
        joint_set=args.joint_set,
    )

    class_weights = bundle["class_weights"]
    meta = bundle["meta"]

    train_loader = None
    if args.use_weighted_sampler:
        labels = [x["label"] for x in train_ds.samples]
        counts = np.bincount(labels, minlength=meta["num_classes"]).astype(np.float32)
        inv = np.where(counts > 0, 1.0 / counts, 0.0)
        sample_weights = [float(inv[int(lbl)]) for lbl in labels]
        sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=True,
            collate_fn=collate_skeleton_batch,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            collate_fn=collate_skeleton_batch,
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_skeleton_batch,
    )

    return train_loader, val_loader, class_weights, meta


def compute_confusion_matrix(pred: np.ndarray, target: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for p, t in zip(pred, target):
        cm[int(t), int(p)] += 1
    return cm


def metrics_from_confusion(cm: np.ndarray) -> Dict:
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    pred_pos = cm.sum(axis=0).astype(np.float64)

    precision = np.divide(tp, pred_pos, out=np.zeros_like(tp), where=pred_pos > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)

    acc = float(tp.sum() / np.maximum(cm.sum(), 1))
    macro_f1 = float(f1.mean())

    per_class = []
    for i in range(len(tp)):
        per_class.append(
            {
                "class_id": i,
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
        )

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class": per_class,
    }


def run_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion,
    optimizer,
    device: torch.device,
    train: bool,
    scaler,
    use_amp: bool,
    num_classes: int,
) -> Dict:
    model.train(train)

    loss_sum = 0.0
    total = 0
    all_pred = []
    all_target = []

    for batch in loader:
        x = batch["x"].to(device)
        mask = batch["mask"].to(device)
        y = batch["label"].to(device)

        if train:
            optimizer.zero_grad(set_to_none=True)

        use_amp_now = bool(use_amp and device.type == "cuda")
        with torch.amp.autocast(device_type=device.type, enabled=use_amp_now):
            logits = model(x, mask=mask)
            loss = criterion(logits, y)

        if train:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        bs = y.shape[0]
        loss_sum += float(loss.item()) * bs
        total += bs

        pred = torch.argmax(logits, dim=1)
        all_pred.append(pred.detach().cpu().numpy())
        all_target.append(y.detach().cpu().numpy())

    pred_np = np.concatenate(all_pred, axis=0) if all_pred else np.array([], dtype=np.int64)
    target_np = np.concatenate(all_target, axis=0) if all_target else np.array([], dtype=np.int64)
    cm = compute_confusion_matrix(pred_np, target_np, num_classes=num_classes)
    met = metrics_from_confusion(cm)
    met.update(
        {
            "loss": float(loss_sum / max(total, 1)),
            "num_samples": int(total),
            "confusion_matrix": cm.tolist(),
        }
    )
    return met


def save_confusion_matrix_csv(path: Path, cm: np.ndarray) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + [str(i) for i in range(cm.shape[1])])
        for i in range(cm.shape[0]):
            w.writerow([str(i)] + cm[i].tolist())


def latest_epoch_checkpoint(out_dir: Path) -> Optional[Path]:
    candidates = []
    for path in out_dir.glob("epoch_*.pt"):
        stem = path.stem
        try:
            epoch = int(stem.split("_", 1)[1])
        except (IndexError, ValueError):
            continue
        candidates.append((epoch, path))
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def load_history(out_dir: Path) -> List[Dict]:
    history_path = out_dir / "history.json"
    if not history_path.exists():
        return []
    with open(history_path, "r", encoding="utf-8") as f:
        return json.load(f)


def best_f1_from_history(history: List[Dict]) -> float:
    if not history:
        return -1.0
    return max(float(row.get("val", {}).get("macro_f1", -1.0)) for row in history)


def truncate_history_to_epoch(history: List[Dict], epoch: int) -> List[Dict]:
    return [row for row in history if int(row.get("epoch", 0)) <= int(epoch)]


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "models_available.json", "w", encoding="utf-8") as f:
        json.dump(list_models(), f, ensure_ascii=False, indent=2)

    train_loader, val_loader, class_weights, meta = prepare_dataloaders(args)

    with open(out_dir / "dataset_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    device = torch.device(args.device)
    model_kwargs = json.loads(args.model_kwargs)
    model_kwargs.setdefault("original_joint_ids", meta.get("joint_indices", list(range(meta.get("num_joints", 18)))))
    model = build_model(
        name=args.model,
        num_joints=int(meta.get("num_joints", 18)),
        in_channels=3,
        num_classes=meta["num_classes"],
        kwargs=model_kwargs,
    ).to(device)

    history: List[Dict] = []
    best_macro_f1 = -1.0
    start_epoch = 1
    resume_path = latest_epoch_checkpoint(out_dir) if args.resume_auto else None

    if resume_path:
        try:
            ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(resume_path, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        resume_epoch = int(ckpt.get("epoch", len(history)))
        history = truncate_history_to_epoch(load_history(out_dir), resume_epoch)
        start_epoch = resume_epoch + 1
        best_macro_f1 = best_f1_from_history(history)
        print(f"Resuming from {resume_path} at epoch {start_epoch}")
    elif args.checkpoint:
        try:
            ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(args.checkpoint, map_location="cpu")
        model.load_state_dict(ckpt["model"])

    class_weights = class_weights.to(device)
    if args.disable_class_weight:
        class_weights = None

    criterion = torch.nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    if args.optimizer == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
            momentum=args.momentum,
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    except TypeError:
        scaler = torch.amp.GradScaler(enabled=args.amp)

    if resume_path:
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])

    if args.resume_auto and history and len(history) >= args.epochs:
        print(f"Training already complete: history epochs={len(history)}, requested epochs={args.epochs}")
        return

    if args.eval_only:
        val_met = run_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            train=False,
            scaler=scaler,
            use_amp=args.amp,
            num_classes=meta["num_classes"],
        )
        cm = np.array(val_met["confusion_matrix"], dtype=np.int64)
        save_confusion_matrix_csv(out_dir / "eval_confusion_matrix.csv", cm)
        with open(out_dir / "eval_metrics.json", "w", encoding="utf-8") as f:
            json.dump(val_met, f, ensure_ascii=False, indent=2)
        print(json.dumps({"eval": {"loss": val_met["loss"], "acc": val_met["accuracy"], "macro_f1": val_met["macro_f1"]}}, ensure_ascii=False))
        return

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()

        train_met = run_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            train=True,
            scaler=scaler,
            use_amp=args.amp,
            num_classes=meta["num_classes"],
        )

        val_met = run_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            train=False,
            scaler=scaler,
            use_amp=args.amp,
            num_classes=meta["num_classes"],
        )

        scheduler.step()

        row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train": {k: v for k, v in train_met.items() if k != "confusion_matrix"},
            "val": {k: v for k, v in val_met.items() if k != "confusion_matrix"},
            "time_sec": time.time() - t0,
        }
        history.append(row)

        print(
            f"Epoch {epoch:03d} | "
            f"train loss {train_met['loss']:.4f} acc {train_met['accuracy']:.4f} f1 {train_met['macro_f1']:.4f} | "
            f"val loss {val_met['loss']:.4f} acc {val_met['accuracy']:.4f} f1 {val_met['macro_f1']:.4f}"
        )

        cur_f1 = float(val_met["macro_f1"])
        if cur_f1 > best_macro_f1:
            best_macro_f1 = cur_f1
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "args": vars(args),
                    "meta": meta,
                    "best_macro_f1": best_macro_f1,
                },
                out_dir / "best.pt",
            )
            cm = np.array(val_met["confusion_matrix"], dtype=np.int64)
            save_confusion_matrix_csv(out_dir / "best_confusion_matrix.csv", cm)

        if epoch % args.save_every == 0:
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "args": vars(args),
                    "meta": meta,
                },
                out_dir / f"epoch_{epoch:03d}.pt",
            )

        with open(out_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)

    print(f"Training complete. Best val macro_f1={best_macro_f1:.4f}")


if __name__ == "__main__":
    main()
