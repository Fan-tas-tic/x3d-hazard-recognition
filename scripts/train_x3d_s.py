"""Train or fine-tune X3D-S using user-supplied video CSV manifests."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import List, Sequence

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from check_dataloader import LABEL_TO_ID, PROJECT_ROOT, SlidingWindowVideoDataset
from common import (
    CLASS_NAMES,
    format_seconds,
    metrics_from_predictions,
    update_summary,
    write_json,
)


from model import create_model, logits as predict_logits


MODEL_NAME = "x3d_s"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-csv",
        type=Path,
        required=True,
        help="User-supplied train manifest; original study manifests are not bundled.",
    )
    parser.add_argument(
        "--val-csv",
        type=Path,
        required=True,
        help="User-supplied val manifest; original study manifests are not bundled.",
    )
    parser.add_argument(
        "--test-csv",
        type=Path,
        required=True,
        help="User-supplied test manifest; original study manifests are not bundled.",
    )
    parser.add_argument(
        "--pretrained",
        type=Path,
        help="MMAction2 Kinetics-400 checkpoint for main training. Optional with --init-checkpoint.",
    )
    parser.add_argument(
        "--video-root", type=Path, help="Base directory for relative clip paths."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory. Defaults to outputs/main or outputs/jiangjia_ravine when using --init-checkpoint.",
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="Override the best-checkpoint path."
    )
    parser.add_argument(
        "--last-checkpoint", type=Path, help="Override the last-checkpoint path."
    )
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--save-epochs",
        action="store_true",
        help="Save an additional checkpoint per epoch, next to the last checkpoint.",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        help="Initialize from a complete trained checkpoint (model_state_dict). Training starts at epoch 1.",
    )
    parser.add_argument(
        "--val-json", type=Path, help="Override the validation report path."
    )
    parser.add_argument("--test-json", type=Path, help="Override the test report path.")
    parser.add_argument(
        "--summary-csv", type=Path, help="Override the summary CSV path."
    )
    parser.add_argument("--log-json", type=Path, help="Override the training log path.")
    parser.add_argument("--train-clips", type=int, default=0)
    parser.add_argument("--val-clips", type=int, default=0)
    parser.add_argument("--test-clips", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--head-learning-rate", type=float, default=1e-4)
    parser.add_argument("--backbone-learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window-sec", type=float, default=2.0)
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument(
        "--finetune-mode", choices=["head", "layer4", "all"], default="layer4"
    )
    parser.add_argument(
        "--train-window-mode",
        choices=["fixed", "dynamic"],
        default="fixed",
        help="fixed keeps the original per-clip train window; dynamic resamples each clip window every epoch.",
    )
    parser.add_argument("--no-balanced-sampler", action="store_true")
    args = parser.parse_args()
    if args.pretrained is None and args.init_checkpoint is None:
        parser.error(
            "provide --pretrained for main training or --init-checkpoint for fine-tuning"
        )
    if args.output_dir is None:
        run_name = "main" if args.init_checkpoint is None else "jiangjia_ravine"
        args.output_dir = PROJECT_ROOT / "outputs" / run_name
    default_outputs = {
        "checkpoint": "x3d_s_best.pth",
        "last_checkpoint": "x3d_s_last.pth",
        "val_json": "val_metrics.json",
        "test_json": "test_metrics.json",
        "summary_csv": "summary.csv",
        "log_json": "training_log.json",
    }
    for argument, filename in default_outputs.items():
        if getattr(args, argument) is None:
            setattr(args, argument, args.output_dir / filename)
    return args


def read_rows(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def select_balanced_rows(rows: List[dict], total: int, seed: int) -> List[dict]:
    if total <= 0 or total >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    by_class = {name: [] for name in LABEL_TO_ID}
    for row in rows:
        by_class[row["event_type"]].append(row)
    for class_rows in by_class.values():
        rng.shuffle(class_rows)

    base = total // len(by_class)
    remainder = total % len(by_class)
    selected: List[dict] = []
    for idx, label in enumerate(sorted(by_class)):
        selected.extend(by_class[label][: base + (1 if idx < remainder else 0)])
    rng.shuffle(selected)
    return selected


def make_dataset(
    csv_path: Path, rows: List[dict], split: str, args: argparse.Namespace
) -> SlidingWindowVideoDataset:
    dataset = SlidingWindowVideoDataset(
        csv_path=csv_path,
        split=split,
        window_sec=args.window_sec,
        num_frames=args.num_frames,
        image_size=args.image_size,
        seed=args.seed,
        train_window_mode=args.train_window_mode,
        video_root=args.video_root,
    )
    dataset.rows = rows
    return dataset


def build_balanced_sampler(rows: Sequence[dict]) -> WeightedRandomSampler:
    counts = Counter(row["event_type"] for row in rows)
    weights = [1.0 / counts[row["event_type"]] for row in rows]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def make_loader(
    dataset: SlidingWindowVideoDataset,
    rows: Sequence[dict],
    split: str,
    args: argparse.Namespace,
) -> DataLoader:
    kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": args.num_workers > 0,
    }
    if split == "train" and not args.no_balanced_sampler:
        return DataLoader(dataset, sampler=build_balanced_sampler(rows), **kwargs)
    return DataLoader(dataset, shuffle=split == "train", **kwargs)


def should_train_parameter(name: str, finetune_mode: str) -> bool:
    if name.startswith("cls_head."):
        return True
    if finetune_mode == "head":
        return False
    if finetune_mode == "layer4":
        return name.startswith("backbone.layer4") or name.startswith("backbone.conv5")
    if finetune_mode == "all":
        return True
    raise ValueError(f"Unsupported finetune_mode={finetune_mode}")


def build_model(args: argparse.Namespace, device: torch.device) -> nn.Module:
    model = create_model()
    if args.init_checkpoint is not None:
        init_state = torch.load(args.init_checkpoint, map_location="cpu")
        model.load_state_dict(init_state["model_state_dict"], strict=True)
        print(f"init_checkpoint_loaded={args.init_checkpoint}")
    else:
        checkpoint = torch.load(args.pretrained, map_location="cpu")
        state_dict = checkpoint.get("state_dict", checkpoint)
        model_state = model.state_dict()
        compatible = {
            key: value
            for key, value in state_dict.items()
            if key in model_state
            and tuple(model_state[key].shape) == tuple(value.shape)
        }
        missing, unexpected = model.load_state_dict(compatible, strict=False)
        skipped = sorted(set(state_dict) - set(compatible))
        print(
            f"pretrained_loaded={len(compatible)} skipped={len(skipped)} "
            f"missing={len(missing)} unexpected={len(unexpected)}"
        )
    for name, param in model.named_parameters():
        param.requires_grad = should_train_parameter(name, args.finetune_mode)
    return model.to(device)


def build_optimizer(
    model: nn.Module, args: argparse.Namespace
) -> tuple[torch.optim.Optimizer, dict]:
    head_params = []
    backbone_params = []
    head_count = 0
    backbone_count = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("cls_head."):
            head_params.append(param)
            head_count += param.numel()
        else:
            backbone_params.append(param)
            backbone_count += param.numel()
    groups = []
    if backbone_params:
        groups.append(
            {
                "params": backbone_params,
                "lr": args.backbone_learning_rate,
                "name": "backbone",
            }
        )
    if head_params:
        groups.append(
            {"params": head_params, "lr": args.head_learning_rate, "name": "head"}
        )
    if not groups:
        raise RuntimeError("No trainable parameters were selected")
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    return (
        optimizer,
        {
            "optimizer": "AdamW",
            "backbone_lr": args.backbone_learning_rate,
            "head_lr": args.head_learning_rate,
            "backbone_params": backbone_count,
            "head_params": head_count,
            "total_params": backbone_count + head_count,
        },
    )


def batch_to_logits(
    model: nn.Module, batch: dict, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    labels = batch["label"].to(device, non_blocking=True)
    return predict_logits(model, batch["inputs"], device), labels


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict:
    is_train = optimizer is not None
    model.train(is_train)
    loss_sum = 0.0
    y_true: List[int] = []
    y_pred: List[int] = []
    for batch in loader:
        with torch.set_grad_enabled(is_train):
            logits, labels = batch_to_logits(model, batch, device)
            loss = criterion(logits, labels)
            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        pred = logits.argmax(dim=1)
        loss_sum += float(loss.item()) * labels.numel()
        y_true.extend(labels.detach().cpu().tolist())
        y_pred.extend(pred.detach().cpu().tolist())
    return metrics_from_predictions(y_true, y_pred, loss_sum)


def args_to_json(args: argparse.Namespace) -> dict:
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA is required for this training run")

    train_rows = select_balanced_rows(
        read_rows(args.train_csv), args.train_clips, args.seed
    )
    val_rows = select_balanced_rows(read_rows(args.val_csv), args.val_clips, args.seed)
    test_rows = select_balanced_rows(
        read_rows(args.test_csv), args.test_clips, args.seed
    )
    train_dataset = make_dataset(args.train_csv, train_rows, "train", args)
    train_loader = make_loader(train_dataset, train_rows, "train", args)
    val_loader = make_loader(
        make_dataset(args.val_csv, val_rows, "val", args), val_rows, "val", args
    )
    test_loader = make_loader(
        make_dataset(args.test_csv, test_rows, "test", args), test_rows, "test", args
    )

    model = build_model(args, device)
    optimizer, optimizer_summary = build_optimizer(model, args)
    criterion = nn.CrossEntropyLoss()

    print(f"device={device} gpu={torch.cuda.get_device_name(0)}")
    print(
        f"train_rows={len(train_rows)} counts={dict(Counter(r['event_type'] for r in train_rows))}"
    )
    print(
        f"val_rows={len(val_rows)} counts={dict(Counter(r['event_type'] for r in val_rows))}"
    )
    print(
        f"test_rows={len(test_rows)} counts={dict(Counter(r['event_type'] for r in test_rows))}"
    )
    print(f"balanced_sampler={not args.no_balanced_sampler}")
    print(f"finetune_mode={args.finetune_mode}")
    print(
        f"trainable_params={optimizer_summary['total_params']} "
        f"backbone_params={optimizer_summary['backbone_params']} "
        f"head_params={optimizer_summary['head_params']}"
    )
    print(
        f"optimizer={optimizer_summary['optimizer']} "
        f"backbone_lr={optimizer_summary['backbone_lr']} "
        f"head_lr={optimizer_summary['head_lr']}"
    )
    print(
        f"batch_size={args.batch_size} num_workers={args.num_workers} "
        f"num_frames={args.num_frames} train_window_mode={args.train_window_mode}"
    )

    created = datetime.now().isoformat(timespec="seconds")
    best_val_macro_f1 = -1.0
    best_epoch = 0
    start_epoch = 1
    history: List[dict] = []
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    args.last_checkpoint.parent.mkdir(parents=True, exist_ok=True)

    if args.resume is not None:
        state = torch.load(args.resume, map_location=device)
        model.load_state_dict(state["model_state_dict"])
        try:
            optimizer.load_state_dict(state["optimizer_state_dict"])
        except ValueError as exc:
            print(f"optimizer_resume_skipped={exc}")
        best_val_macro_f1 = float(state.get("best_val_macro_f1", -1.0))
        best_epoch = int(state.get("best_epoch", 0))
        start_epoch = int(state["epoch"]) + 1
        history = list(state.get("history", []))
        print(
            f"resumed_from={args.resume} start_epoch={start_epoch} best_epoch={best_epoch}"
        )

    total_start = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()
        train_dataset.set_epoch(epoch)
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer)
        val_metrics = run_epoch(model, val_loader, criterion, device)
        epoch_seconds = time.time() - epoch_start
        elapsed = time.time() - total_start
        completed = epoch - start_epoch + 1
        eta = (elapsed / completed) * max(0, args.epochs - epoch) if completed else 0.0
        history.append(
            {
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
                "epoch_seconds": epoch_seconds,
            }
        )
        if args.save_epochs:
            epoch_ckpt = args.last_checkpoint.with_name(
                f"{args.last_checkpoint.stem.rsplit('_last', 1)[0]}_epoch{epoch}.pth"
            )
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_macro_f1": best_val_macro_f1,
                    "best_epoch": best_epoch,
                    "args": args_to_json(args),
                    "optimizer_summary": optimizer_summary,
                    "history": history,
                },
                epoch_ckpt,
            )
        if val_metrics["macro_f1"] > best_val_macro_f1:
            best_val_macro_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_macro_f1": best_val_macro_f1,
                    "best_epoch": best_epoch,
                    "args": args_to_json(args),
                    "optimizer_summary": optimizer_summary,
                    "history": history,
                },
                args.checkpoint,
            )
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_macro_f1": best_val_macro_f1,
                "best_epoch": best_epoch,
                "args": args_to_json(args),
                "optimizer_summary": optimizer_summary,
                "history": history,
            },
            args.last_checkpoint,
        )
        print(
            f"epoch={epoch} "
            f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.3f} "
            f"train_macro_f1={train_metrics['macro_f1']:.3f} "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.3f} "
            f"val_macro_f1={val_metrics['macro_f1']:.3f} "
            f"epoch_time={format_seconds(epoch_seconds)} eta={format_seconds(eta)}",
            flush=True,
        )

    best_state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(best_state["model_state_dict"])
    val_metrics = run_epoch(model, val_loader, criterion, device)
    test_metrics = run_epoch(model, test_loader, criterion, device)

    common = {
        "model": MODEL_NAME,
        "created": created,
        "best_epoch": best_epoch,
        "class_names": CLASS_NAMES,
        "checkpoint": str(args.checkpoint.resolve()),
        "args": args_to_json(args),
        "optimizer_summary": optimizer_summary,
    }
    args.val_json.parent.mkdir(parents=True, exist_ok=True)
    args.test_json.parent.mkdir(parents=True, exist_ok=True)
    args.log_json.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.val_json, {**common, "split": "val", "metrics": val_metrics})
    write_json(args.test_json, {**common, "split": "test", "metrics": test_metrics})
    write_json(
        args.log_json,
        {
            **common,
            "history": history,
            "final_val": val_metrics,
            "final_test": test_metrics,
        },
    )
    update_summary(
        args.summary_csv,
        {
            "model": MODEL_NAME,
            "checkpoint": str(args.checkpoint.resolve()),
            "val_accuracy": f"{val_metrics['accuracy']:.6f}",
            "val_macro_f1": f"{val_metrics['macro_f1']:.6f}",
            "test_accuracy": f"{test_metrics['accuracy']:.6f}",
            "test_macro_f1": f"{test_metrics['macro_f1']:.6f}",
            "epochs": str(args.epochs),
            "train_rows": str(len(train_rows)),
            "val_rows": str(len(val_rows)),
            "test_rows": str(len(test_rows)),
            "created": created,
        },
    )
    print(f"best_epoch={best_epoch}")
    print(
        f"val_accuracy={val_metrics['accuracy']:.4f} val_macro_f1={val_metrics['macro_f1']:.4f}"
    )
    print(
        f"test_accuracy={test_metrics['accuracy']:.4f} test_macro_f1={test_metrics['macro_f1']:.4f}"
    )
    print(f"checkpoint={args.checkpoint}")
    print(f"last_checkpoint={args.last_checkpoint}")
    print(f"val_json={args.val_json}")
    print(f"test_json={args.test_json}")
    print(f"summary_csv={args.summary_csv}")
    print("X3D_S_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
