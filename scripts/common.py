from __future__ import annotations
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence

CLASS_NAMES = ["debris_flow", "flood", "normal"]
ID_TO_LABEL = dict(enumerate(CLASS_NAMES))


def metrics_from_predictions(
    y_true: Sequence[int], y_pred: Sequence[int], loss_sum: float,
) -> dict:
    total = len(y_true)
    confusion = empty_confusion_matrix()
    for target, pred in zip(y_true, y_pred):
        confusion[target][pred] += 1

    per_class: Dict[str, dict] = {}
    f1_values: List[float] = []
    for idx, name in enumerate(CLASS_NAMES):
        tp = confusion[idx][idx]
        fp = sum(confusion[row][idx] for row in range(len(CLASS_NAMES)) if row != idx)
        fn = sum(confusion[idx][col] for col in range(len(CLASS_NAMES)) if col != idx)
        support = sum(confusion[idx])
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )
        f1_values.append(f1)
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

    return {
        "loss": loss_sum / total if total else 0.0,
        "accuracy": sum(int(t == p) for t, p in zip(y_true, y_pred)) / total
        if total
        else 0.0,
        "macro_f1": sum(f1_values) / len(f1_values),
        "per_class": per_class,
        "confusion_matrix": confusion,
        "confusion_matrix_labels": CLASS_NAMES,
        "samples": total,
        "target_counts": dict(Counter(ID_TO_LABEL[idx] for idx in y_true)),
        "pred_counts": dict(Counter(ID_TO_LABEL[idx] for idx in y_pred)),
    }


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def update_summary(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model",
        "checkpoint",
        "val_accuracy",
        "val_macro_f1",
        "test_accuracy",
        "test_macro_f1",
        "epochs",
        "train_rows",
        "val_rows",
        "test_rows",
        "created",
    ]
    rows: List[dict] = []
    if path.exists():
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        rows = [existing for existing in rows if existing.get("model") != row["model"]]
    rows.append(row)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def format_seconds(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def empty_confusion_matrix() -> List[List[int]]:
    return [[0 for _ in CLASS_NAMES] for _ in CLASS_NAMES]
