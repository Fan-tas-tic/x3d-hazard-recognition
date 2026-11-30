"""Evaluate X3D-S on one centered window per clip."""

import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from check_dataloader import SlidingWindowVideoDataset
from model import load_model, logits
from common import metrics_from_predictions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument(
        "--video-root", type=Path, help="Base directory for relative clip paths."
    )
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    ds = SlidingWindowVideoDataset(a.csv, "test", video_root=a.video_root)
    loader = DataLoader(ds, batch_size=a.batch_size, num_workers=0)
    device = torch.device(a.device)
    model = load_model(a.checkpoint, device)
    truth = []
    pred = []
    with torch.no_grad():
        for b in loader:
            pred += logits(model, b["inputs"], device).argmax(1).cpu().tolist()
            truth += b["label"].tolist()
    result = metrics_from_predictions(truth, pred, 0)
    result.pop("loss", None)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result["accuracy"], result["macro_f1"])


if __name__ == "__main__":
    main()
