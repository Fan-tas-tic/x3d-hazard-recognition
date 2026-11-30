"""Smoke test the real-video DataLoader.

Reads a user-supplied CSV file, samples a 2-second window with 16 uniformly
spaced frames from each clip, and verifies the batch tensor shape.
"""

from __future__ import annotations

import argparse
import csv
import os
import random
from pathlib import Path
from typing import List

import decord
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LABEL_TO_ID = {"debris_flow": 0, "flood": 1, "normal": 2}


class SlidingWindowVideoDataset(Dataset):
    def __init__(
        self,
        csv_path: Path,
        split: str,
        window_sec: float = 2.0,
        num_frames: int = 16,
        image_size: int = 224,
        seed: int = 42,
        train_window_mode: str = "fixed",
        video_root: Path | None = None,
    ) -> None:
        self.csv_path = csv_path
        self.video_root = (
            Path(video_root)
            if video_root is not None
            else Path(
                os.environ.get("X3D_VIDEO_ROOT", PROJECT_ROOT / "data" / "videos")
            )
        )
        self.split = split
        self.window_sec = window_sec
        self.num_frames = num_frames
        self.image_size = image_size
        self.seed = seed
        if train_window_mode not in {"fixed", "dynamic"}:
            raise ValueError(f"Unsupported train_window_mode: {train_window_mode}")
        self.train_window_mode = train_window_mode
        self.epoch = 0

        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            self.rows = list(csv.DictReader(f))

        if not self.rows:
            raise ValueError(f"No rows found in {csv_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = max(0, int(epoch))

    def _sample_indices(self, total_frames: int, fps: float, idx: int) -> List[int]:
        if total_frames <= 0:
            raise ValueError("Video has no frames")

        window_frames = max(1, round(self.window_sec * fps))
        max_start = max(0, total_frames - window_frames)
        if self.split == "train" and max_start > 0:
            epoch_offset = (
                self.epoch * 1000003 if self.train_window_mode == "dynamic" else 0
            )
            rng = random.Random(self.seed + idx + epoch_offset)
            start = rng.randint(0, max_start)
        else:
            start = max_start // 2

        end = min(total_frames - 1, start + window_frames - 1)
        positions = torch.linspace(start, end, steps=self.num_frames)
        return positions.round().long().clamp(0, total_frames - 1).tolist()

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        path = Path(row["clip_path"])
        if not path.is_absolute():
            path = self.video_root / path
        if not path.exists():
            raise FileNotFoundError(path)

        vr = decord.VideoReader(str(path), num_threads=1)
        fps = float(vr.get_avg_fps())
        frame_indices = self._sample_indices(len(vr), fps, idx)
        frames = vr.get_batch(frame_indices).asnumpy()

        tensor = torch.from_numpy(frames).float() / 255.0
        tensor = tensor.permute(0, 3, 1, 2)
        tensor = F.interpolate(
            tensor,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )

        label_name = row["event_type"]
        if label_name not in LABEL_TO_ID:
            raise ValueError(f"Unknown event_type: {label_name}")

        return {
            "inputs": tensor,
            "label": torch.tensor(LABEL_TO_ID[label_name], dtype=torch.long),
            "video_id": row["video_id"],
            "parent_video_id": row["parent_video_id"],
            "clip_path": str(path),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv", type=Path, required=True, help="User-supplied video manifest"
    )
    parser.add_argument(
        "--video-root", type=Path, help="Base directory for relative clip paths."
    )
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=2)
    parser.add_argument("--window-sec", type=float, default=2.0)
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    csv_path = args.csv
    dataset = SlidingWindowVideoDataset(
        csv_path=csv_path,
        split=args.split,
        window_sec=args.window_sec,
        num_frames=args.num_frames,
        image_size=args.image_size,
        video_root=args.video_root,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=args.split == "train",
        num_workers=args.num_workers,
    )

    expected_shape_tail = (args.num_frames, 3, args.image_size, args.image_size)
    print(f"split={args.split} rows={len(dataset)} csv={csv_path}")
    for batch_idx, batch in enumerate(loader):
        inputs = batch["inputs"]
        labels = batch["label"]
        print(
            f"batch={batch_idx} inputs_shape={tuple(inputs.shape)} "
            f"labels_shape={tuple(labels.shape)} labels={labels.tolist()}"
        )
        if tuple(inputs.shape[1:]) != expected_shape_tail:
            raise RuntimeError(
                f"Expected shape tail {expected_shape_tail}, got {tuple(inputs.shape[1:])}"
            )
        if batch_idx + 1 >= args.max_batches:
            break

    print("DATALOADER_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
