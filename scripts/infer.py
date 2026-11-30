"""Run X3D-S sliding-window inference and export video responses."""
import argparse
import csv
import math
from pathlib import Path
import decord
import torch
import torch.nn.functional as F
from model import load_model, logits
from common import CLASS_NAMES


def smooth_and_gate(probabilities, alpha=0.4, threshold=0.5):
    if not 0 < alpha <= 1 or not 0 <= threshold <= 1:
        raise ValueError("Invalid smoothing parameters")
    previous = None
    result = []
    for raw in probabilities:
        previous = (
            list(raw)
            if previous is None
            else [alpha * x + (1 - alpha) * y for x, y in zip(raw, previous)]
        )
        hazard = previous[0] + previous[1]
        label = (
            "normal"
            if hazard < threshold
            else CLASS_NAMES[0 if previous[0] >= previous[1] else 1]
        )
        result.append((hazard, label))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--alpha", type=float, default=0.4)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--window-sec", type=float, default=2)
    p.add_argument("--stride-sec", type=float, default=1)
    p.add_argument("--num-frames", type=int, default=16)
    p.add_argument("--image-size", type=int, default=224)
    a = p.parse_args()
    if min(a.window_sec, a.stride_sec, a.num_frames, a.image_size) <= 0:
        raise ValueError("Sampling arguments must be positive")
    vr = decord.VideoReader(a.video, num_threads=1)
    fps = float(vr.get_avg_fps())
    if len(vr) == 0 or fps <= 0:
        raise ValueError("Empty video or invalid FPS")
    duration = len(vr) / fps
    if duration < a.window_sec:
        raise ValueError("Continuous inference requires a complete input window")
    starts = [
        i * a.stride_sec
        for i in range(int(math.floor((duration - a.window_sec) / a.stride_sec)) + 1)
    ]
    device = torch.device(a.device)
    model = load_model(a.checkpoint, device)
    probs = []
    with torch.no_grad():
        for t in starts:
            start = max(0, round(t * fps))
            end = min(len(vr) - 1, start + max(1, round(a.window_sec * fps)) - 1)
            ix = (
                torch.linspace(start, end, steps=a.num_frames)
                .round()
                .long()
                .clamp(0, len(vr) - 1)
                .tolist()
            )
            frames = vr.get_batch(ix).asnumpy()
            x = torch.from_numpy(frames).float().permute(0, 3, 1, 2) / 255
            x = F.interpolate(
                x,
                size=(a.image_size, a.image_size),
                mode="bilinear",
                align_corners=False,
            )
            probs.append(
                torch.softmax(logits(model, x.unsqueeze(0), device), dim=1)[0]
                .cpu()
                .tolist()
            )
    response = smooth_and_gate(probs, a.alpha, a.threshold)
    output = Path(a.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "window_start_s",
                "window_end_s",
                "p_debris_flow",
                "p_flood",
                "p_normal",
                "raw_hazard",
                "event_response",
                "window_label",
            ]
        )
        for t, raw, (s, label) in zip(starts, probs, response):
            w.writerow([t, t + a.window_sec, *raw, raw[0] + raw[1], s, label])
    print("windows=", len(starts))


if __name__ == "__main__":
    main()
