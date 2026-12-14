"""Time one prediction on this machine's CPU.

Loads the model once, does a few warm-up runs, then times N predictions
(preprocessing + forward pass) and reports the median.
Usage: python scripts/time_prediction.py path/to/leaf.jpg [--runs 20]
"""
import argparse
import platform
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from inference import Predictor  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--runs", type=int, default=20)
    args = parser.parse_args()

    t0 = time.perf_counter()
    predictor = Predictor()
    load_s = time.perf_counter() - t0
    img = predictor.load_image(args.image)

    for _ in range(3):
        predictor.predict(img)

    times_ms = []
    for _ in range(args.runs):
        start = time.perf_counter()
        predictor.predict(img)
        times_ms.append((time.perf_counter() - start) * 1000)

    print(f"Machine:        {platform.platform()}")
    print(f"CPU:            {platform.processor() or platform.machine()}")
    print(f"PyTorch:        {torch.__version__}, threads = {torch.get_num_threads()}")
    print(f"Model load:     {load_s:.2f} s (once, at app startup)")
    print(f"Prediction:     median {statistics.median(times_ms):.1f} ms, "
          f"min {min(times_ms):.1f} ms, max {max(times_ms):.1f} ms over {args.runs} runs")


if __name__ == "__main__":
    main()
