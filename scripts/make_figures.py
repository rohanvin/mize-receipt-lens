"""Regenerate the README figures and the sample photos.

    python scripts/make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from receiptlens import scan  # noqa: E402
from synth.generate import generate_one  # noqa: E402

ASSETS, SAMPLES = ROOT / "assets", ROOT / "samples"


def fit(img: np.ndarray, h: int) -> np.ndarray:
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h), interpolation=cv2.INTER_AREA)


def label(img: np.ndarray, text: str) -> np.ndarray:
    bar = np.full((44, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (40, 40, 40), 2, cv2.LINE_AA)
    return cv2.vconcat([bar, img])


def json_panel(receipt: dict, h: int, w: int = 430) -> np.ndarray:
    panel = np.full((h, w, 3), 250, np.uint8)
    lines = [f"merchant: {receipt['merchant']}", f"date:     {receipt['date']}", "items:"]
    lines += [f"  {i['name'][:18]:<18} {i['price']:>7.2f}" for i in receipt["items"]]
    lines += [f"subtotal: {receipt['subtotal']:.2f}", f"tax:      {receipt['tax']:.2f}",
              f"total:    {receipt['total']:.2f}", f"validated: {receipt['validated']}"]
    for k, line in enumerate(lines):
        cv2.putText(panel, line, (12, 34 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (20, 120, 40) if line.startswith("validated") else (40, 40, 40), 1, cv2.LINE_AA)
    return panel


def pipeline_figure(seed: int = 3) -> None:
    photo, _ = generate_one(seed, difficulty=1.2)
    res = scan(photo, keep_stages=True)
    h = 640
    panels = [label(fit(res.stages["detected"], h), "1. detect sheet"),
              label(fit(res.stages["rectified"], h), "2. rectify"),
              label(fit(res.stages["enhanced"], h), "3. enhance"),
              label(json_panel(res.receipt.to_dict(), h), "4. OCR + parse + verify")]
    gap = np.full((h + 44, 16, 3), 255, np.uint8)
    row = panels[0]
    for p in panels[1:]:
        row = cv2.hconcat([row, gap, p])
    cv2.imwrite(str(ASSETS / "pipeline.png"), row)


def samples(n: int = 4) -> None:
    SAMPLES.mkdir(exist_ok=True)
    tiles = []
    for k in range(n):
        photo, truth = generate_one(9000 + k, difficulty=1.0 if k % 2 == 0 else 1.5)
        cv2.imwrite(str(SAMPLES / f"receipt_{k + 1}.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 88])
        tiles.append(fit(photo, 400))
    cv2.imwrite(str(ASSETS / "samples.jpg"), cv2.hconcat(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])


def ablation_chart() -> None:
    path = ROOT / "results" / "benchmark.json"
    if not path.exists():
        print("results/benchmark.json missing - run scripts/benchmark.py first")
        return
    data = json.loads(path.read_text())
    stages = list(next(iter(data.values())).keys())
    short = ["raw photo", "+ rectify", "+ enhance", "+ price re-read"]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    width = 0.36
    colors = {"1.0": "#2a6fdb", "1.5": "#e07a1f"}
    for j, (d, table) in enumerate(data.items()):
        vals = [100 * table[s]["fully_correct"] for s in stages]
        x = np.arange(len(stages)) + (j - 0.5) * width
        bars = ax.bar(x, vals, width, label={"1.0": "standard photos", "1.5": "hard photos"}.get(d, d),
                      color=colors.get(d))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", fontsize=8)
    ax.set_xticks(np.arange(len(stages)), short)
    ax.set_ylabel("receipts fully correct (%)")
    ax.set_ylim(0, 110)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Ablation: each stage's contribution", fontsize=11)
    fig.tight_layout()
    fig.savefig(ASSETS / "ablation.png")


if __name__ == "__main__":
    ASSETS.mkdir(exist_ok=True)
    samples()
    pipeline_figure()
    ablation_chart()
    print("figures written to assets/")
