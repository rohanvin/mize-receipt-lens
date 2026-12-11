"""Benchmark ReceiptLens on synthetic receipt photos, with a stage-by-stage ablation.

    python scripts/benchmark.py --n 100 --workers 4

Generates the dataset on the fly (deterministic from --seed), runs every
pipeline configuration, and writes results/benchmark.md + results/benchmark.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from difflib import SequenceMatcher
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from receiptlens.geometry import polygon_iou  # noqa: E402
from receiptlens.pipeline import scan  # noqa: E402
from synth.generate import generate_one  # noqa: E402

CONFIGS = {
    "Raw photo -> OCR": dict(rectify_sheet=False, enhance_image=False, refine_prices=False),
    "+ detection & rectification": dict(rectify_sheet=True, enhance_image=False, refine_prices=False),
    "+ illumination flattening": dict(rectify_sheet=True, enhance_image=True, refine_prices=False),
    "+ price re-read (full pipeline)": dict(rectify_sheet=True, enhance_image=True, refine_prices=True),
}


def match_items(pred: list[dict], gold: list[dict]) -> int:
    """Greedy one-to-one matching: same price and name similarity >= 0.8."""
    used, hits = set(), 0
    for p in pred:
        for j, g in enumerate(gold):
            if j in used or p["price"] is None or abs(p["price"] - g["price"]) > 0.005:
                continue
            if SequenceMatcher(None, p["name"].upper(), g["name"]).ratio() >= 0.8:
                used.add(j)
                hits += 1
                break
    return hits


def evaluate_one(args: tuple[int, float, str]) -> dict:
    seed, difficulty, cfg_name = args
    photo, truth = generate_one(seed, difficulty)
    t0 = time.perf_counter()
    res = scan(photo, **CONFIGS[cfg_name])
    ms = (time.perf_counter() - t0) * 1000
    r = res.receipt.to_dict()
    hits = match_items(r["items"], truth.items)
    iou = (polygon_iou(res.detection.corners, np.array(truth.corners), photo.shape[:2])
           if res.detection is not None else None)
    total_ok = r["total"] is not None and abs(r["total"] - truth.total) < 0.005
    perfect = (total_ok and hits == len(truth.items) == len(r["items"])
               and r["merchant"] == truth.merchant and r["date"] == truth.date)
    return dict(cfg=cfg_name, seed=seed, difficulty=difficulty, iou=iou, ms=ms, hits=hits, n_pred=len(r["items"]),
                n_gold=len(truth.items), total_ok=total_ok, merchant_ok=r["merchant"] == truth.merchant,
                date_ok=r["date"] == truth.date, perfect=perfect, validated=r["validated"])


def summarise(rows: list[dict]) -> dict:
    hits = sum(r["hits"] for r in rows)
    prec = hits / max(sum(r["n_pred"] for r in rows), 1)
    rec = hits / max(sum(r["n_gold"] for r in rows), 1)
    val = [r for r in rows if r["validated"]]
    ious = [r["iou"] for r in rows if r["iou"] is not None]
    return {
        "receipts": len(rows),
        "detection_iou": float(np.mean(ious)) if ious else None,
        "total_acc": float(np.mean([r["total_ok"] for r in rows])),
        "merchant_acc": float(np.mean([r["merchant_ok"] for r in rows])),
        "date_acc": float(np.mean([r["date_ok"] for r in rows])),
        "item_precision": prec, "item_recall": rec,
        "item_f1": 2 * prec * rec / max(prec + rec, 1e-9),
        "fully_correct": float(np.mean([r["perfect"] for r in rows])),
        "validated_rate": len(val) / len(rows),
        "validated_precision": float(np.mean([r["perfect"] for r in val])) if val else None,
        "median_ms": float(np.median([r["ms"] for r in rows])),
    }


def pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--difficulty", type=float, nargs="+", default=[1.0, 1.5])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    jobs = [(args.seed * 100_000 + i, d, c) for d in args.difficulty for c in CONFIGS for i in range(args.n)]
    with Pool(args.workers) as pool:
        rows = pool.map(evaluate_one, jobs, chunksize=4)

    summary = {}
    for d in args.difficulty:
        summary[str(d)] = {c: summarise([r for r in rows if r["cfg"] == c and r["difficulty"] == d])
                           for c in CONFIGS}
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(summary, indent=2))

    md = [f"# Benchmark ({args.n} synthetic receipts per setting, seed {args.seed})\n"]
    for d, table in summary.items():
        label = {"1.0": "standard", "1.5": "hard"}.get(d, f"difficulty {d}")
        md += [f"\n## {label.capitalize()} photos (difficulty {d})\n",
               "| Pipeline | Total acc. | Item F1 | Fully correct | Validated -> correct | Median time |",
               "|---|---|---|---|---|---|"]
        for c, s in table.items():
            md.append(f"| {c} | {pct(s['total_acc'])} | {pct(s['item_f1'])} | {pct(s['fully_correct'])} | "
                      f"{pct(s['validated_precision'])} | {s['median_ms']:.0f} ms |")
        full = table["+ price re-read (full pipeline)"]
        md.append(f"\nDetection IoU {full['detection_iou']:.3f} · merchant {pct(full['merchant_acc'])} · "
                  f"date {pct(full['date_acc'])} · validated {pct(full['validated_rate'])} of receipts\n")
    (out / "benchmark.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
