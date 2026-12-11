"""Command-line interface.

    python -m receiptlens photo.jpg                  # print JSON
    python -m receiptlens photo.jpg --debug out/     # also save every pipeline stage
    python -m receiptlens a.jpg b.jpg --json-dir results/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from .pipeline import scan_file


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="receiptlens", description="Turn receipt photos into structured JSON.")
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--debug", type=Path, help="directory to write intermediate stage images")
    ap.add_argument("--json-dir", type=Path, help="write one <name>.json per image instead of printing")
    ap.add_argument("--text", action="store_true", help="also include the raw OCR text")
    args = ap.parse_args(argv)

    status = 0
    for path in args.images:
        try:
            res = scan_file(path, keep_stages=args.debug is not None)
        except FileNotFoundError as e:
            print(f"error: {e}", file=sys.stderr)
            status = 1
            continue
        out = res.receipt.to_dict()
        out["source"] = str(path)
        out["timings_ms"] = {k: round(v, 1) for k, v in res.timings_ms.items()}
        if args.text:
            out["ocr_text"] = res.text
        if args.debug:
            args.debug.mkdir(parents=True, exist_ok=True)
            for name, img in res.stages.items():
                cv2.imwrite(str(args.debug / f"{path.stem}_{name}.png"), img)
        if args.json_dir:
            args.json_dir.mkdir(parents=True, exist_ok=True)
            (args.json_dir / f"{path.stem}.json").write_text(json.dumps(out, indent=2))
        else:
            print(json.dumps(out, indent=2))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
