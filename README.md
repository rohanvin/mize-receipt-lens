# 🧾 ReceiptLens

**Turn a phone photo of a receipt into structured, self-verified JSON — with classical computer vision, OCR, and a little arithmetic.**

[![tests](https://github.com/rohanvin/mize-receipt-lens/actions/workflows/tests.yml/badge.svg)](https://github.com/rohanvin/mize-receipt-lens/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-classical%20CV-5C3EE8)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

![pipeline](assets/pipeline.png)

On a 200-photo synthetic benchmark the full pipeline reads the **total correctly on 97–99% of receipts**, and when it marks a result as *validated* that result is fully correct **95–99% of the time** — so an app can auto-accept validated scans and send only the rest to a human.

## Why

While building [Mize](https://github.com/SiddhanthUnnithan/mize-backend), a real-time receipt-splitting app, I relied on a paid receipt-OCR API. I wanted to understand what actually happens between "blurry photo on a table" and "line items in a database" — and whether a transparent, dependency-light pipeline could get close. ReceiptLens is that pipeline, built and measured stage by stage.

## How it works

| Stage | What it does | Key technique |
|---|---|---|
| **1. Detect** | Finds the paper in the photo | Three candidate generators (whiteness = lightness − saturation, LAB brightness, Canny edges) → contours → quadrilateral fit → scored by solidity × coverage × paper-whiteness |
| **2. Rectify** | Removes perspective & rotation | Robust corner ordering + 4-point homography (`cv2.getPerspectiveTransform`) |
| **3. Enhance** | Makes text easy to read | Upright + scale normalisation, border clean-up, **illumination flattening** (divide by a dilated median-blur background estimate), non-local-means denoising |
| **4. OCR** | Image → text rows | Tesseract LSTM, words regrouped into rows geometrically, page-mode fallback, and a **targeted second pass on the price column** |
| **5. Parse & verify** | Text → JSON | Fuzzy keyword matching (`T0TAL` → TOTAL), then **arithmetic self-repair**: recover a missing number from the others, fix a single confused digit when exactly one fix reconciles the receipt, and flag anything that still doesn't add up |

### The self-check is the interesting part

Receipts contain redundant information: the items sum to the subtotal, and subtotal + tax = total (often with the tax rate printed too). ReceiptLens uses that redundancy:

```text
items sum to 14.76, subtotal says 14.73
→ "SOURDOUGH 7.28": changing one commonly-confused digit (8→5) is the
  only edit that reconciles the receipt → corrected to 7.25 ✓
```

Repairs are only applied when the evidence is unambiguous, and every one is logged in `notes`. Anything that still doesn't reconcile comes back with `"validated": false` instead of a confident wrong answer.

## Results

Evaluated on 100 generated receipts per setting (`python scripts/benchmark.py`). *Hard* photos have stronger perspective, rotation, shadows and blur. Each row adds one stage:

![ablation](assets/ablation.png)

| Pipeline (standard photos) | Total acc. | Item F1 | Fully correct | Validated → correct |
|---|---|---|---|---|
| Raw photo → OCR | 0.0% | 0.0% | 0.0% | – |
| + detection & rectification | 67.0% | 65.7% | 16.0% | 46.9% |
| + illumination flattening | 90.0% | 90.9% | 70.0% | 88.6% |
| **+ price re-read (full)** | **97.0%** | **96.5%** | **90.0%** | **98.9%** |

| Pipeline (hard photos) | Total acc. | Item F1 | Fully correct | Validated → correct |
|---|---|---|---|---|
| Raw photo → OCR | 0.0% | 0.0% | 0.0% | – |
| + detection & rectification | 48.0% | 51.5% | 10.0% | 45.5% |
| + illumination flattening | 86.0% | 85.9% | 63.0% | 88.7% |
| **+ price re-read (full)** | **99.0%** | **94.2%** | **76.0%** | **94.9%** |

Detection IoU vs. ground-truth corners: **0.984** (standard) / **0.980** (hard). Median runtime ≈ 1.6 s per photo on 2 CPU cores, no GPU. Full numbers: [`results/benchmark.md`](results/benchmark.md).

*"Fully correct"* = merchant, date, total **and** every line item exact. *"Validated → correct"* = of the receipts the pipeline marked as validated, the share that were fully correct.

**What the ablation shows:** Tesseract on the raw photo fails completely (rotation + background clutter wreck its layout analysis). Rectification alone isn't enough because uneven lighting still corrupts characters; illumination flattening is the single biggest jump; and the price-column re-read plus arithmetic repair turns "usually right" into "right and knows when it isn't".

## Synthetic data with exact ground truth

There's no public dataset with pixel-accurate corners *and* parsed fields for phone photos, so [`synth/generate.py`](synth/generate.py) builds one: it renders a receipt, then "photographs" it with a random camera pose, wood/fabric backgrounds, drop shadows, lighting gradients, hard cast shadows, blur, sensor noise and JPEG compression.

![samples](assets/samples.jpg)

```bash
python -m synth.generate --n 500 --out data/synthetic --difficulty 1.5
```

## Quickstart

```bash
# 1. Tesseract (the OCR engine)
brew install tesseract              # macOS
sudo apt install tesseract-ocr      # Ubuntu / Debian
# Windows: https://github.com/UB-Mannheim/tesseract/wiki

# 2. Python deps
git clone https://github.com/rohanvin/mize-receipt-lens.git && cd mize-receipt-lens
pip install -r requirements.txt

# 3. Scan a receipt
python -m receiptlens samples/receipt_1.jpg
python -m receiptlens photo.jpg --debug debug/     # save every intermediate stage

# 4. Interactive demo
python app.py                                      # http://127.0.0.1:7860
```

```python
from receiptlens import scan_file

result = scan_file("samples/receipt_1.jpg")
print(result.receipt.total, result.receipt.validated)
for item in result.receipt.items:
    print(f"{item.name:<20} {item.price:>7.2f}")
```

<details>
<summary>Example output</summary>

```json
{
  "merchant": "FREMONT FARM STAND",
  "date": "06/05/2026",
  "items": [
    {"name": "SOURDOUGH LOAF", "price": 4.81},
    {"name": "CHEDDAR BLOCK", "price": 9.64},
    {"name": "SPARKLING WATER", "price": 5.72},
    {"name": "HONEY 120Z", "price": 16.41},
    {"name": "SPRING ROLLS", "price": 20.74}
  ],
  "subtotal": 57.32,
  "tax": 5.88,
  "total": 63.2,
  "tax_rate": 10.25,
  "validated": true,
  "notes": []
}
```
</details>

## Project layout

```text
receiptlens/
  detect.py      # sheet detection (whiteness / brightness / edges → scored quads)
  geometry.py    # corner ordering, homography rectification, polygon IoU
  enhance.py     # orientation, scale, border clean-up, illumination flattening
  ocr.py         # Tesseract wrapper, geometric row grouping, price-column re-read
  parse.py       # fields, fuzzy keywords, arithmetic self-repair
  pipeline.py    # end-to-end scan() with per-stage timings and ablation flags
synth/generate.py       # synthetic receipt photos with exact ground truth
scripts/benchmark.py    # accuracy benchmark + stage ablation
scripts/make_figures.py # README figures
app.py                  # Gradio demo
tests/                  # 27 unit + end-to-end tests (run in CI)
```

## Limitations & next steps

- **Evaluated on synthetic photos.** The generator models the main real-world failure modes, but real receipts add crumpling, faded thermal ink, and wildly varied layouts. Next step: collect and label ~100 real receipts and report on them separately.
- **Single-column US-style receipts.** Multi-column layouts, quantity lines (`2 @ 3.49`) and discounts aren't parsed yet.
- **Swap in a learned detector/recogniser.** The pipeline is modular, so a small segmentation net for detection, or a transformer OCR model for recognition, could replace a stage while keeping the arithmetic verifier, which is model-agnostic.

## License

MIT © 2026 Rohan Vinil
