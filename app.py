"""Interactive demo: upload a receipt photo, see every pipeline stage and the parsed result.

    python app.py            # then open http://127.0.0.1:7860
"""
from __future__ import annotations

from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from receiptlens import scan

SAMPLES = sorted(str(p) for p in Path(__file__).parent.joinpath("samples").glob("*.jpg"))


def run(image_rgb: np.ndarray | None):
    if image_rgb is None:
        return None, None, None, [], "Upload a photo of a receipt."
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    res = scan(bgr, keep_stages=True)
    r = res.receipt
    detected = cv2.cvtColor(res.stages["detected"], cv2.COLOR_BGR2RGB)
    rectified = cv2.cvtColor(res.stages["rectified"], cv2.COLOR_BGR2RGB)
    items = [[i.name, f"{i.price:.2f}"] for i in r.items]

    status = "✅ **Validated** - items, subtotal, tax and total are arithmetically consistent." if r.validated \
        else "⚠️ **Needs review** - the numbers don't fully reconcile."
    summary = [status, "",
               f"**Merchant:** {r.merchant or '-'}  ·  **Date:** {r.date or '-'}",
               f"**Subtotal:** {r.subtotal if r.subtotal is not None else '-'}  ·  "
               f"**Tax:** {r.tax if r.tax is not None else '-'}  ·  "
               f"**Total:** {r.total if r.total is not None else '-'}"]
    if r.notes:
        summary += ["", "**Self-repair log:**"] + [f"- {n}" for n in r.notes]
    summary += ["", f"_Pipeline time: {sum(res.timings_ms.values()):.0f} ms "
                f"(detection via {res.detection.method if res.detection else 'n/a'})_"]
    return detected, rectified, res.stages["enhanced"], items, "\n".join(summary)


with gr.Blocks(title="ReceiptLens") as demo:
    gr.Markdown("# 🧾 ReceiptLens\nPhoto of a receipt in, structured data out. "
                "Classical computer vision + Tesseract OCR + an arithmetic self-check.")
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(label="Receipt photo", type="numpy")
            btn = gr.Button("Scan", variant="primary")
            if SAMPLES:
                gr.Examples(SAMPLES, inputs=inp)
        with gr.Column(scale=1):
            summary = gr.Markdown()
            table = gr.Dataframe(headers=["Item", "Price"], label="Line items", interactive=False)
    with gr.Row():
        det = gr.Image(label="1 · Detected sheet")
        rect = gr.Image(label="2 · Perspective-corrected")
        enh = gr.Image(label="3 · Enhanced for OCR")
    btn.click(run, inp, [det, rect, enh, table, summary])
    inp.upload(run, inp, [det, rect, enh, table, summary])

if __name__ == "__main__":
    demo.launch()
