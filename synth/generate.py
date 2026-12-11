"""Synthetic receipt-photo generator.

Renders a realistic receipt, then "photographs" it: random perspective,
rotation, background texture, uneven lighting, cast shadows, blur, sensor
noise and JPEG compression. Every image ships with exact ground truth
(merchant, date, line items, totals and the four paper corners), which makes
it possible to benchmark each stage of the pipeline quantitatively.

    python -m synth.generate --n 100 --out data/synthetic --seed 0
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_DIRS = ["/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/truetype/liberation",
             "/Library/Fonts", "/System/Library/Fonts", "C:/Windows/Fonts"]
MONO_FONTS = ["DejaVuSansMono.ttf", "LiberationMono-Regular.ttf", "Menlo.ttc", "consola.ttf"]
BOLD_FONTS = ["DejaVuSansMono-Bold.ttf", "LiberationMono-Bold.ttf", "Menlo.ttc", "consolab.ttf"]

MERCHANTS = [
    ("PIKE PLACE PANTRY", "1501 PIKE PL, SEATTLE WA"),
    ("RAINIER GROCERY CO", "4720 RAINIER AVE S, SEATTLE"),
    ("UDISTRICT NOODLE BAR", "4142 UNIVERSITY WAY NE"),
    ("CAPITOL HILL COFFEE", "912 E PINE ST, SEATTLE WA"),
    ("BALLARD HARDWARE", "5300 BALLARD AVE NW"),
    ("FREMONT FARM STAND", "3410 FREMONT AVE N"),
    ("EMERALD CITY PHARMACY", "200 BROADWAY E, SEATTLE"),
    ("SOUND VIEW MARKET", "88 ALASKAN WAY, SEATTLE WA"),
]
ITEMS = [
    "ORGANIC BANANAS", "OAT MILK 64OZ", "SOURDOUGH LOAF", "FREE RANGE EGGS",
    "BASMATI RICE 2LB", "GREEK YOGURT", "COLD BREW", "AVOCADO", "SPINACH BAG",
    "CHEDDAR BLOCK", "PAD THAI", "SPRING ROLLS", "THAI ICED TEA", "LATTE 16OZ",
    "BLUEBERRY MUFFIN", "AA BATTERIES 8PK", "DUCT TAPE", "LIGHT BULB LED",
    "PAPER TOWELS", "DISH SOAP", "TOOTHPASTE", "VITAMIN C", "GREEN APPLES",
    "SALMON FILLET", "PASTA PENNE", "MARINARA SAUCE", "DARK CHOCOLATE",
    "SPARKLING WATER", "GRANOLA", "HONEY 12OZ", "CHAI CONCENTRATE", "TOFU FIRM",
]


@dataclass
class ReceiptTruth:
    merchant: str
    date: str
    items: list[dict] = field(default_factory=list)
    subtotal: float = 0.0
    tax: float = 0.0
    total: float = 0.0
    corners: list[list[float]] = field(default_factory=list)  # TL, TR, BR, BL in photo px


def _font(names: list[str], size: int) -> ImageFont.FreeTypeFont:
    for d in FONT_DIRS:
        for n in names:
            p = Path(d) / n
            if p.exists():
                return ImageFont.truetype(str(p), size)
    return ImageFont.load_default(size)


def make_receipt_content(rng: random.Random) -> ReceiptTruth:
    merchant, _ = rng.choice(MERCHANTS)
    n = rng.randint(3, 9)
    items = []
    for name in rng.sample(ITEMS, n):
        price = round(rng.choice([rng.uniform(0.5, 9.99), rng.uniform(1, 24.99)]), 2)
        items.append({"name": name, "price": price})
    subtotal = round(sum(i["price"] for i in items), 2)
    tax = round(subtotal * 0.1025, 2)  # Seattle sales tax
    date = f"{rng.randint(1, 12):02d}/{rng.randint(1, 28):02d}/{rng.choice([2025, 2026])}"
    return ReceiptTruth(merchant, date, items, subtotal, tax, round(subtotal + tax, 2))


def render_receipt(truth: ReceiptTruth, rng: random.Random, scale: int = 2) -> np.ndarray:
    """Render the receipt as a flat RGB image of the paper."""
    cols = 32
    fs = 15 * scale
    font, bold = _font(MONO_FONTS, fs), _font(BOLD_FONTS, fs)
    char_w = font.getbbox("M")[2]
    line_h = int(fs * 1.45)
    margin = 18 * scale
    address = dict(MERCHANTS)[truth.merchant]

    def lr(left: str, right: str) -> str:
        return left[: cols - len(right) - 1].ljust(cols - len(right)) + right

    lines: list[tuple[str, str]] = [  # (text, style)
        (truth.merchant.center(cols), "bold"), (address.center(cols), "n"),
        (f"DATE {truth.date}   TIME {rng.randint(7, 21):02d}:{rng.randint(0, 59):02d}".center(cols), "n"),
        ("-" * cols, "n"),
    ]
    lines += [(lr(i["name"], f"{i['price']:.2f}"), "n") for i in truth.items]
    lines += [("-" * cols, "n"), (lr("SUBTOTAL", f"{truth.subtotal:.2f}"), "n"),
              (lr("TAX 10.25%", f"{truth.tax:.2f}"), "n"), (lr("TOTAL", f"{truth.total:.2f}"), "bold"),
              ("", "n"), (rng.choice(["THANK YOU!", "THANKS FOR SHOPPING", "HAVE A GREAT DAY"]).center(cols), "n")]

    w = cols * char_w + 2 * margin
    h = len(lines) * line_h + 2 * margin
    paper_tone = rng.randint(236, 252)
    img = Image.new("RGB", (w, h), (paper_tone, paper_tone, max(paper_tone - rng.randint(0, 10), 0)))
    draw = ImageDraw.Draw(img)
    ink = rng.randint(10, 60)
    for k, (text, style) in enumerate(lines):
        draw.text((margin, margin + k * line_h), text, fill=(ink, ink, ink + 5),
                  font=bold if style == "bold" else font)
    arr = np.asarray(img).astype(np.float32)
    # thermal-paper grain + slight fading
    arr += np.random.default_rng(rng.randint(0, 2**31)).normal(0, 3, arr.shape)
    return np.clip(arr, 0, 255).astype(np.uint8)


def _background(h: int, w: int, rng: random.Random) -> np.ndarray:
    nrng = np.random.default_rng(rng.randint(0, 2**31))
    base = np.array([rng.randint(40, 150), rng.randint(35, 130), rng.randint(25, 110)], np.float32)
    kind = rng.choice(["wood", "fabric", "plain"])
    noise = nrng.normal(0, 1, (h, w)).astype(np.float32)
    if kind == "wood":
        tex = cv2.GaussianBlur(noise, (0, 0), sigmaX=40, sigmaY=2) * 60
    elif kind == "fabric":
        tex = cv2.GaussianBlur(noise, (0, 0), 1.5) * 25
    else:
        tex = cv2.GaussianBlur(noise, (0, 0), 25) * 30
    return np.clip(base[None, None, :] + tex[..., None], 0, 255).astype(np.uint8)


def photograph(paper: np.ndarray, rng: random.Random, difficulty: float = 1.0
               ) -> tuple[np.ndarray, np.ndarray]:
    """Place the paper in a scene with a random camera pose. Returns (photo_bgr, corners)."""
    ph, pw = paper.shape[:2]
    H, W = 1600, 1200
    target_h = rng.uniform(0.65, 0.88) * H
    s = min(target_h / ph, 0.8 * W / pw)
    rect = np.array([[0, 0], [pw * s, 0], [pw * s, ph * s], [0, ph * s]], np.float32)
    rect -= rect.mean(0)
    ang = np.deg2rad(rng.uniform(-14, 14) * difficulty)
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], np.float32)
    quad = rect @ R.T
    jitter = 0.05 * difficulty * max(pw, ph) * s
    quad += np.array([[rng.uniform(-jitter, jitter), rng.uniform(-jitter, jitter)] for _ in range(4)], np.float32)
    # keep inside frame
    quad += np.array([W / 2 + rng.uniform(-60, 60), H / 2 + rng.uniform(-50, 50)], np.float32)
    quad[:, 0] = np.clip(quad[:, 0], 20, W - 20)
    quad[:, 1] = np.clip(quad[:, 1], 20, H - 20)

    src = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], np.float32)
    M = cv2.getPerspectiveTransform(src, quad)
    paper_bgr = cv2.cvtColor(paper, cv2.COLOR_RGB2BGR)
    warped = cv2.warpPerspective(paper_bgr, M, (W, H), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), M, (W, H))
    mask = cv2.GaussianBlur(mask, (3, 3), 0).astype(np.float32)[..., None] / 255

    bg = _background(H, W, rng)
    # soft drop shadow under the paper
    shadow = cv2.GaussianBlur(np.roll(mask[..., 0], (12, 9), (0, 1)), (0, 0), 12)[..., None]
    bg = (bg.astype(np.float32) * (1 - 0.45 * shadow)).clip(0, 255)
    img = warped.astype(np.float32) * mask + bg * (1 - mask)

    # uneven illumination: linear gradient + optional hard shadow (e.g. phone/hand)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    gx, gy = rng.uniform(-1, 1), rng.uniform(-1, 1)
    grad = 1 + 0.25 * difficulty * (gx * (xx / W - 0.5) + gy * (yy / H - 0.5)) * 2
    img *= grad[..., None]
    if rng.random() < 0.5 * difficulty:
        p0 = np.array([rng.uniform(0, W), 0]); p1 = np.array([rng.uniform(0, W), H])
        side = ((xx - p0[0]) * (p1[1] - p0[1]) - (yy - p0[1]) * (p1[0] - p0[0])) > 0
        sh = cv2.GaussianBlur(side.astype(np.float32), (0, 0), 25)
        img *= (1 - rng.uniform(0.15, 0.35) * sh)[..., None]

    sigma = rng.uniform(0, 1.1 * difficulty)
    if sigma > 0.2:
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    img += np.random.default_rng(rng.randint(0, 2**31)).normal(0, 4 * difficulty, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(60, 92)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR), quad


def generate_one(seed: int, difficulty: float = 1.0) -> tuple[np.ndarray, ReceiptTruth]:
    rng = random.Random(seed)
    truth = make_receipt_content(rng)
    paper = render_receipt(truth, rng)
    photo, quad = photograph(paper, rng, difficulty)
    truth.corners = quad.round(1).tolist()
    return photo, truth


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--difficulty", type=float, default=1.0, help="0 = easy, 1 = default, 1.5 = hard")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(args.n):
        photo, truth = generate_one(args.seed * 100_000 + i, args.difficulty)
        cv2.imwrite(str(out / f"receipt_{i:04d}.jpg"), photo)
        (out / f"receipt_{i:04d}.json").write_text(json.dumps(asdict(truth), indent=2))
    print(f"wrote {args.n} receipts to {out}/")


if __name__ == "__main__":
    main()
