"""Turn OCR text lines into structured receipt data.

The parser is deliberately forgiving of OCR noise:

* keywords (SUBTOTAL, TAX, TOTAL, ...) are matched fuzzily after mapping common
  digit/letter confusions (0->O, 1->I, 5->S ...), so "T0TAL" or "SUBT0TAL" work;
* prices accept "," as the decimal separator and stray "$" / spaces;
* the result is checked for arithmetic consistency (items sum to subtotal,
  subtotal + tax = total) and self-repaired where the evidence is unambiguous:
  - one unreadable summary number is recovered from the other two;
  - one unreadable item price is recovered from the subtotal;
  - if the items confirm the subtotal and the printed tax rate confirms the
    tax, a disagreeing total is corrected (two independent sources agree);
  - if the items do not sum to the subtotal but there is exactly one way to
    fix it by swapping one commonly-confused digit (8<->6, 5<->6, 1<->7, ...)
    in one price, that fix is applied. Ambiguous cases are left flagged.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher

PRICE_RE = re.compile(r"(?P<price>-?\$?\s?\d{1,4}\s?[.,]\s?\d{2})\s*[A-Z|\])]?\s*$")
TAX_RATE_RE = re.compile(r"(\d{1,2}(?:[.,]\d{1,3})?)\s?%")
DATE_RE = re.compile(r"\b(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})\b")
# loose form used after OCR clean-up: tolerates spaces and odd separators ("05 /12/2025", "05|12/2025")
LOOSE_DATE_RE = re.compile(r"(?<!\d)(\d{1,2})\s?[/\-.|,]\s?(\d{1,2})\s?[/\-.|,]\s?(\d{4}|\d{2})(?!\d)")
DIGIT_FIX = str.maketrans({"O": "0", "o": "0", "D": "0", "Q": "0", "I": "1", "l": "1", "i": "1",
                           "S": "5", "s": "5", "B": "8", "Z": "2", "z": "2", "G": "6", "g": "9"})
LETTER_FIX = str.maketrans({"0": "O", "1": "I", "5": "S", "8": "B", "|": "I", "$": "S"})

SUMMARY_KEYS = {
    "subtotal": ["SUBTOTAL", "SUB TOTAL", "SUB-TOTAL"],
    "tax": ["TAX", "SALES TAX", "VAT", "GST"],
    "total": ["TOTAL", "AMOUNT DUE", "BALANCE DUE", "GRAND TOTAL"],
}
IGNORE_KEYS = ["CHANGE", "CASH", "VISA", "MASTERCARD", "DEBIT", "CREDIT", "TIP", "TENDER"]


@dataclass
class LineItem:
    name: str
    price: float | None  # None = price present on the receipt but unreadable


@dataclass
class Receipt:
    merchant: str | None = None
    date: str | None = None
    items: list[LineItem] = field(default_factory=list)
    subtotal: float | None = None
    tax: float | None = None
    total: float | None = None
    tax_rate: float | None = None  # percent, if printed on the receipt
    validated: bool = False  # arithmetic checks out
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def parse_price(raw: str) -> float:
    s = raw.replace("$", "").replace(" ", "").replace(",", ".")
    return round(float(s), 2)


def _keyword(label: str) -> str | None:
    """Return 'subtotal' / 'tax' / 'total' / 'ignore' if `label` looks like one."""
    norm = re.sub(r"[^A-Z ]", "", label.upper().translate(LETTER_FIX)).strip()
    if not norm:
        return None
    first = norm.split()[0]
    best, best_r = None, 0.0
    for kind, keys in [*SUMMARY_KEYS.items(), ("ignore", IGNORE_KEYS)]:
        for key in keys:
            # compare against the whole label and its first word, e.g. "TAX 10.25"
            r = max(SequenceMatcher(None, norm, key).ratio(), SequenceMatcher(None, first, key).ratio())
            if r > best_r:
                best, best_r = kind, r
    if best == "total" and "SUB" in norm.replace(" ", "")[:4]:
        best = "subtotal"
    return best if best_r >= 0.8 else None


def _valid_date(mm: str, dd: str, yy: str) -> str | None:
    yy = yy if len(yy) == 4 else f"20{yy}"
    if 1 <= int(mm) <= 12 and 1 <= int(dd) <= 31 and 1990 <= int(yy) <= 2099:
        return f"{int(mm):02d}/{int(dd):02d}/{yy}"
    return None


def _repair_date(mm: str, dd: str, yy: str) -> str | None:
    candidates = set()
    for part in ("mm", "dd"):
        val = mm if part == "mm" else dd
        for k, ch in enumerate(val):
            for alt in CONFUSABLE.get(ch, ""):
                new = val[:k] + alt + val[k + 1:]
                d = _valid_date(new, dd, yy) if part == "mm" else _valid_date(mm, new, yy)
                if d:
                    candidates.add(d)
    return candidates.pop() if len(candidates) == 1 else None


def _find_date(lines: list[str]) -> str | None:
    """Find a MM/DD/YYYY date, tolerating common OCR confusions inside the date token.

    Pass 1 looks for a clean date. Pass 1b repairs an impossible date when a
    single confusable-digit swap gives exactly one valid date. Pass 2 repairs letter-for-digit swaps
    ("O5/12/2O25", "05/l2/2025") in tokens that already look date-like, and
    accepts sloppy separators. Pass 3 handles a "DATE" line whose separators
    were lost entirely ("DATE 05122025").
    """
    for l in lines:
        for m in DATE_RE.finditer(l):
            if d := _valid_date(*m.groups()):
                return d
    # an impossible date ("95/12/2025"): accept it only if exactly one
    # commonly-confused digit swap in the month or day makes it valid (9 -> 0 here)
    for l in lines:
        for m in DATE_RE.finditer(l):
            if d := _repair_date(*m.groups()):
                return d
    for l in lines:
        fixed = re.sub(r"\S*[\d/][\S]*", lambda t: t.group(0).translate(DIGIT_FIX)
                       if sum(c.isdigit() for c in t.group(0)) >= 3 else t.group(0), l)
        for m in LOOSE_DATE_RE.finditer(fixed):
            if d := _valid_date(*m.groups()):
                return d
    for l in lines:
        if _keyword_match(l, "DATE"):
            rest = l.split(maxsplit=1)[1] if len(l.split()) > 1 else ""
            digits = re.sub(r"\D", "", rest.split("TIME")[0].translate(DIGIT_FIX))
            if len(digits) == 8 and (d := _valid_date(digits[:2], digits[2:4], digits[4:])):
                return d
    return None


def _keyword_match(line: str, key: str) -> bool:
    first = line.upper().split()[0] if line.split() else ""
    return SequenceMatcher(None, first.translate(LETTER_FIX), key).ratio() >= 0.75


def _clean_name(name: str) -> str:
    name = re.sub(r"\s{2,}", " ", name).strip(" .:-_*")
    return name


def parse_receipt(lines: list[str]) -> Receipt:
    r = Receipt()
    text_lines = [l.strip() for l in lines if l.strip()]

    # merchant: first line with mostly letters (receipts lead with the store name)
    for l in text_lines[:4]:
        letters = sum(c.isalpha() for c in l)
        if letters >= 4 and letters / max(len(l.replace(" ", "")), 1) > 0.7:
            # drop isolated 1-char noise tokens at the edges (corner artefacts): "4 CAPITOL HILL"
            toks = l.split()
            while len(toks) > 1 and len(toks[0]) == 1 and toks[0] not in "AI&":
                toks.pop(0)
            while len(toks) > 1 and len(toks[-1]) == 1 and not toks[-1].isalpha():
                toks.pop()
            r.merchant = _clean_name(" ".join(toks))
            break

    r.date = _find_date(text_lines)

    # rows after the header (merchant / address / date) and before the totals
    header_end = next((k for k, l in enumerate(text_lines) if _find_date([l])), min(2, len(text_lines) - 1))
    seen_summary = False
    for k, l in enumerate(text_lines):
        m = PRICE_RE.search(l)
        label = l[: m.start()].strip() if m else l
        kind = _keyword(label)
        if kind in ("subtotal", "tax", "total", "ignore"):
            seen_summary = True
        if kind == "tax":
            rate = TAX_RATE_RE.search(label)
            if rate and r.tax_rate is None:
                r.tax_rate = float(rate.group(1).replace(",", "."))
        if not m:
            # an item row whose price could not be read: keep it so the
            # reconciliation step can recover the price from the subtotal
            if (not seen_summary and k > header_end and len(l.split()) >= 2
                    and sum(c.isalpha() for c in l) >= 3 and kind is None):
                name = re.sub(r"\s+\S*[^A-Za-z\s]\S*$", "", l) or l
                r.items.append(LineItem(_clean_name(name), None))
            continue
        try:
            price = parse_price(m.group("price"))
        except ValueError:
            continue
        if kind in ("subtotal", "tax", "total"):
            if getattr(r, kind) is None:
                setattr(r, kind, price)
        elif kind is None and not seen_summary and sum(c.isalpha() for c in label) >= 2 and _find_date([l]) is None:
            r.items.append(LineItem(_clean_name(label), price))

    _reconcile(r)
    return r


# digit pairs Tesseract commonly confuses on thermal-printer fonts
CONFUSABLE = {"0": "689", "1": "47", "2": "7", "3": "589", "4": "19", "5": "368",
              "6": "0589", "7": "12", "8": "03569", "9": "0358"}


def _digit_fix(items: list[LineItem], target: float) -> tuple[LineItem, float] | None:
    """Unique single-confusable-digit change to one price that makes items sum to target."""
    total = sum(i.price for i in items)
    fixes = []
    for it in items:
        s = f"{it.price:.2f}"
        for k, ch in enumerate(s):
            for alt in CONFUSABLE.get(ch, ""):
                cand = float(s[:k] + alt + s[k + 1:])
                if _close(total - it.price + cand, target):
                    fixes.append((it, cand))
    return fixes[0] if len(fixes) == 1 else None


def _close(a: float, b: float) -> bool:
    return abs(a - b) < 0.005


def _reconcile(r: Receipt) -> None:
    known = [i.price for i in r.items if i.price is not None]
    missing = [i for i in r.items if i.price is None]

    # 1. one unreadable summary number <- the other two
    if r.subtotal is None and r.tax is not None and r.total is not None:
        r.subtotal = round(r.total - r.tax, 2)
        r.notes.append("subtotal recovered from total - tax")
    if r.total is None and r.subtotal is not None and r.tax is not None:
        r.total = round(r.subtotal + r.tax, 2)
        r.notes.append("total recovered from subtotal + tax")
    if r.tax is None and r.subtotal is not None and r.total is not None:
        r.tax = round(r.total - r.subtotal, 2)
        r.notes.append("tax recovered from total - subtotal")

    # 2. one unreadable item price <- subtotal
    if len(missing) == 1 and r.subtotal is not None:
        guess = round(r.subtotal - sum(known), 2)
        if guess > 0:
            missing[0].price = guess
            r.notes.append(f"price of '{missing[0].name}' recovered from subtotal")
    r.items = [i for i in r.items if i.price is not None]
    item_sum = round(sum(i.price for i in r.items), 2)

    # 3. items vs subtotal disagree
    if r.subtotal is not None and r.items and not _close(item_sum, r.subtotal):
        if None not in (r.tax, r.total) and _close(item_sum + r.tax, r.total) \
                and not _close(r.subtotal + r.tax, r.total):
            # items + tax = total: the subtotal itself was misread
            r.notes.append(f"subtotal corrected from {r.subtotal:.2f} (items + tax = total)")
            r.subtotal = item_sum
        else:
            fix = _digit_fix(r.items, r.subtotal)
            if fix:
                it, new_price = fix
                r.notes.append(f"price of '{it.name}' corrected {it.price:.2f} -> {new_price:.2f} (single-digit OCR fix)")
                it.price = new_price
        item_sum = round(sum(i.price for i in r.items), 2)

    # 4. disagreeing total, when items confirm the subtotal and the printed rate confirms the tax
    items_ok = r.subtotal is not None and bool(r.items) and _close(item_sum, r.subtotal)
    if items_ok and None not in (r.tax, r.total) and not _close(r.subtotal + r.tax, r.total):
        rate_ok = r.tax_rate is not None and _close(round(r.subtotal * r.tax_rate / 100, 2), r.tax)
        if rate_ok:
            r.notes.append(f"total corrected from {r.total:.2f} (items, subtotal and tax rate agree)")
            r.total = round(r.subtotal + r.tax, 2)
        elif r.tax_rate is not None and _close(round(r.subtotal * r.tax_rate / 100, 2), r.total - r.subtotal):
            r.notes.append(f"tax corrected from {r.tax:.2f} (items, subtotal, rate and total agree)")
            r.tax = round(r.total - r.subtotal, 2)

    checks = []
    if r.subtotal is not None and r.items:
        checks.append(_close(item_sum, r.subtotal))
        if not checks[-1]:
            r.notes.append(f"items sum to {item_sum:.2f}, subtotal says {r.subtotal:.2f}")
    if None not in (r.subtotal, r.tax, r.total):
        checks.append(_close(r.subtotal + r.tax, r.total))
        if not checks[-1]:
            r.notes.append("subtotal + tax != total")
    r.validated = bool(checks) and all(checks)
