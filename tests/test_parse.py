from receiptlens.parse import parse_price, parse_receipt

CLEAN = [
    "PIKE PLACE PANTRY",
    "1501 PIKE PL, SEATTLE WA",
    "DATE 12/04/2026 TIME 14:22",
    "OAT MILK 64OZ 5.49",
    "SOURDOUGH LOAF 7.25",
    "AVOCADO 1.99",
    "SUBTOTAL 14.73",
    "TAX 10.25% 1.51",
    "TOTAL 16.24",
    "VISA 16.24",
    "THANK YOU!",
]


def test_parses_clean_receipt():
    r = parse_receipt(CLEAN)
    assert r.merchant == "PIKE PLACE PANTRY"
    assert r.date == "12/04/2026"
    assert [(i.name, i.price) for i in r.items] == [
        ("OAT MILK 64OZ", 5.49), ("SOURDOUGH LOAF", 7.25), ("AVOCADO", 1.99)]
    assert (r.subtotal, r.tax, r.total, r.tax_rate) == (14.73, 1.51, 16.24, 10.25)
    assert r.validated and not r.notes


def test_payment_lines_are_not_items_or_totals():
    r = parse_receipt(CLEAN + ["CASH 20.00", "CHANGE 3.76"])
    assert len(r.items) == 3 and r.total == 16.24


def test_fuzzy_keywords_survive_ocr_noise():
    lines = ["CORNER STORE", "COFFEE 3.00", "SUBT0TAL 3.00", "TAX 0.31", "T0TAL 3.31"]
    r = parse_receipt(lines)
    assert (r.subtotal, r.total) == (3.00, 3.31) and r.validated


def test_price_formats():
    assert parse_price("$12.50") == 12.5
    assert parse_price("4,99") == 4.99
    assert parse_price("1 2.30") == 12.3


def test_recovers_missing_total():
    r = parse_receipt([l for l in CLEAN if not l.startswith(("TOTAL", "VISA"))])
    assert r.total == 16.24 and r.validated
    assert any("total recovered" in n for n in r.notes)


def test_recovers_one_unreadable_item_price():
    lines = [l if not l.startswith("SOURDOUGH") else "SOURDOUGH LOAF ye C4)" for l in CLEAN]
    r = parse_receipt(lines)
    assert [i.price for i in r.items] == [5.49, 7.25, 1.99]
    assert r.validated


def test_single_digit_fix_is_applied_when_unique():
    lines = [l if not l.startswith("SOURDOUGH") else "SOURDOUGH LOAF 7.28" for l in CLEAN]  # 5 read as 8
    r = parse_receipt(lines)
    assert [i.price for i in r.items] == [5.49, 7.25, 1.99]
    assert r.validated and any("single-digit" in n for n in r.notes)


def test_corrects_total_when_items_and_tax_rate_agree():
    lines = [l if not l.startswith("TOTAL") else "TOTAL 76.24" for l in CLEAN]
    r = parse_receipt(lines)
    assert r.total == 16.24 and r.validated


def test_inconsistent_receipt_is_flagged_not_trusted():
    # no single-digit change reconciles 1.00 + 2.00 with 10.00, so nothing is "fixed"
    lines = ["SHOP", "A ITEM 1.00", "B ITEM 2.00", "SUBTOTAL 10.00", "TAX 0.10", "TOTAL 10.10"]
    r = parse_receipt(lines)
    assert not r.validated
    assert r.notes


def test_empty_input():
    r = parse_receipt([])
    assert r.items == [] and r.total is None and not r.validated


def test_merchant_strips_corner_noise():
    assert parse_receipt(["4 CAPITOL HILL COFFEE", "X 1.00"]).merchant == "CAPITOL HILL COFFEE"
    assert parse_receipt(["A STORE NAME", "X 1.00"]).merchant == "A STORE NAME"


def test_date_survives_ocr_confusions():
    for line, want in [("DATE O5/12/2O25 TIME 14:57", "05/12/2025"),
                       ("DATE 05/l2/2025 TIME 14:57", "05/12/2025"),
                       ("DATE 05 /12/ 2025  TIME 14:57", "05/12/2025"),
                       ("DATE 05|12/2025 TIME 14:57", "05/12/2025"),
                       ("DATE 05122025 TIME 14:57", "05/12/2025"),
                       ("DATE 12/04/26", "12/04/2026"),
                       ("DATE 95/12/2025 TIME 14:57", "05/12/2025")]:  # 0 read as 9 (seen in CI)
        assert parse_receipt(["SHOP", line, "X 1.00"]).date == want, line


def test_prices_are_not_mistaken_for_dates():
    assert parse_receipt(["SHOP", "OAT MILK 5.49", "TOTAL 5.49"]).date is None


def test_unrepairable_date_is_not_guessed():
    # month "38": no single confusable-digit swap gives a valid month, so no guess is made
    assert parse_receipt(["SHOP", "DATE 38/12/2025", "X 1.00"]).date is None
