# Benchmark (100 synthetic receipts per setting, seed 7)


## Standard photos (difficulty 1.0)

| Pipeline | Total acc. | Item F1 | Fully correct | Validated -> correct | Median time |
|---|---|---|---|---|---|
| Raw photo -> OCR | 0.0% | 0.0% | 0.0% | - | 256 ms |
| + detection & rectification | 67.0% | 65.7% | 16.0% | 46.9% | 395 ms |
| + illumination flattening | 90.0% | 90.9% | 70.0% | 88.6% | 1439 ms |
| + price re-read (full pipeline) | 97.0% | 96.5% | 90.0% | 98.9% | 1574 ms |

Detection IoU 0.984 · merchant 99.0% · date 100.0% · validated 91.0% of receipts


## Hard photos (difficulty 1.5)

| Pipeline | Total acc. | Item F1 | Fully correct | Validated -> correct | Median time |
|---|---|---|---|---|---|
| Raw photo -> OCR | 0.0% | 0.0% | 0.0% | - | 228 ms |
| + detection & rectification | 48.0% | 51.5% | 10.0% | 45.5% | 355 ms |
| + illumination flattening | 86.0% | 85.9% | 63.0% | 88.7% | 1386 ms |
| + price re-read (full pipeline) | 99.0% | 94.2% | 76.0% | 94.9% | 1693 ms |

Detection IoU 0.980 · merchant 100.0% · date 100.0% · validated 79.0% of receipts
