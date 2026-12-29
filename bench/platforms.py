import csv, statistics
from pathlib import Path

with Path(__file__).with_suffix(".csv").open(encoding="utf-8") as f:
    data = list(csv.DictReader(f))
for backend in ["M5", "nova15", "Chrome"]:
    rows = [r for r in data if r["backend"] == backend]
    duration = sum(int(r["samples"]) for r in rows) / 24
    total = [float(r["total_ms"]) for r in rows]
    first = [float(r["first_pcm_ms"]) for r in rows]
    print(
        f"{backend} n={len(rows)}, first PCM {statistics.median(first):.2f} ms, whole {statistics.median(total):.2f} ms, {duration / sum(total):.2f}x"
    )
