"""Summarise the raw ICLR files in data/raw/ (never reads data/holdout/).

Per year: papers by status, official reviews, reviews per paper, review content
fields, rating and confidence values, and reviews with empty text.
"""

import gzip
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
# Fields whose values average at least this many characters count as free text
# (yes/no answers and titles are shorter). Scale labels such as "4: You are
# confident ..." can be long, so values starting with "<number>:" never count.
TEXT_MIN_MEAN_CHARS = 100
SCALE_LABEL = re.compile(r"^\s*\d+\s*:")


def val(x):
    """API v2 wraps content values as {"value": ...}; API v1 stores them bare."""
    return x.get("value") if isinstance(x, dict) else x


def summarise(path: Path) -> None:
    status_papers = Counter()
    status_reviews = defaultdict(list)  # status -> reviews per paper
    ids = Counter()
    fields = Counter()
    values = defaultdict(Counter)  # field -> value counts, for rating/confidence
    review_lens = []  # per review: field -> stripped length of its string value
    year = None

    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            year = rec["year"]
            status_papers[rec["status"]] += 1
            status_reviews[rec["status"]].append(len(rec["official_reviews"]))
            ids[rec["submission"]["id"]] += 1
            for review in rec["official_reviews"]:
                content = {k: val(v) for k, v in review.get("content", {}).items()}
                fields.update(content.keys())
                for k in ("rating", "recommendation", "confidence"):
                    if k in content:
                        values[k][str(content[k])] += 1
                review_lens.append(
                    {
                        k: len(v.strip())
                        for k, v in content.items()
                        if isinstance(v, str) and not SCALE_LABEL.match(v)
                    }
                )

    total_lens = defaultdict(list)
    for lens in review_lens:
        for k, n in lens.items():
            total_lens[k].append(n)
    text_fields = sorted(
        k for k, ns in total_lens.items() if statistics.mean(ns) >= TEXT_MIN_MEAN_CHARS
    )
    empty = sum(1 for lens in review_lens if not any(lens.get(k) for k in text_fields))

    print(f"\n==================== ICLR {year} ({path.name}) ====================")
    print(f"papers: {sum(status_papers.values())}   duplicate submission ids: "
          f"{sum(1 for n in ids.values() if n > 1)}")
    print(f"\n{'status':<15}{'papers':>8}{'reviews':>9}{'min':>6}{'median':>8}{'max':>6}{'<3 reviews':>12}")
    for status in sorted(status_papers) + ["ALL"]:
        counts = (
            [n for ns in status_reviews.values() for n in ns]
            if status == "ALL"
            else status_reviews[status]
        )
        print(f"{status:<15}{len(counts):>8}{sum(counts):>9}{min(counts):>6}"
              f"{statistics.median(counts):>8g}{max(counts):>6}{sum(n < 3 for n in counts):>12}")

    print(f"\nofficial reviews: {len(review_lens)}")
    print("\nreview content fields (reviews containing each):")
    for k, n in sorted(fields.items()):
        print(f"  {n:>7}  {k}{'   [text]' if k in text_fields else ''}")

    for k in ("rating", "recommendation", "confidence"):
        if k in values:
            print(f"\ndistinct values of '{k}':")
            for v, n in sorted(values[k].items()):
                print(f"  {n:>7}  {v}")

    print(f"\nreviews with empty text (all [text] fields blank): {empty}")


def main() -> None:
    paths = sorted(RAW_DIR.glob("iclr_*.jsonl.gz"))
    if not paths:
        raise SystemExit(f"no files in {RAW_DIR}")
    for path in paths:
        summarise(path)


if __name__ == "__main__":
    main()
