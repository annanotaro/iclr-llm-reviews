"""Build the paper and review tables from data/raw/ (never reads data/holdout/).

Writes to data/processed/:
- papers.parquet: one row per submission, all statuses.
- reviews.parquet: one row per official review, all statuses, short reviews kept;
  one review per reviewer and paper (the one created last).

Before writing, prints a per-year check table and asserts the paper and review
counts of the full scrape recorded in analysis_log.md.
"""

import gzip
import json
import re
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
OUT_DIR = REPO_ROOT / "data" / "processed"

# Free-text review fields per year, joined in this order. Ethics fields and the title are left out.
TEXT_FIELDS = {
    **dict.fromkeys(range(2018, 2022), ["review"]),
    2022: ["summary_of_the_paper", "main_review", "summary_of_the_review"],
    2023: [
        "summary_of_the_paper",
        "strength_and_weaknesses",
        "clarity,_quality,_novelty_and_reproducibility",
        "summary_of_the_review",
    ],
    **dict.fromkeys(range(2024, 2027), ["summary", "strengths", "weaknesses", "questions"]),
}
# The rating is called "recommendation" in 2022-2023 and "rating" in all other years.
RATING_FIELD = {2022: "recommendation", 2023: "recommendation"}
# Submission field with the paper's subject area (2023 asks for the "closest area").
AREA_FIELD = {
    2023: "Please_choose_the_closest_area_that_your_submission_falls_into",
    **dict.fromkeys(range(2024, 2027), "primary_area"),
}
# Papers and official reviews per year in the full scrape (analysis_log.md, 24 Dec 2026).
EXPECTED_COUNTS = {
    2018: (1018, 2930),
    2019: (1579, 4764),
    2020: (2594, 7775),
    2021: (3014, 11508),
    2022: (3422, 13161),
    2023: (4955, 18575),
    2024: (7404, 28028),
    2025: (11672, 46748),
    2026: (19814, 75859),
}
LEADING_INT = re.compile(r"\s*(\d+)")


def val(x):
    """API v2 wraps content values as {"value": ...}; API v1 stores them bare."""
    return x.get("value") if isinstance(x, dict) else x


def leading_int(x):
    """Leading integer of a rating or confidence value: 6, "6" and "6: Weak Accept" all give 6."""
    if x is None:
        return None
    if isinstance(x, int):
        return x
    m = LEADING_INT.match(str(x))
    assert m, f"no leading integer in {x!r}"
    return int(m.group(1))


def check_leading_int() -> None:
    examples = [
        ("10: Top 5% of accepted papers, seminal paper", 10),  # 2018, 2019, 2021: 1-10
        ("1: Trivial or wrong", 1),
        ("6: Weak Accept", 6),  # 2020: 1/3/6/8
        ("1: Reject", 1),
        ("8: accept, good paper", 8),  # 2022-2024: 1/3/5/6/8/10
        ("10: strong accept, should be highlighted at the conference", 10),
        (6, 6),  # 2025: bare integers
        ("6", 6),
        (0, 0),  # 2026: 0/2/4/6/8/10
        (10, 10),
        ("4: You are confident in your assessment, but not absolutely certain.", 4),  # confidence
        (None, None),  # no confidence field (2020)
    ]
    for raw, expected in examples:
        assert leading_int(raw) == expected, (raw, leading_int(raw))


def decision_raw(rec):
    """Decision label as stored: the decision note, or in 2019 (no decision notes) the meta-review recommendation."""
    assert len(rec["decisions"]) <= 1, rec["submission"]["id"]
    if rec["decisions"]:
        return val(rec["decisions"][0]["content"]["decision"])
    if rec["year"] == 2019 and rec["meta_reviews"]:
        (meta,) = rec["meta_reviews"]
        return val(meta["content"]["recommendation"])
    return None


def normalise_decision(status, raw):
    """(decision, accept_tier). A withdrawn or desk-rejected status overrides any decision note."""
    if status != "active":
        return status, None
    if raw is None:
        return None, None
    if raw.startswith("Accept"):
        # "Accept (Oral)" -> "oral", "Accept: notable-top-5%" -> "notable-top-5%"
        return "accept", raw[len("Accept"):].strip(" :()").lower()
    # ICLR 2018 "Invite to Workshop Track" is a rejection from the main conference
    assert raw in ("Reject", "Invite to Workshop Track"), raw
    return "reject", None


def read_year(path: Path, papers: list, reviews: list) -> None:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            year, status, sub = rec["year"], rec["status"], rec["submission"]
            content = sub["content"]
            # ICLR 2018 withdrew some papers in place: they stayed in Blind_Submission with this flag
            if val(content.get("withdrawal")) == "Confirmed":
                status = "withdrawn"
            raw = decision_raw(rec)
            decision, tier = normalise_decision(status, raw)
            papers.append(
                {
                    "year": year,
                    "paper_id": sub["id"],
                    "number": sub["number"],
                    "status": status,
                    "decision_raw": raw,
                    "decision": decision,
                    "accept_tier": tier,
                    "title": val(content.get("title")),
                    "abstract": val(content.get("abstract")),
                    "keywords": val(content.get("keywords")),
                    "primary_area": val(content.get(AREA_FIELD[year])) if year in AREA_FIELD else None,
                }
            )
            for review in rec["official_reviews"]:
                rc = {k: val(v) for k, v in review["content"].items()}
                missing = [k for k in TEXT_FIELDS[year] if k not in rc]
                assert not missing, f"ICLR {year} review {review['id']}: missing text fields {missing}"
                rating_field = RATING_FIELD.get(year, "rating")
                assert rating_field in rc, f"ICLR {year} review {review['id']}: no {rating_field}"
                (signature,) = review["signatures"]
                parts = [rc[k].strip() for k in TEXT_FIELDS[year]]
                text = "\n\n".join(p for p in parts if p)
                reviews.append(
                    {
                        "year": year,
                        "paper_id": sub["id"],
                        "review_id": review["id"],
                        "signature": signature,
                        "status": status,
                        "text": text,
                        "n_words": len(text.split()),
                        "rating": leading_int(rc[rating_field]),
                        "confidence": leading_int(rc.get("confidence")),
                        # cdate: creation; tmdate: last modification (v1 reviews have no mdate before 2022)
                        "created": review["cdate"],
                        "modified": review["tmdate"],
                    }
                )


def check(papers: pd.DataFrame, reviews: pd.DataFrame, scraped: pd.Series) -> None:
    """scraped: official reviews per year before duplicates were removed."""
    by_year = reviews.groupby("year")
    table = pd.crosstab(papers["year"], papers["status"])
    table.insert(0, "papers", papers.groupby("year").size())
    table["reviews"] = by_year.size()
    table["duplicates_removed"] = scraped - table["reviews"]
    table["median_words"] = by_year["n_words"].median()
    table["rating_range"] = by_year["rating"].min().astype(str) + "-" + by_year["rating"].max().astype(str)
    table["confidence_missing"] = by_year["confidence"].apply(lambda s: s.isna().mean()).round(3)
    print(table.to_string())

    assert sorted(table.index) == sorted(EXPECTED_COUNTS), sorted(table.index)
    for year, (n_papers, n_reviews) in EXPECTED_COUNTS.items():
        got = (table.loc[year, "papers"], scraped[year])
        assert got == (n_papers, n_reviews), f"ICLR {year}: {got} != {(n_papers, n_reviews)}"
    assert papers["paper_id"].is_unique and reviews["review_id"].is_unique
    assert (papers.groupby("year")["n_reviews"].sum() == table["reviews"]).all()


def main() -> None:
    check_leading_int()
    paths = sorted(RAW_DIR.glob("iclr_*.jsonl.gz"))
    if not paths:
        raise SystemExit(f"no files in {RAW_DIR}")
    papers, reviews = [], []
    for path in paths:
        read_year(path, papers, reviews)
    papers = pd.DataFrame(papers)
    reviews = pd.DataFrame(reviews)
    scraped = reviews.groupby("year").size()

    # One official review per reviewer and paper: keep the one created last
    reviews = (
        reviews.sort_values(["created", "review_id"])
        .drop_duplicates(["paper_id", "signature"], keep="last")
        .sort_index()
        .reset_index(drop=True)
    )
    papers["n_reviews"] = papers["paper_id"].map(reviews["paper_id"].value_counts()).fillna(0).astype(int)

    reviews["confidence"] = reviews["confidence"].astype("Int64")
    by_year = reviews.groupby("year")["rating"]
    reviews["rating_z"] = (reviews["rating"] - by_year.transform("mean")) / by_year.transform("std")
    for col in ("created", "modified"):
        reviews[col] = pd.to_datetime(reviews[col], unit="ms", utc=True)
    reviews = reviews[
        ["year", "paper_id", "review_id", "signature", "status", "text", "n_words",
         "rating", "rating_z", "confidence", "created", "modified"]
    ]

    check(papers, reviews, scraped)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    papers.to_parquet(OUT_DIR / "papers.parquet", index=False)
    reviews.to_parquet(OUT_DIR / "reviews.parquet", index=False)
    print(f"\nwrote {len(papers)} papers and {len(reviews)} reviews to {OUT_DIR}")


if __name__ == "__main__":
    main()
