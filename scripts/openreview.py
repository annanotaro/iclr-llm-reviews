"""Download raw ICLR 2018-2027 OpenReview submissions, official reviews,
meta-reviews, and decisions (excluding comments and rebuttals).

Outputs:
- ICLR 2018-2026 -> data/raw/iclr_{year}.jsonl.gz
- ICLR 2027      -> data/holdout/iclr_2027.jsonl.gz

Each line is a JSON object for one submission:
{
    "year": int,
    "api_version": 1 | 2,
    "submission": { ...raw submission note dict (without details)... },
    "official_reviews": [ ...raw Official_Review reply dicts... ],
    "meta_reviews": [ ...raw Meta_Review reply dicts... ],
    "decisions": [ ...raw Decision / Acceptance_Decision reply dicts... ]
}

Resumable: completed years are skipped unless --force is passed.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import openreview
from tqdm import tqdm

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
HOLDOUT_DIR = REPO_ROOT / "data" / "holdout"

V1_YEARS = set(range(2018, 2024))
V2_YEARS = set(range(2024, 2028))
DEFAULT_YEARS = list(range(2018, 2028))

PAGE_SIZE = 200
MAX_RETRIES = 8


def get_clients() -> tuple[openreview.Client, openreview.api.OpenReviewClient]:
    username = os.getenv("OPENREVIEW_USERNAME")
    password = os.getenv("OPENREVIEW_PASSWORD")
    if not username or not password:
        print(
            "ERROR: OPENREVIEW_USERNAME and OPENREVIEW_PASSWORD must be set in .env",
            file=sys.stderr,
        )
        sys.exit(1)

    client_v1 = call_with_retry(
        openreview.Client,
        baseurl="https://api.openreview.net",
        username=username,
        password=password,
    )
    client_v2 = call_with_retry(
        openreview.api.OpenReviewClient,
        baseurl="https://api2.openreview.net",
        username=username,
        password=password,
    )
    return client_v1, client_v2


def call_with_retry(fn, *args, **kwargs):
    """Execute an OpenReview API call with exponential backoff on rate limits / transient errors."""
    delay = 2.0
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            msg = str(exc)
            is_retryable = any(
                token in msg.lower()
                for token in [
                    "429",
                    "ratelimit",
                    "rate limit",
                    "too many requests",
                    "timeout",
                    "timed out",
                    "502",
                    "503",
                    "504",
                    "connection",
                ]
            )
            if not is_retryable or attempt == MAX_RETRIES:
                raise
            wait = min(delay, 120.0)
            print(
                f"  [retry {attempt}/{MAX_RETRIES}] {type(exc).__name__}: {msg[:120]} -> sleeping {wait:.1f}s",
                flush=True,
            )
            time.sleep(wait)
            delay *= 2.0


def classify_reply(reply: dict[str, Any], api_version: int) -> str | None:
    """Return 'official_reviews', 'meta_reviews', 'decisions', or None (skip comments/rebuttals)."""
    if api_version == 1:
        invs = [reply.get("invitation", "")]
    else:
        invs = reply.get("invitations") or []

    suffixes = [inv.split("/-/")[-1] if "/-/" in inv else inv for inv in invs]

    for s in suffixes:
        if "Official_Review" in s:
            return "official_reviews"
    for s in suffixes:
        if "Meta_Review" in s:
            return "meta_reviews"
    for s in suffixes:
        if "Decision" in s:
            return "decisions"
    return None


def note_to_record(note: Any, year: int, api_version: int) -> dict[str, Any]:
    raw_note = note.to_json()
    if getattr(note, "number", None) is not None and "number" not in raw_note:
        raw_note["number"] = note.number
    details = getattr(note, "details", None) or {}
    direct_replies = details.get("directReplies", [])

    buckets: dict[str, list[dict[str, Any]]] = {
        "official_reviews": [],
        "meta_reviews": [],
        "decisions": [],
    }
    for reply in direct_replies:
        category = classify_reply(reply, api_version)
        if category is not None:
            buckets[category].append(reply)

    return {
        "year": year,
        "api_version": api_version,
        "submission": raw_note,
        **buckets,
    }


def output_path_for_year(year: int) -> Path:
    target_dir = HOLDOUT_DIR if year == 2027 else RAW_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir / f"iclr_{year}.jsonl.gz"


def fetch_year(
    year: int,
    client_v1: openreview.Client,
    client_v2: openreview.api.OpenReviewClient,
    force: bool = False,
) -> None:
    out_path = output_path_for_year(year)
    if out_path.exists() and not force:
        print(f"[skip] ICLR {year} already exists at {out_path}", flush=True)
        return

    api_version = 1 if year in V1_YEARS else 2
    if api_version == 1:
        invitation = f"ICLR.cc/{year}/Conference/-/Blind_Submission"
        _, total = call_with_retry(
            client_v1.get_notes, invitation=invitation, limit=1, with_count=True
        )
    else:
        invitation = f"ICLR.cc/{year}/Conference/-/Submission"
        _, total = call_with_retry(
            client_v2.get_notes, invitation=invitation, limit=1, with_count=True
        )

    print(
        f"\n[start] ICLR {year} (API v{api_version}) | {total} submissions -> {out_path}",
        flush=True,
    )

    partial_path = out_path.with_suffix(".gz.partial")
    written = 0
    review_count = 0
    meta_count = 0
    decision_count = 0
    offset = 0

    with gzip.open(partial_path, "wt", encoding="utf-8") as gz_out:
        with tqdm(total=total, desc=f"ICLR {year}", unit="paper") as pbar:
            while offset < total:
                if api_version == 1:
                    batch = call_with_retry(
                        client_v1.get_notes,
                        invitation=invitation,
                        details="directReplies",
                        limit=PAGE_SIZE,
                        offset=offset,
                        sort="number:asc",
                    )
                else:
                    batch = call_with_retry(
                        client_v2.get_notes,
                        invitation=invitation,
                        details="directReplies",
                        limit=PAGE_SIZE,
                        offset=offset,
                        sort="number:asc",
                    )

                if not batch:
                    break

                for note in batch:
                    record = note_to_record(note, year, api_version)
                    gz_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    written += 1
                    review_count += len(record["official_reviews"])
                    meta_count += len(record["meta_reviews"])
                    decision_count += len(record["decisions"])

                offset += len(batch)
                pbar.update(len(batch))
                # Gentle pacing to stay well within OpenReview rate limits
                time.sleep(0.35)

    partial_path.rename(out_path)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"[done] ICLR {year}: {written} papers, {review_count} official reviews, "
        f"{meta_count} meta-reviews, {decision_count} decisions ({size_mb:.1f} MB)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch raw ICLR OpenReview data.")
    parser.add_argument(
        "--years",
        type=int,
        nargs="+",
        default=DEFAULT_YEARS,
        help="Years to fetch (default: 2018..2027)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if output file already exists",
    )
    args = parser.parse_args()

    invalid = [y for y in args.years if y not in (V1_YEARS | V2_YEARS)]
    if invalid:
        print(f"ERROR: unsupported years {invalid} (supported: 2018-2027)", file=sys.stderr)
        sys.exit(1)

    client_v1, client_v2 = get_clients()
    for year in args.years:
        fetch_year(year, client_v1, client_v2, force=args.force)


if __name__ == "__main__":
    main()
