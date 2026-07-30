#!/usr/bin/env python3
"""
run_parser_on_eml.py — Parse every .eml file in the EDRM zip and write
each email's extracted metadata to a JSON file.

Output:
    parsed_emails.json       — one JSON array with all results
    parsed_emails_summary.json — stats: counts, fill rates, timing

Usage:
    python run_parser_on_eml.py
    python run_parser_on_eml.py --zip edrm-enron-v2_arnold-j_xml.zip --out results.json
    python run_parser_on_eml.py --limit 100   # only first 100 emails
    python run_parser_on_eml.py --pretty       # pretty-print JSON
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zipfile
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

# ── Import our parser ────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eml_parser as ep

# ── Defaults ─────────────────────────────────────────────────────────────
DEFAULT_ZIP = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "edrm-enron-v2_arnold-j_xml.zip")
DEFAULT_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "parsed_emails.json")
DEFAULT_SUMMARY_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "parsed_emails_summary.json")


# ===========================================================================
#  Core runner
# ===========================================================================

def parse_all_emls(
    zip_path: str,
    out_path: str,
    summary_path: str,
    limit: Optional[int] = None,
    pretty: bool = False,
) -> None:
    """
    Parse every .eml in the zip and write results to JSON.

    Each record in the output array contains:
        _source_zip  : str   — zip filename
        _source_file : str   — entry path inside the zip
        _parse_error : str   — empty on success; error message on failure
        + all fields from eml_parser.parse_eml_bytes()
    """
    if not os.path.exists(zip_path):
        print(f"❌ Zip not found: {zip_path}")
        sys.exit(1)

    print(f"📂 Zip       : {zip_path}")
    print(f"📄 Output    : {out_path}")
    print(f"📊 Summary   : {summary_path}")
    if limit:
        print(f"🔢 Limit     : {limit} emails")
    print()

    results: List[Dict[str, Any]] = []
    errors = 0
    start_time = time.time()

    with zipfile.ZipFile(zip_path, "r") as z:
        all_entries = z.namelist()
        eml_entries = [f for f in all_entries if f.lower().endswith(".eml") and not f.endswith("/")]

        total = len(eml_entries)
        if limit:
            eml_entries = eml_entries[:limit]
        process_count = len(eml_entries)

        print(f"Found {total:,} .eml files. Processing {process_count:,}…\n")

        for idx, entry_name in enumerate(eml_entries, 1):
            # Progress indicator every 500 emails
            if idx == 1 or idx % 500 == 0 or idx == process_count:
                elapsed = time.time() - start_time
                rate = idx / elapsed if elapsed > 0 else 0
                eta = (process_count - idx) / rate if rate > 0 else 0
                print(f"  [{idx:>6}/{process_count}]  {entry_name[:60]:<60}  "
                      f"({rate:.0f} emails/s, ETA {eta:.0f}s)")

            record: Dict[str, Any] = {
                "_source_zip": os.path.basename(zip_path),
                "_source_file": entry_name,
                "_parse_error": "",
            }

            try:
                raw_bytes = z.read(entry_name)
                meta = ep.parse_eml_bytes(raw_bytes)
                record.update(_serialize_metadata(meta))
            except Exception as exc:
                record["_parse_error"] = str(exc)
                errors += 1

            results.append(record)

    elapsed_total = time.time() - start_time
    print(f"\n✅ Parsed {process_count:,} emails in {elapsed_total:.1f}s "
          f"({process_count/elapsed_total:.0f} emails/s)")
    if errors:
        print(f"⚠️  {errors} parse errors (recorded in '_parse_error' field)")

    # ── Write main results JSON ───────────────────────────────────────────
    indent = 2 if pretty else None
    print(f"\n💾 Writing {out_path}…")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=indent, ensure_ascii=False, default=str)
    size_mb = os.path.getsize(out_path) / 1_000_000
    print(f"   Written: {size_mb:.1f} MB  ({len(results):,} records)")

    # ── Write summary JSON ────────────────────────────────────────────────
    summary = _compute_summary(results, elapsed_total, zip_path)
    print(f"\n💾 Writing {summary_path}…")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)

    _print_summary(summary)


def _serialize_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
    """
    Prepare metadata dict for JSON serialisation.
    All values are already JSON-serialisable from eml_parser.py,
    but we add a few convenience flat fields for easy querying.
    """
    out = dict(meta)

    # Convenience: flat sender email (most useful for search/filter)
    out["from_email"] = meta.get("from_", {}).get("email", "")
    out["from_name"] = meta.get("from_", {}).get("display_name", "")

    # Convenience: flat to/cc lists of emails
    out["to_emails"] = [a["email"] for a in meta.get("to", []) if a.get("email")]
    out["to_names"] = [a["display_name"] for a in meta.get("to", []) if a.get("display_name")]
    out["cc_emails"] = [a["email"] for a in meta.get("cc", []) if a.get("email")]

    # Convenience: epoch timestamp as readable datetime
    epoch = meta.get("date", {}).get("epoch", 0)
    out["date_human"] = (
        datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        if epoch else ""
    )

    # Convenience: number of attachments
    out["attachment_count"] = len(meta.get("attachments", []))

    # Convenience: body character count
    out["body_length"] = len(meta.get("body_plain", ""))

    return out


def _compute_summary(
    results: List[Dict[str, Any]],
    elapsed: float,
    zip_path: str,
) -> Dict[str, Any]:
    """Compute aggregate statistics over all parsed emails."""
    n = len(results)
    if n == 0:
        return {"total": 0}

    def _rate(pred) -> float:
        return round(sum(1 for r in results if pred(r)) / n, 4)

    field_fill_rates = {
        "from_name":      _rate(lambda r: bool(r.get("from_name", "").strip())),
        "from_email":     _rate(lambda r: bool(r.get("from_email", "").strip())),
        "to_nonempty":    _rate(lambda r: bool(r.get("to", []))),
        "cc_nonempty":    _rate(lambda r: bool(r.get("cc", []))),
        "subject_nonempty": _rate(lambda r: bool(r.get("subject", "").strip())),
        "date_epoch":     _rate(lambda r: r.get("date", {}).get("epoch", 0) != 0),
        "message_id":     _rate(lambda r: bool(r.get("message_id", "").strip())),
        "x_zlid":         _rate(lambda r: bool(r.get("x_zlid", "").strip())),
        "x_folder":       _rate(lambda r: bool(r.get("x_folder", "").strip())),
        "body_nonempty":  _rate(lambda r: bool(r.get("body_plain", "").strip())),
        "has_attachments": _rate(lambda r: r.get("attachment_count", 0) > 0),
        "parse_success":  _rate(lambda r: not r.get("_parse_error", "")),
    }

    # Count emails per folder
    folder_counts: Dict[str, int] = {}
    for r in results:
        folder = r.get("x_folder", "") or "(none)"
        folder_counts[folder] = folder_counts.get(folder, 0) + 1
    top_folders = sorted(folder_counts.items(), key=lambda x: -x[1])[:10]

    # Date range
    epochs = [r.get("date", {}).get("epoch", 0) for r in results if r.get("date", {}).get("epoch", 0) > 0]
    date_range = {}
    if epochs:
        date_range = {
            "earliest": datetime.fromtimestamp(min(epochs), tz=timezone.utc).strftime("%Y-%m-%d"),
            "latest":   datetime.fromtimestamp(max(epochs), tz=timezone.utc).strftime("%Y-%m-%d"),
        }

    # Attachment stats
    all_attachments = []
    for r in results:
        all_attachments.extend(r.get("attachments", []))
    attachment_types: Dict[str, int] = {}
    for a in all_attachments:
        ct = a.get("content_type", "unknown")
        attachment_types[ct] = attachment_types.get(ct, 0) + 1
    top_attachment_types = sorted(attachment_types.items(), key=lambda x: -x[1])[:10]

    # Subject stats
    empty_subject_count = sum(1 for r in results if not r.get("subject", "").strip())
    re_count = sum(1 for r in results if r.get("subject", "").lower().startswith("re:"))
    fwd_count = sum(1 for r in results if r.get("subject", "").lower().startswith(("fw:", "fwd:")))

    return {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "source_zip": os.path.basename(zip_path),
        "total_emails": n,
        "parse_errors": sum(1 for r in results if r.get("_parse_error")),
        "elapsed_seconds": round(elapsed, 2),
        "emails_per_second": round(n / elapsed, 1) if elapsed > 0 else 0,
        "field_fill_rates": field_fill_rates,
        "date_range": date_range,
        "subject_stats": {
            "empty": empty_subject_count,
            "reply_re": re_count,
            "forward_fw": fwd_count,
        },
        "attachment_stats": {
            "total_attachments": len(all_attachments),
            "emails_with_attachments": sum(1 for r in results if r.get("attachment_count", 0) > 0),
            "top_content_types": dict(top_attachment_types),
        },
        "top_folders": dict(top_folders),
    }


def _print_summary(summary: Dict[str, Any]) -> None:
    n = summary["total_emails"]
    print("\n" + "=" * 60)
    print(f"  PARSE SUMMARY — {n:,} emails")
    print("=" * 60)
    print(f"  Source zip     : {summary['source_zip']}")
    print(f"  Elapsed        : {summary['elapsed_seconds']}s "
          f"({summary['emails_per_second']} emails/s)")
    print(f"  Parse errors   : {summary['parse_errors']}")

    if summary.get("date_range"):
        dr = summary["date_range"]
        print(f"  Date range     : {dr.get('earliest')} → {dr.get('latest')}")

    print()
    print("  Field fill rates:")
    for field, rate in summary["field_fill_rates"].items():
        bar = "█" * int(rate * 30) + "░" * (30 - int(rate * 30))
        print(f"    {field:<22} [{bar}] {rate*100:5.1f}%")

    subj = summary.get("subject_stats", {})
    print()
    print(f"  Subjects       : {subj.get('empty', 0)} empty, "
          f"{subj.get('reply_re', 0)} Re:, "
          f"{subj.get('forward_fw', 0)} Fwd:")

    att = summary.get("attachment_stats", {})
    print(f"  Attachments    : {att.get('total_attachments', 0)} total, "
          f"{att.get('emails_with_attachments', 0)} emails have attachments")

    print()
    print("  Top folders:")
    for folder, count in list(summary.get("top_folders", {}).items())[:5]:
        print(f"    {folder:<30} {count:>6} emails")

    print("=" * 60)


# ===========================================================================
#  CLI
# ===========================================================================

def _parse_args():
    p = argparse.ArgumentParser(
        description="Parse all .eml files from a zip and write metadata to JSON."
    )
    p.add_argument("--zip", default=DEFAULT_ZIP,
                   help=f"Path to the .zip file (default: {os.path.basename(DEFAULT_ZIP)})")
    p.add_argument("--out", default=DEFAULT_OUT,
                   help=f"Output JSON file path (default: parsed_emails.json)")
    p.add_argument("--summary-out", default=DEFAULT_SUMMARY_OUT,
                   help="Output path for summary JSON (default: parsed_emails_summary.json)")
    p.add_argument("--limit", type=int, default=None,
                   help="Only process the first N emails (default: all)")
    p.add_argument("--pretty", action="store_true",
                   help="Pretty-print (indent) the output JSON (larger file)")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    parse_all_emls(
        zip_path=args.zip,
        out_path=args.out,
        summary_path=args.summary_out,
        limit=args.limit,
        pretty=args.pretty,
    )
