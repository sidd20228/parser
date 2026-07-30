#!/usr/bin/env python3
"""
optimize_parser.py — Iterative Parser Improvement Loop

Runs test_eml_parser.py's coverage scorer, identifies the weakest fields,
applies targeted improvement strategies, and iterates until the score
meets the target threshold or max iterations are reached.

How it works:
  1. Score current parser version against the EDRM zip
  2. Identify lowest-scoring fields from the coverage report
  3. Look up and apply targeted fix strategies for those fields
  4. Re-score → keep improvements, discard regressions
  5. Loop until score ≥ threshold or max_iterations reached
  6. Write final optimization_report.md

Usage:
    python optimize_parser.py
    python optimize_parser.py --threshold 95 --max-iter 15 --n-emails 500
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import time
import zipfile
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

# ── Paths ─────────────────────────────────────────────────────────────────
WORKSPACE = os.path.dirname(os.path.abspath(__file__))
PARSER_FILE = os.path.join(WORKSPACE, "eml_parser.py")
TEST_FILE = os.path.join(WORKSPACE, "test_eml_parser.py")
SCORE_FILE = os.path.join(WORKSPACE, "latest_score.json")
REPORT_FILE = os.path.join(WORKSPACE, "optimization_report.md")
BACKUP_DIR = os.path.join(WORKSPACE, ".parser_backups")
DEFAULT_ZIP = os.path.join(WORKSPACE, "edrm-enron-v2_arnold-j_xml.zip")

# ── Defaults ───────────────────────────────────────────────────────────────
DEFAULT_THRESHOLD = 95.0
DEFAULT_MAX_ITER = 12
DEFAULT_N_EMAILS = 300


# ===========================================================================
#  Scoring
# ===========================================================================

def run_score(n_emails: int, zip_path: str) -> Optional[Dict[str, Any]]:
    """
    Run test_eml_parser.run_coverage_score_from_zip() in a subprocess to get
    a fresh score. Returns the parsed JSON score dict, or None on failure.
    """
    script = textwrap.dedent(f"""
        import sys, json, os
        sys.path.insert(0, {WORKSPACE!r})
        import test_eml_parser as t
        score = t.run_coverage_score_from_zip(zip_path={zip_path!r}, n={n_emails})
        print(json.dumps(score))
    """)
    try:
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True, text=True, timeout=300,
        )
        if result.returncode != 0:
            print(f"  ⚠️  Scorer stderr: {result.stderr[-500:]}")
            return None
        return json.loads(result.stdout.strip())
    except (subprocess.TimeoutExpired, json.JSONDecodeError, Exception) as exc:
        print(f"  ⚠️  Score run failed: {exc}")
        return None


# ===========================================================================
#  Backup / restore
# ===========================================================================

def _ensure_backup_dir():
    os.makedirs(BACKUP_DIR, exist_ok=True)


def backup_parser(iteration: int) -> str:
    _ensure_backup_dir()
    dest = os.path.join(BACKUP_DIR, f"eml_parser_iter_{iteration:02d}.py")
    shutil.copy2(PARSER_FILE, dest)
    return dest


def restore_parser(backup_path: str):
    shutil.copy2(backup_path, PARSER_FILE)


# ===========================================================================
#  Strategy Registry
# ===========================================================================

class Strategy:
    """
    A named improvement strategy that modifies eml_parser.py source code
    to improve a particular metadata field's extraction quality.
    """
    def __init__(self, name: str, target_field: str, description: str,
                 apply_fn: Callable[[str], str]):
        self.name = name
        self.target_field = target_field
        self.description = description
        self.apply_fn = apply_fn  # Takes parser source code str, returns modified str
        self.applied = False

    def apply(self, source: str) -> str:
        return self.apply_fn(source)


# ---------------------------------------------------------------------------
# Strategy: dateutil fallback for date parsing
# ---------------------------------------------------------------------------

_DATEUTIL_FALLBACK_CODE = '''
    # Strategy: python-dateutil fallback (injected by optimizer)
    try:
        from dateutil import parser as _du_parser
        dt = _du_parser.parse(raw_date)
        import datetime as _dt_mod
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=_dt_mod.timezone.utc)
        result["iso8601"] = dt.isoformat()
        result["epoch"] = int(dt.timestamp())
        return result
    except Exception:
        pass
'''

def _apply_dateutil_strategy(source: str) -> str:
    """Add python-dateutil as a fallback in _parse_date."""
    if "python-dateutil fallback" in source:
        return source  # already applied
    # Insert before the final logger.debug line in _parse_date
    target = '    logger.debug(f"Could not parse date: {raw_date!r}")'
    if target not in source:
        return source  # can't find insertion point
    return source.replace(target, _DATEUTIL_FALLBACK_CODE + "\n" + target)


# ---------------------------------------------------------------------------
# Strategy: synthetic Message-ID from X-ZLID / X-SDOC
# ---------------------------------------------------------------------------

_SYNTHETIC_MSGID_CODE = '''
    # Strategy: synthetic Message-ID (injected by optimizer)
    if not message_id:
        zlid = _get("X-ZLID")
        sdoc = _get("X-SDOC")
        if zlid:
            message_id = f"synth-zlid-{zlid}"
        elif sdoc:
            message_id = f"synth-sdoc-{sdoc}"
'''

def _apply_synthetic_msgid(source: str) -> str:
    """Generate synthetic Message-ID from X-ZLID when header is missing."""
    if "synth-zlid" in source:
        return source  # already applied
    target = '    in_reply_to = _get("In-Reply-To").strip("<>")'
    if target not in source:
        return source
    return source.replace(target, _SYNTHETIC_MSGID_CODE + "\n    " + target.lstrip())


# ---------------------------------------------------------------------------
# Strategy: chardet charset detection for body decoding
# ---------------------------------------------------------------------------

_CHARDET_DECODE_CODE = '''
    # Strategy: chardet charset detection (injected by optimizer)
    try:
        import chardet as _chardet
        _detected = _chardet.detect(payload_bytes)
        _detected_enc = (_detected.get("encoding") or "latin-1")
        return payload_bytes.decode(_detected_enc, errors="replace")
    except (ImportError, Exception):
        return payload_bytes.decode("latin-1", errors="replace")
'''

def _apply_chardet_strategy(source: str) -> str:
    """Add chardet-based charset detection as a fallback in _decode_payload."""
    if "chardet charset detection" in source:
        return source
    old = '        except (LookupError, UnicodeDecodeError):\n            return payload_bytes.decode("latin-1", errors="replace")'
    if old not in source:
        return source
    new = '        except (LookupError, UnicodeDecodeError):\n            pass\n' + _CHARDET_DECODE_CODE
    return source.replace(old, new)


# ---------------------------------------------------------------------------
# Strategy: extract From email from X-Folder / body forwarded headers
# ---------------------------------------------------------------------------

_FROM_EMAIL_FALLBACK_CODE = '''
    # Strategy: from-email fallback from body forwarded headers (injected by optimizer)
    if not from_["email"] and final_plain:
        _from_pat = re.search(
            r"From:\s*\S+@\S+",
            final_plain,
            re.IGNORECASE,
        )
        if _from_pat:
            _candidate = _from_pat.group(0).split(":", 1)[-1].strip()
            if "@" in _candidate:
                from_["email"] = _candidate.lower().strip("<>")
'''

def _apply_from_email_fallback(source: str) -> str:
    """Attempt to recover From email from forwarded-header blocks in the body."""
    if "from-email fallback from body" in source:
        return source
    # Insert before the return statement at end of extract_metadata
    target = '    return {\n        "message_id": message_id,'
    if target not in source:
        return source
    return source.replace(target, _FROM_EMAIL_FALLBACK_CODE + "\n    " + target.lstrip())


# ---------------------------------------------------------------------------
# Strategy: recover To from body forwarded-header when missing
# ---------------------------------------------------------------------------

_TO_FALLBACK_CODE = '''
    # Strategy: To-field fallback from forwarded body headers (injected by optimizer)
    if not to and final_plain:
        _to_pat = re.search(
            r"^To:\s*(.+)$",
            final_plain,
            re.IGNORECASE | re.MULTILINE,
        )
        if _to_pat:
            to = ep_parse_address_field_local(_to_pat.group(1).strip())
'''

def _apply_to_fallback(source: str) -> str:
    """Attempt to recover To list from forwarded-header block in body."""
    if "To-field fallback from forwarded" in source:
        return source
    # Add a local alias for _parse_address_field near the From fallback insertion
    target = '    # Strategy: from-email fallback'
    if target not in source:
        # If from-email strategy not applied, find a different anchor
        target2 = '    return {\n        "message_id": message_id,'
        if target2 not in source:
            return source
        alias = "\n    ep_parse_address_field_local = _parse_address_field\n"
        return source.replace(target2, alias + _TO_FALLBACK_CODE + "\n    " + target2.lstrip())
    alias = "\n    ep_parse_address_field_local = _parse_address_field\n"
    return source.replace(target, alias + _TO_FALLBACK_CODE + "\n    " + target)


# ---------------------------------------------------------------------------
# Strategy: strip X-Folder leading backslash more aggressively
# ---------------------------------------------------------------------------

def _apply_xfolder_cleanup(source: str) -> str:
    """More aggressive X-Folder cleaning."""
    if "x_folder_strip_v2" in source:
        return source
    old = '    x_folder = _get("X-Folder").lstrip("\'\\\\\'").strip()'
    new = (
        '    # x_folder_strip_v2\n'
        '    x_folder = re.sub(r"^[\\\\\'\'\"\\\\s]+", "", _get("X-Folder")).strip()'
    )
    if old not in source:
        return source
    return source.replace(old, new)


# ---------------------------------------------------------------------------
# Strategy: handle Windows-1252 / cp1252 as latin-1 alias
# ---------------------------------------------------------------------------

def _apply_cp1252_strategy(source: str) -> str:
    """Map windows-1252 charset to cp1252 explicitly."""
    if "cp1252_fix" in source:
        return source
    old = '        charset = part.get_content_charset() or "latin-1"'
    new = (
        '        # cp1252_fix\n'
        '        _raw_cs = part.get_content_charset() or "latin-1"\n'
        '        charset = "cp1252" if _raw_cs.lower() in ("windows-1252", "x-windows-1252") else _raw_cs'
    )
    return source.replace(old, new) if old in source else source


# ---------------------------------------------------------------------------
# Strategy: recover Subject from forwarded body header block
# ---------------------------------------------------------------------------

_SUBJECT_BODY_RECOVERY = '''
    # Strategy: subject_body_recovery_v1 (injected by optimizer)
    if not subject.strip() and final_plain:
        _subj_pat = re.search(
            r"^Subject:\s*(.+)$",
            final_plain,
            re.IGNORECASE | re.MULTILINE,
        )
        if _subj_pat:
            _recovered = _subj_pat.group(1).strip()
            if _recovered:
                subject = _safe_decode_header(_recovered)
'''

def _apply_subject_body_recovery(source: str) -> str:
    """Recover Subject from forwarded-header block in body when Subject header empty."""
    if "subject_body_recovery_v1" in source:
        return source
    # Insert after the final_plain assignment, before the return statement
    target = '    return {\n        "message_id": message_id,'
    if target not in source:
        return source
    return source.replace(target, _SUBJECT_BODY_RECOVERY + "\n    " + target.lstrip())


# ---------------------------------------------------------------------------
# Strategy: handle missing Subject gracefully (extract from body)
# ---------------------------------------------------------------------------

def _apply_subject_fallback(source: str) -> str:
    """Placeholder: actual subject recovery is in subject_body_recovery strategy."""
    if "subject_fallback_v1" in source:
        return source
    return source  # no-op, use subject_body_recovery instead


# ---------------------------------------------------------------------------
# All strategies in priority order (highest expected impact first)
# ---------------------------------------------------------------------------

STRATEGIES: List[Strategy] = [
    Strategy(
        name="subject_body_recovery",
        target_field="subject_nonempty",
        description="Recover Subject from forwarded-header block in body when Subject header is empty",
        apply_fn=_apply_subject_body_recovery,
    ),
    Strategy(
        name="dateutil_date_fallback",
        target_field="date_epoch",
        description="Add python-dateutil as a robust date parsing fallback",
        apply_fn=_apply_dateutil_strategy,
    ),
    Strategy(
        name="chardet_body_encoding",
        target_field="body_nonempty",
        description="Use chardet to detect body charset when header charset fails",
        apply_fn=_apply_chardet_strategy,
    ),
    Strategy(
        name="synthetic_message_id",
        target_field="message_id",
        description="Generate synthetic Message-ID from X-ZLID/X-SDOC when header missing",
        apply_fn=_apply_synthetic_msgid,
    ),
    Strategy(
        name="from_email_body_fallback",
        target_field="from_email",
        description="Recover From email from forwarded-header block in body text",
        apply_fn=_apply_from_email_fallback,
    ),
    Strategy(
        name="to_field_body_fallback",
        target_field="to_nonempty",
        description="Recover To addresses from forwarded-header block in body text",
        apply_fn=_apply_to_fallback,
    ),
    Strategy(
        name="cp1252_charset_fix",
        target_field="body_nonempty",
        description="Map Windows-1252 charset to cp1252 for correct body decoding",
        apply_fn=_apply_cp1252_strategy,
    ),
    Strategy(
        name="subject_fallback_noop",
        target_field="subject_nonempty",
        description="No-op placeholder (subject recovery handled by subject_body_recovery)",
        apply_fn=_apply_subject_fallback,
    ),
]


# ===========================================================================
#  Iterative Loop
# ===========================================================================

class IterationResult:
    def __init__(self, iteration: int, score: float, strategy_name: str,
                 field_scores: Dict, fill_rates: Dict, accepted: bool):
        self.iteration = iteration
        self.score = score
        self.strategy_name = strategy_name
        self.field_scores = field_scores
        self.fill_rates = fill_rates
        self.accepted = accepted
        self.timestamp = datetime.now().isoformat()


def run_optimizer(
    threshold: float = DEFAULT_THRESHOLD,
    max_iter: int = DEFAULT_MAX_ITER,
    n_emails: int = DEFAULT_N_EMAILS,
    zip_path: str = DEFAULT_ZIP,
) -> List[IterationResult]:
    """
    Main optimization loop.
    """
    print("\n" + "=" * 65)
    print("  EML Parser Iterative Optimizer")
    print(f"  Target score: {threshold}  |  Max iterations: {max_iter}")
    print(f"  Emails per run: {n_emails}  |  Zip: {os.path.basename(zip_path)}")
    print("=" * 65 + "\n")

    if not os.path.exists(zip_path):
        print(f"❌ Zip not found: {zip_path}")
        sys.exit(1)

    _ensure_backup_dir()
    history: List[IterationResult] = []
    applied_strategies: List[str] = []

    # ── Baseline score ─────────────────────────────────────────────────────
    print("📊 Computing baseline score...")
    baseline = run_score(n_emails, zip_path)
    if baseline is None:
        print("❌ Failed to get baseline score. Exiting.")
        sys.exit(1)

    _print_score_summary(0, baseline, "baseline", accepted=True)
    history.append(IterationResult(
        iteration=0,
        score=baseline["total_score"],
        strategy_name="baseline",
        field_scores=baseline["field_scores"],
        fill_rates=baseline["fill_rates"],
        accepted=True,
    ))

    current_score = baseline["total_score"]
    backup_path = backup_parser(0)

    if current_score >= threshold:
        print(f"\n✅ Baseline already meets threshold ({current_score:.1f} ≥ {threshold})!")
        _write_report(history, threshold, applied_strategies)
        return history

    # ── Strategy queue: ordered by lowest fill-rate field first ───────────
    def _pick_next_strategy(current_rates: Dict[str, float]) -> Optional[Strategy]:
        """Pick the unapplied strategy targeting the weakest field."""
        # Sort fields by fill-rate ascending (most broken first)
        sorted_fields = sorted(current_rates.items(), key=lambda x: x[1])
        for field, rate in sorted_fields:
            for s in STRATEGIES:
                if s.target_field == field and not s.applied:
                    return s
        # If no field-specific strategy available, try any unapplied one
        for s in STRATEGIES:
            if not s.applied:
                return s
        return None

    # ── Iteration loop ──────────────────────────────────────────────────────
    for iteration in range(1, max_iter + 1):
        print(f"\n{'─'*65}")
        print(f"  Iteration {iteration}/{max_iter}  |  Current score: {current_score:.1f}")
        print(f"{'─'*65}")

        current_rates = history[-1].fill_rates

        strategy = _pick_next_strategy(current_rates)
        if strategy is None:
            print("  ℹ️  No more strategies to apply. Stopping.")
            break

        print(f"  🔧 Applying strategy: [{strategy.name}]")
        print(f"     {strategy.description}")

        # Read current source
        with open(PARSER_FILE, "r") as f:
            original_source = f.read()

        # Apply the strategy
        try:
            new_source = strategy.apply(original_source)
        except Exception as exc:
            print(f"  ⚠️  Strategy application failed: {exc}. Skipping.")
            strategy.applied = True
            continue

        if new_source == original_source:
            print(f"  ℹ️  Strategy made no changes (may already be applied). Skipping.")
            strategy.applied = True
            continue

        # Write modified parser
        with open(PARSER_FILE, "w") as f:
            f.write(new_source)

        # Score the modified parser
        print(f"  📊 Scoring modified parser...")
        new_score_data = run_score(n_emails, zip_path)

        if new_score_data is None:
            print("  ⚠️  Scoring failed. Reverting.")
            restore_parser(backup_path)
            strategy.applied = True
            history.append(IterationResult(
                iteration=iteration,
                score=current_score,
                strategy_name=strategy.name + " [FAILED]",
                field_scores=history[-1].field_scores,
                fill_rates=history[-1].fill_rates,
                accepted=False,
            ))
            continue

        new_total = new_score_data["total_score"]
        accepted = new_total > current_score - 0.1  # Accept neutral or positive changes

        _print_score_summary(iteration, new_score_data, strategy.name, accepted)

        if accepted:
            print(f"  ✅ Accepted! Score: {current_score:.1f} → {new_total:.1f} (+{new_total - current_score:.2f})")
            current_score = new_total
            backup_path = backup_parser(iteration)
            applied_strategies.append(strategy.name)
        else:
            print(f"  ❌ Rejected (score dropped: {current_score:.1f} → {new_total:.1f}). Reverting.")
            restore_parser(backup_path)

        strategy.applied = True
        history.append(IterationResult(
            iteration=iteration,
            score=new_total if accepted else current_score,
            strategy_name=strategy.name,
            field_scores=new_score_data["field_scores"],
            fill_rates=new_score_data["fill_rates"],
            accepted=accepted,
        ))

        if current_score >= threshold:
            print(f"\n🎉 Target threshold {threshold} reached at iteration {iteration}!")
            break

    # ── Summary ─────────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    final = history[-1]
    print(f"  OPTIMIZATION COMPLETE")
    print(f"  Baseline: {history[0].score:.1f} → Final: {final.score:.1f}")
    delta = final.score - history[0].score
    print(f"  Improvement: +{delta:.1f} points")
    print(f"  Applied strategies: {applied_strategies}")
    if final.score >= threshold:
        print(f"  ✅ TARGET REACHED ({threshold})")
    else:
        print(f"  ⚠️  Target not reached ({final.score:.1f} < {threshold})")
    print("=" * 65)

    _write_report(history, threshold, applied_strategies)
    return history


# ===========================================================================
#  Reporting
# ===========================================================================

def _print_score_summary(iteration: int, score_data: Dict, strategy_name: str, accepted: bool):
    total = score_data["total_score"]
    n = score_data.get("n_emails", "?")
    icon = "✅" if accepted else "❌"
    print(f"\n  {icon} Score after [{strategy_name}]: {total:.1f}/100 (n={n})")
    # Show only changed / low fields
    for field, rate in score_data["fill_rates"].items():
        if rate < 1.0:
            pts = score_data["field_scores"][field]
            max_pts = {"from_email": 15, "to_nonempty": 15, "subject_nonempty": 8,
                       "date_epoch": 15, "date_iso": 5, "message_id": 8,
                       "x_zlid": 8, "x_folder": 4, "body_nonempty": 18, "no_exception": 4}.get(field, 0)
            print(f"    {field:<22} {rate*100:5.1f}%  {pts:.1f}/{max_pts}")


def _write_report(history: List[IterationResult], threshold: float,
                  applied_strategies: List[str]):
    """Write a Markdown optimization report."""
    baseline = history[0]
    final = history[-1]
    delta = final.score - baseline.score
    reached = final.score >= threshold

    lines = [
        "# EML Parser Optimization Report",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Summary",
        "",
        f"| | Score |",
        f"|---|---|",
        f"| **Baseline** | {baseline.score:.1f}/100 |",
        f"| **Final** | {final.score:.1f}/100 |",
        f"| **Improvement** | +{delta:.1f} points |",
        f"| **Target threshold** | {threshold} |",
        f"| **Target reached** | {'✅ Yes' if reached else '❌ No'} |",
        "",
        "## Applied Strategies",
        "",
    ]
    if applied_strategies:
        for s in applied_strategies:
            lines.append(f"- `{s}`")
    else:
        lines.append("_No strategies were applied._")

    lines += [
        "",
        "## Iteration History",
        "",
        "| Iter | Strategy | Score | Accepted |",
        "|---:|---|---:|:---:|",
    ]
    for r in history:
        icon = "✅" if r.accepted else "❌"
        lines.append(f"| {r.iteration} | `{r.strategy_name}` | {r.score:.1f} | {icon} |")

    lines += [
        "",
        "## Final Field Fill Rates",
        "",
        "| Field | Fill Rate | Score (pts) |",
        "|---|---:|---:|",
    ]
    max_pts_map = {
        "from_email": 5, "to_nonempty": 15, "subject_nonempty": 8,
        "date_epoch": 15, "date_iso": 5, "message_id": 8,
        "x_zlid": 8, "x_folder": 4, "body_nonempty": 28, "no_exception": 4,
    }
    for field, rate in final.fill_rates.items():
        pts = final.field_scores.get(field, 0)
        max_pts = max_pts_map.get(field, 0)
        bar = "🟩" * int(rate * 10) + "⬜" * (10 - int(rate * 10))
        lines.append(f"| `{field}` | {bar} {rate*100:.1f}% | {pts:.1f}/{max_pts} |")

    lines += [
        "",
        "## Recommendations",
        "",
    ]
    # Pull recs from last scored result
    for r in history[::-1]:
        # Re-run scorer to get recommendations (already in score JSON usually)
        break
    lines.append("_See `latest_score.json` for field-level improvement suggestions._")

    report = "\n".join(lines)
    with open(REPORT_FILE, "w") as f:
        f.write(report)
    print(f"\n📄 Report written to: {REPORT_FILE}")


# ===========================================================================
#  CLI
# ===========================================================================

def _parse_args():
    p = argparse.ArgumentParser(description="Iterative EML parser optimizer")
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                   help=f"Target coverage score (default: {DEFAULT_THRESHOLD})")
    p.add_argument("--max-iter", type=int, default=DEFAULT_MAX_ITER,
                   help=f"Maximum optimization iterations (default: {DEFAULT_MAX_ITER})")
    p.add_argument("--n-emails", type=int, default=DEFAULT_N_EMAILS,
                   help=f"Emails to sample per score run (default: {DEFAULT_N_EMAILS})")
    p.add_argument("--zip", type=str, default=DEFAULT_ZIP,
                   help=f"Path to the EDRM zip file (default: {DEFAULT_ZIP})")
    p.add_argument("--score-only", action="store_true",
                   help="Only compute and print the current score (no optimization)")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    if args.score_only:
        print(f"Scoring current parser against {args.n_emails} emails...")
        score = run_score(args.n_emails, args.zip)
        if score:
            # Print using test_eml_parser's printer
            sys.path.insert(0, WORKSPACE)
            import test_eml_parser as t
            t._print_score_report(score)
        sys.exit(0)

    run_optimizer(
        threshold=args.threshold,
        max_iter=args.max_iter,
        n_emails=args.n_emails,
        zip_path=args.zip,
    )
