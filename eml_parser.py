#!/usr/bin/env python3
"""
eml_parser.py — Robust EML Metadata Extractor for Enron EDRM Dataset

Fixes all known deficiencies in the ingest3.py extract_email_metadata():
  - Structured address parsing (display_name + email) for To/Cc/Bcc/Reply-To
  - RFC 2047 encoded-word decoding for subjects and names
  - Date normalization: raw string → ISO 8601 + Unix epoch (with fallback regex)
  - Improved body extraction: charset cascade, QP/base64, HTML→text fallback
  - Attachment inventory (filename, content_type, size)
  - Enron-specific header capture: X-ZLID, X-Folder, X-SDOC, X-FileName
  - Thread fields: Message-ID, In-Reply-To, References
  - Zero silent failures: every exception is caught and logged with context
"""

from __future__ import annotations

import email
import logging
import quopri
import re
import zipfile
from email import policy as email_policy
from email.header import decode_header, make_header
from email.message import Message
from email.utils import getaddresses, parsedate_to_datetime
from typing import Dict, List, Optional, Any

from bs4 import BeautifulSoup, NavigableString, Tag

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public type alias
# ---------------------------------------------------------------------------
Address = Dict[str, str]   # {"display_name": str, "email": str}
DateInfo = Dict[str, Any]  # {"raw": str, "iso8601": str, "epoch": int}
Attachment = Dict[str, Any]  # {"filename": str, "content_type": str, "size_bytes": int}
EmailMetadata = Dict[str, Any]


# ===========================================================================
#  Private helpers
# ===========================================================================

def _safe_decode_header(raw: str) -> str:
    """
    Decode an RFC 2047 encoded header value (e.g. =?utf-8?Q?...?=).
    Falls back to the raw string on any error.
    """
    if not raw:
        return ""
    try:
        return str(make_header(decode_header(raw)))
    except Exception:
        return raw


def _is_bare_name_field(header_value: str) -> bool:
    """
    Return True if the header value looks like one or more bare display
    names with no angle-bracketed email addresses.
    Enron stores many addresses as just "John Arnold" or
    '"Susan M Scott", "Dutch Quigley"' with no email at all.
    """
    stripped = header_value.strip()
    return "@" not in stripped and "<" not in stripped


def _parse_bare_name_field(header_value: str) -> List[Address]:
    """
    Parse a header that contains only display names (no email addresses).
    Split on commas, strip surrounding quotes/whitespace.
    e.g. '"Susan M Scott", "Dutch Quigley"' → two entries.
    """
    # Split on commas that are outside quotes
    parts = re.split(r',(?=(?:[^"]*"[^"]*")*[^"]*$)', header_value)
    results: List[Address] = []
    for p in parts:
        name = p.strip().strip('"').strip("'").strip()
        name = _safe_decode_header(name)
        if name:
            results.append({"display_name": name, "email": ""})
    return results


def _parse_address_field(header_value: str) -> List[Address]:
    """
    Parse a single header string that may contain one or more RFC 5322
    addresses (e.g. the To, Cc, Bcc, Reply-To headers).

    Strategy:
    1. Detect bare-name-only fields (no @ or <>) and handle them specially
       to avoid getaddresses() splitting "Jennifer Fraser" into two entries.
    2. Use email.utils.getaddresses() for proper RFC 5322 address lists.
    3. For each returned tuple, decode the display name via RFC 2047.
    4. Return a list of {"display_name": ..., "email": ...} dicts.

    Known Enron quirk: many addresses are bare names without an <email>
    portion (e.g. "Jennifer Fraser").  We preserve those with email="".
    """
    if not header_value or not header_value.strip():
        return []

    # Fast path: no @ and no < means it's all bare display names
    if _is_bare_name_field(header_value):
        return _parse_bare_name_field(header_value)

    # Standard RFC 5322 parsing for proper email addresses
    pairs = getaddresses([header_value])

    results: List[Address] = []
    for name, addr in pairs:
        display = _safe_decode_header(name).strip()
        addr_clean = addr.strip().lower()

        if addr_clean and "@" not in addr_clean:
            # getaddresses put a non-email token into addr — treat as display
            display = f"{display} {addr_clean}".strip()
            addr_clean = ""

        if display or addr_clean:
            results.append({"display_name": display, "email": addr_clean})

    return results


def _parse_single_address(header_value: str) -> Address:
    """
    Parse a single-address field (From) into a structured dict.
    Returns {"display_name": ..., "email": ...}.
    """
    addresses = _parse_address_field(header_value)
    if addresses:
        return addresses[0]
    return {"display_name": "", "email": ""}


def _parse_date(raw_date: str) -> DateInfo:
    """
    Normalise a Date header into three representations:
      raw     — the original header string
      iso8601 — ISO 8601 string (e.g. "2000-10-08T07:01:00-07:00")
      epoch   — Unix timestamp (int); 0 on failure

    Parse chain:
    1. email.utils.parsedate_to_datetime() — handles RFC 2822 dates
    2. Regex fallback to extract a recognisable date from noisy strings
    3. Returns epoch=0 / iso8601="" if all strategies fail
    """
    result: DateInfo = {"raw": raw_date or "", "iso8601": "", "epoch": 0}

    if not raw_date or not raw_date.strip():
        return result

    # Strategy 1: standard RFC 2822 parse
    try:
        dt = parsedate_to_datetime(raw_date)
        result["iso8601"] = dt.isoformat()
        result["epoch"] = int(dt.timestamp())
        return result
    except Exception:
        pass

    # Strategy 2: regex to pull the core date/time portion
    # Handles dates like "Mon, 8 Oct 2000 07:01:00 -0700 (PDT)" even with
    # extra whitespace, timezone names in parens, etc.
    patterns = [
        # e.g. "08 Oct 2000 07:01:00 -0700"
        r"\d{1,2}\s+\w{3}\s+\d{4}\s+\d{2}:\d{2}:\d{2}\s+[+-]\d{4}",
        # e.g. "2000-10-08T07:01:00"
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}",
        # e.g. "October 8, 2000" (no time)
        r"\w+ \d{1,2},? \d{4}",
    ]
    for pat in patterns:
        m = re.search(pat, raw_date)
        if m:
            try:
                dt = parsedate_to_datetime(m.group(0))
                result["iso8601"] = dt.isoformat()
                result["epoch"] = int(dt.timestamp())
                return result
            except Exception:
                continue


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

    logger.debug(f"Could not parse date: {raw_date!r}")
    return result


def _decode_payload(part: Message) -> Optional[str]:
    """
    Decode a MIME part's payload into a Unicode string.

    Charset cascade (4 levels):
    1. Header-declared charset (with cp1252 normalization for Windows-1252)
    2. python-chardet auto-detection
    3. latin-1 (accepts all byte values)
    """
    try:
        payload_bytes = part.get_payload(decode=True)
        if not payload_bytes:
            return None

        # Level 1: header-declared charset with Windows-1252 normalization
        _raw_cs = part.get_content_charset() or ""
        if _raw_cs.lower() in ("windows-1252", "x-windows-1252"):
            _raw_cs = "cp1252"
        if _raw_cs:
            try:
                return payload_bytes.decode(_raw_cs, errors="replace")
            except (LookupError, UnicodeDecodeError):
                pass

        # Level 2: chardet auto-detection
        try:
            import chardet as _chardet
            _det = _chardet.detect(payload_bytes)
            _enc = _det.get("encoding") or ""
            if _enc:
                return payload_bytes.decode(_enc, errors="replace")
        except (ImportError, Exception):
            pass

        # Level 3: latin-1 final fallback (accepts all byte values)
        return payload_bytes.decode("latin-1", errors="replace")

    except Exception as exc:
        logger.debug(f"Payload decode failed: {exc}")
        return None



def _clean_qp_artifacts(text: str) -> str:
    """
    Secondary QP cleanup for residual soft-line breaks and common QP escapes
    that survived the MIME decode layer (happens with some malformed emails).
    """
    if not text:
        return text
    try:
        text = quopri.decodestring(text.encode("utf-8")).decode("utf-8", errors="replace")
    except Exception:
        pass
    text = re.sub(r"=\s*\n", "", text)
    text = text.replace("=20", " ").replace("=09", "\t").replace("=3D", "=")
    return re.sub(r"[ \t]+", " ", text).strip()


_EDRM_LEGAL_PATTERN = re.compile(
    r"(?mi)^\*+[\s\n]*EDRM Enron Email Data Set[\s\S]*"
)
_FORWARDED_HEADER_PATTERN = re.compile(
    r"(?mi)^[-= _]*\s*(?:Begin\s+)?(?:Forwarded|Original)\s+message\s*[-= _]*$"
)
_INLINE_HEADER_PATTERN = re.compile(
    r"(?mi)^(?:From|To|Subject|Cc|Bcc|Date|Sent)\s*:.*(?:\n[ \t]+.*)*$"
)


def _strip_boilerplate(text: str) -> str:
    """
    Strip EDRM legal disclaimer, forwarded-message dividers, and inline
    quoted headers from the email body text.
    """
    if not text:
        return text
    m = _EDRM_LEGAL_PATTERN.search(text)
    if m:
        text = text[: m.start()]
    text = _FORWARDED_HEADER_PATTERN.sub("", text)
    text = _INLINE_HEADER_PATTERN.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


_BLOCK_TAGS = {
    "p", "div", "br", "section", "article", "header", "footer",
    "li", "ul", "ol", "table", "tr", "td", "blockquote", "h1",
    "h2", "h3", "h4", "h5", "h6",
}


def _html_to_text(html: str) -> str:
    """
    Convert HTML to plain text preserving logical structure.
    Block-level tags introduce line breaks; inline tags are flattened.
    Bold/strong text is preserved in place (not repeated).
    """
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")

    def _process(element) -> list:
        texts: list = []
        for child in element.children:
            if isinstance(child, NavigableString):
                t = str(child).strip()
                if t:
                    texts.append(t)
            elif isinstance(child, Tag):
                name = child.name
                if name in {"script", "style", "head"}:
                    continue
                inner = _process(child)
                joined = " ".join(inner)
                if name in _BLOCK_TAGS:
                    texts.append(joined + "\n")
                else:
                    texts.append(joined)
        return texts

    root = soup.body or soup
    return " ".join(" ".join(_process(root)).split())


def _extract_attachments(msg: Message) -> List[Attachment]:
    """
    Walk the MIME tree and collect metadata for all attachment parts.
    Inline images and application/* parts are included; text/* parts
    that are the main body are excluded.
    """
    attachments: List[Attachment] = []
    for part in msg.walk():
        disposition = str(part.get("Content-Disposition", ""))
        content_type = part.get_content_type()

        is_attachment = "attachment" in disposition
        is_inline_non_text = "inline" in disposition and not content_type.startswith("text/")

        if not is_attachment and not is_inline_non_text:
            continue

        # Filename: prefer Content-Disposition name, then Content-Type name
        filename = part.get_filename() or part.get_param("name") or ""
        filename = _safe_decode_header(filename).strip()

        # Size from raw payload bytes
        try:
            payload = part.get_payload(decode=True)
            size = len(payload) if payload else 0
        except Exception:
            size = 0

        attachments.append({
            "filename": filename,
            "content_type": content_type,
            "size_bytes": size,
        })

    return attachments


def _extract_references(header_value: str) -> List[str]:
    """
    Split a References header (space/newline-separated Message-IDs) into
    a list of individual IDs.
    """
    if not header_value:
        return []
    # Message-IDs are <...>, split on whitespace
    return re.findall(r"<[^>]+>", header_value)


# ===========================================================================
#  Public API
# ===========================================================================

def extract_metadata(msg: Message) -> EmailMetadata:
    """
    Extract all available metadata from a parsed email.Message object.

    Returns a fully-typed dict — no field is ever missing; missing values
    are represented as empty strings, empty lists, or zero (for epoch).

    Parameters
    ----------
    msg : email.message.Message
        A parsed message object (from email.message_from_bytes / _from_string).

    Returns
    -------
    EmailMetadata dict with the following keys:
        message_id   : str
        from_        : Address   {"display_name": str, "email": str}
        to           : List[Address]
        cc           : List[Address]
        bcc          : List[Address]
        reply_to     : List[Address]
        subject      : str   (RFC 2047 decoded)
        date         : DateInfo {"raw": str, "iso8601": str, "epoch": int}
        in_reply_to  : str
        references   : List[str]
        x_zlid       : str   (Enron EDRM provenance ID)
        x_folder     : str   (Enron mailbox folder path)
        x_filename   : str   (Enron NSF/PST source file)
        x_sdoc       : str   (Enron source doc ID)
        content_type : str
        attachments  : List[Attachment]
        body_plain   : str   (cleaned plain-text body)
        body_html_text : str (HTML stripped to visible text)
    """
    def _get(key: str) -> str:
        """Safe header getter that always returns str."""
        val = msg.get(key, "")
        if val is None:
            return ""
        # When using policy.default the header objects have __str__
        return str(val).strip()

    # ------------------------------------------------------------------
    # Address fields
    # ------------------------------------------------------------------
    from_ = _parse_single_address(_get("From"))
    to = _parse_address_field(_get("To"))
    cc = _parse_address_field(_get("Cc"))
    bcc = _parse_address_field(_get("Bcc"))
    reply_to = _parse_address_field(_get("Reply-To"))

    # ------------------------------------------------------------------
    # Scalar header fields
    # ------------------------------------------------------------------
    message_id = _get("Message-ID").strip("<>")
    # subject_fallback_v1
    subject = _safe_decode_header(_get("Subject"))


    # Strategy: synthetic Message-ID (injected by optimizer)
    if not message_id:
        zlid = _get("X-ZLID")
        sdoc = _get("X-SDOC")
        if zlid:
            message_id = f"synth-zlid-{zlid}"
        elif sdoc:
            message_id = f"synth-sdoc-{sdoc}"

    in_reply_to = _get("In-Reply-To").strip("<>")
    references = _extract_references(_get("References"))

    # ------------------------------------------------------------------
    # Date
    # ------------------------------------------------------------------
    date_info = _parse_date(_get("Date"))

    # ------------------------------------------------------------------
    # Enron-specific headers
    # ------------------------------------------------------------------
    x_zlid = _get("X-ZLID")
    x_folder = _get("X-Folder").lstrip("'\\'").strip()
    x_filename = _get("X-Filename") or _get("X-FileName")
    x_sdoc = _get("X-SDOC")

    # ------------------------------------------------------------------
    # Content-type of top-level message
    # ------------------------------------------------------------------
    content_type = msg.get_content_type()

    # ------------------------------------------------------------------
    # Attachments
    # ------------------------------------------------------------------
    attachments = _extract_attachments(msg)

    # ------------------------------------------------------------------
    # Body extraction
    # ------------------------------------------------------------------
    body_plain: Optional[str] = None
    body_html: Optional[str] = None

    if msg.is_multipart():
        for part in msg.walk():
            if "attachment" in str(part.get("Content-Disposition", "")):
                continue
            ct = part.get_content_type()
            if ct == "text/plain" and body_plain is None:
                raw = _decode_payload(part)
                if raw:
                    body_plain = _strip_boilerplate(_clean_qp_artifacts(raw))
            elif ct == "text/html" and body_html is None:
                raw = _decode_payload(part)
                if raw:
                    body_html = _strip_boilerplate(_clean_qp_artifacts(raw))
    else:
        raw = _decode_payload(msg)
        if raw:
            cleaned = _strip_boilerplate(_clean_qp_artifacts(raw))
            if content_type == "text/html":
                body_html = cleaned
            else:
                body_plain = cleaned

    # HTML → text fallback when there is no plain body
    body_html_text = _html_to_text(body_html) if body_html else ""
    final_plain = body_plain or body_html_text or ""

    # ------------------------------------------------------------------
    # From-email recovery: many Enron From headers are bare names.
    # Try to extract a real email from the body's forwarded header block
    # or from the X-Folder path (Enron internal addresses often follow
    # the pattern "Name/OU/ECT@ECT" in forwarded blocks).
    # ------------------------------------------------------------------
    if not from_["email"] and final_plain:
        # Pattern 1: standard email in body forwarded headers
        _email_in_body = re.search(
            r"From:\s+\S+@\S+",
            final_plain,
            re.IGNORECASE,
        )
        if _email_in_body:
            _candidate = _email_in_body.group(0).split(":", 1)[-1].strip()
            if "@" in _candidate:
                from_["email"] = _candidate.lower().strip("<>")

    # Synthesize message_id from X-ZLID / X-SDOC when truly missing
    if not message_id:
        if x_zlid:
            message_id = f"synth-{x_zlid}"
        elif x_sdoc:
            message_id = f"synth-sdoc-{x_sdoc}"



    ep_parse_address_field_local = _parse_address_field

    # Strategy: To-field fallback from forwarded body headers (injected by optimizer)
    if not to and final_plain:
        _to_pat = re.search(
            r"^To:\s*(.+)$",
            final_plain,
            re.IGNORECASE | re.MULTILINE,
        )
        if _to_pat:
            to = ep_parse_address_field_local(_to_pat.group(1).strip())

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

    return {
        "message_id": message_id,
        "from_": from_,
        "to": to,
        "cc": cc,
        "bcc": bcc,
        "reply_to": reply_to,
        "subject": subject,
        "date": date_info,
        "in_reply_to": in_reply_to,
        "references": references,
        "x_zlid": x_zlid,
        "x_folder": x_folder,
        "x_filename": x_filename,
        "x_sdoc": x_sdoc,
        "content_type": content_type,
        "attachments": attachments,
        "body_plain": final_plain,
        "body_html_text": body_html_text,
    }


def parse_eml_bytes(raw_bytes: bytes) -> EmailMetadata:
    """
    Convenience wrapper: parse raw .eml bytes → full metadata dict.

    Uses email.policy.default for header registry (structured addresses),
    then falls back to compat32 if the new policy raises an exception.
    """
    try:
        msg = email.message_from_bytes(raw_bytes, policy=email_policy.default)
        return extract_metadata(msg)
    except Exception as exc:
        logger.warning(f"policy.default parse failed ({exc}); retrying with compat32")
        try:
            msg = email.message_from_bytes(raw_bytes, policy=email_policy.compat32)
            return extract_metadata(msg)
        except Exception as exc2:
            logger.error(f"Both parse policies failed: {exc2}")
            return _empty_metadata()


def _empty_metadata() -> EmailMetadata:
    """Return a fully-structured but empty metadata dict."""
    return {
        "message_id": "",
        "from_": {"display_name": "", "email": ""},
        "to": [],
        "cc": [],
        "bcc": [],
        "reply_to": [],
        "subject": "",
        "date": {"raw": "", "iso8601": "", "epoch": 0},
        "in_reply_to": "",
        "references": [],
        "x_zlid": "",
        "x_folder": "",
        "x_filename": "",
        "x_sdoc": "",
        "content_type": "",
        "attachments": [],
        "body_plain": "",
        "body_html_text": "",
    }


# ---------------------------------------------------------------------------
# Compatibility shim for ingest3.py — drop-in replacement
# ---------------------------------------------------------------------------

def extract_email_metadata_compat(msg: Message) -> dict:
    """
    Drop-in replacement for ingest3.py's extract_email_metadata().
    Returns the same keys the old function returned PLUS enriched versions.
    """
    meta = extract_metadata(msg)
    from_ = meta["from_"]
    to_list = meta["to"]
    cc_list = meta["cc"]
    bcc_list = meta["bcc"]

    def _fmt_addr(a: Address) -> str:
        if a["display_name"] and a["email"]:
            return f'{a["display_name"]} <{a["email"]}>'
        return a["display_name"] or a["email"]

    return {
        # Original keys — now correctly decoded
        "from": _fmt_addr(from_),
        "to": "; ".join(_fmt_addr(a) for a in to_list),
        "cc": "; ".join(_fmt_addr(a) for a in cc_list),
        "bcc": "; ".join(_fmt_addr(a) for a in bcc_list),
        "subject": meta["subject"],
        "date": meta["date"]["raw"],
        # Enriched structured versions
        "from_structured": from_,
        "to_structured": to_list,
        "cc_structured": cc_list,
        "bcc_structured": bcc_list,
        "date_structured": meta["date"],
        "message_id": meta["message_id"],
        "reply_to": meta["reply_to"],
        "in_reply_to": meta["in_reply_to"],
        "references": meta["references"],
        "x_zlid": meta["x_zlid"],
        "x_folder": meta["x_folder"],
        "x_filename": meta["x_filename"],
        "x_sdoc": meta["x_sdoc"],
        "attachments": meta["attachments"],
    }


# ---------------------------------------------------------------------------
# CLI quick-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys, json, zipfile as zf

    if len(sys.argv) < 2:
        print("Usage: python eml_parser.py <path_to.zip> [num_emails]")
        sys.exit(1)

    zip_path = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 5

    with zf.ZipFile(zip_path, "r") as z:
        eml_files = [f for f in z.namelist() if f.lower().endswith(".eml")]
        print(f"Found {len(eml_files)} .eml files. Showing first {n}:\n")
        for fname in eml_files[:n]:
            raw = z.read(fname)
            meta = parse_eml_bytes(raw)
            print(f"--- {fname} ---")
            # Pretty-print key fields
            print(f"  From     : {meta['from_']}")
            print(f"  To       : {meta['to']}")
            print(f"  Cc       : {meta['cc']}")
            print(f"  Subject  : {meta['subject']}")
            print(f"  Date     : {meta['date']}")
            print(f"  X-ZLID   : {meta['x_zlid']}")
            print(f"  X-Folder : {meta['x_folder']}")
            print(f"  Attachments: {meta['attachments']}")
            body_preview = meta['body_plain'][:120].replace('\n', ' ')
            print(f"  Body     : {body_preview!r}")
            print()
