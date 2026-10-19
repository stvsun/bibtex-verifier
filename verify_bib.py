#!/usr/bin/env python3
"""
verify_bib.py — BibTeX Hallucination Detector

Checks each entry in a .bib file against CrossRef and Semantic Scholar APIs
to flag potentially fabricated (hallucinated) references.

Verification strategy:
    1. Query CrossRef by title (most comprehensive for journal articles/books).
    2. Query Semantic Scholar by title (good coverage of CS/ML literature).
    3. If a DOI is present, verify it directly via CrossRef.
    4. Score each entry based on title similarity, author overlap, year match,
       and venue match across all available sources.

Dependencies:
    pip install bibtexparser requests

Usage:
    python verify_bib.py main.bib                  # default run
    python verify_bib.py main.bib --top 50          # only check first 50
    python verify_bib.py main.bib --resume           # resume from cache
    python verify_bib.py main.bib --report-only      # re-generate report from cache

Output:
    verify_results.json   — full machine-readable results
    verify_report.txt     — human-readable summary sorted by suspicion level
    corrected.bib         — corrected BibTeX with metadata fixed from CrossRef/S2
    corrections.txt       — log of all field corrections made

Author: Generated with Claude (Anthropic) — verify and test before trusting.
"""

import argparse
import json
import os
import re
import sys
import time
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional

import bibtexparser
import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CROSSREF_API = "https://api.crossref.org/works"
SEMANTIC_SCHOLAR_API = "https://api.semanticscholar.org/graph/v1/paper/search"

# Polite pool: CrossRef asks for a contact email for priority access.
# Set this to your real email for faster, more reliable access.
CONTACT_EMAIL = "your-email@example.com"

REQUEST_TIMEOUT = 15          # seconds per request
CROSSREF_DELAY = 0.5          # seconds between CrossRef requests (be polite)
SEMANTIC_DELAY = 1.0           # seconds between Semantic Scholar requests (stricter)
MAX_CROSSREF_RESULTS = 3      # how many candidate matches to inspect
MAX_SEMANTIC_RESULTS = 3

CACHE_FILE = "verify_cache.json"
RESULTS_FILE = "verify_results.json"
REPORT_FILE = "verify_report.txt"
CORRECTED_BIB_FILE = "corrected.bib"
CORRECTIONS_LOG_FILE = "corrections.txt"

# Thresholds (tunable)
TITLE_SIM_THRESHOLD = 0.75     # below this → title mismatch flag
AUTHOR_OVERLAP_THRESHOLD = 0.3 # fraction of bib authors found in source
CONFIDENCE_VERIFIED = 0.80     # above this → likely real
CONFIDENCE_SUSPICIOUS = 0.50   # below this → suspicious
CONFIDENCE_LIKELY_FAKE = 0.30  # below this → likely hallucinated


# ---------------------------------------------------------------------------
# Text normalization helpers
# ---------------------------------------------------------------------------
def normalize_text(text: str) -> str:
    """Lowercase, strip LaTeX commands, punctuation, and excess whitespace."""
    # Remove LaTeX braces and common commands
    text = re.sub(r'\\[a-zA-Z]+\{([^}]*)\}', r'\1', text)  # \textbf{X} → X
    text = re.sub(r"\\['\"`^~=.uvHtcdb]\{?(\w)\}?", r'\1', text)  # accent cmds
    text = re.sub(r'[{}\\$\'"]', '', text)
    # Remove accents for comparison
    text = unicodedata.normalize('NFKD', text)
    text = ''.join(c for c in text if not unicodedata.combining(c))
    text = text.lower().strip()
    text = re.sub(r'\s+', ' ', text)
    return text


def title_similarity(a: str, b: str) -> float:
    """Compute normalized similarity between two titles."""
    a_norm = normalize_text(a)
    b_norm = normalize_text(b)
    return SequenceMatcher(None, a_norm, b_norm).ratio()


def extract_last_names(author_str: str) -> list[str]:
    """Extract last names from BibTeX author string ('Last, First and ...').

    Kept for backward compatibility. New code should use extract_authors_full.
    """
    return [last for last, _ in extract_authors_full(author_str)]


def extract_authors_full(author_str: str) -> list[tuple[str, str]]:
    """Extract (last_name, first_initial) tuples from an author string.

    Handles both 'Last, First' and 'First Last' formats.
    Returns lowercase last name and lowercase first initial (empty if missing).
    Strips LaTeX braces/backslashes and ignores extra particles like 'others'.
    """
    author_str = re.sub(r'[{}\\]', '', author_str)
    authors = re.split(r'\s+and\s+', author_str)
    result = []
    for a in authors:
        a = a.strip()
        if not a or a.lower() == "others":
            continue
        if ',' in a:
            parts = a.split(',', 1)
            last = parts[0].strip().lower()
            first_part = parts[1].strip() if len(parts) > 1 else ""
            # Take first alphabetic character as initial
            first_initial = ""
            for ch in first_part:
                if ch.isalpha():
                    first_initial = ch.lower()
                    break
        else:
            tokens = a.split()
            if not tokens:
                continue
            last = tokens[-1].strip().lower()
            first_initial = ""
            if len(tokens) > 1:
                for ch in tokens[0]:
                    if ch.isalpha():
                        first_initial = ch.lower()
                        break
        if last:
            result.append((last, first_initial))
    return result


def _author_match(bib_a: tuple[str, str], src_a: tuple[str, str]) -> bool:
    """Two authors match if last names match AND first initials are compatible.

    First initials are compatible when:
      - they are equal, OR
      - at least one side has no first initial information (fall back to last-only).
    """
    bl, bi = bib_a
    sl, si = src_a
    if bl != sl:
        return False
    if not bi or not si:
        return True
    return bi == si


def author_overlap(bib_authors: str, source_authors: list[str]) -> float:
    """Fraction of bib authors matched in source by (last name + first initial).

    Stricter than last-name-only matching: catches hallucinations where an LLM
    pairs a real last name with a fabricated first name (e.g. "Sun, J." vs the
    real "Sun, WaiChing" no longer match).
    """
    bib_parsed = extract_authors_full(bib_authors)
    if not bib_parsed:
        return 0.0
    source_parsed: list[tuple[str, str]] = []
    for name in source_authors:
        source_parsed.extend(extract_authors_full(name))
    if not source_parsed:
        return 0.0
    matched_src = set()
    matches = 0
    for ba in bib_parsed:
        for idx, sa in enumerate(source_parsed):
            if idx in matched_src:
                continue
            if _author_match(ba, sa):
                matches += 1
                matched_src.add(idx)
                break
    return matches / len(bib_parsed)


# ---------------------------------------------------------------------------
# API query functions
# ---------------------------------------------------------------------------
def query_crossref_by_title(title: str, rows: int = MAX_CROSSREF_RESULTS) -> list[dict]:
    """Search CrossRef for works matching this title."""
    headers = {"User-Agent": f"BibVerifier/1.0 (mailto:{CONTACT_EMAIL})"}
    params = {
        "query.bibliographic": normalize_text(title),
        "rows": rows,
        "select": "DOI,title,author,published-print,published-online,"
                  "container-title,type,volume,page,issue",
    }
    try:
        r = requests.get(CROSSREF_API, params=params, headers=headers,
                         timeout=REQUEST_TIMEOUT)
        r.raise_for_status()
        data = r.json()
        return data.get("message", {}).get("items", [])
    except Exception as e:
        print(f"  [CrossRef] query failed: {e}")
        return []


def query_crossref_by_doi(doi: str) -> Optional[dict]:
    """Verify a specific DOI exists and retrieve its metadata."""
    headers = {"User-Agent": f"BibVerifier/1.0 (mailto:{CONTACT_EMAIL})"}
    url = f"{CROSSREF_API}/{doi}"
    try:
        r = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json().get("message", {})
    except Exception:
        return None


def query_semantic_scholar(title: str, limit: int = MAX_SEMANTIC_RESULTS) -> list[dict]:
    """Search Semantic Scholar for papers matching this title."""
    params = {
        "query": normalize_text(title),
        "limit": limit,
        "fields": "title,authors,year,venue,externalIds",
    }
    try:
        r = requests.get(SEMANTIC_SCHOLAR_API, params=params,
                         timeout=REQUEST_TIMEOUT)
        r.raise_for_status()
        data = r.json()
        return data.get("data", [])
    except Exception as e:
        print(f"  [S2] query failed: {e}")
        return []


# ---------------------------------------------------------------------------
# Scoring logic
# ---------------------------------------------------------------------------
def score_crossref_match(entry: dict, cr_item: dict) -> dict:
    """Score a single CrossRef candidate against a bib entry."""
    result = {"source": "crossref", "score": 0.0, "details": {}, "raw_item": cr_item}

    # --- Title similarity ---
    cr_titles = cr_item.get("title", [])
    cr_title = cr_titles[0] if cr_titles else ""
    bib_title = entry.get("title", "")
    tsim = title_similarity(bib_title, cr_title)
    result["details"]["title_similarity"] = round(tsim, 3)
    result["details"]["matched_title"] = cr_title

    # --- Year match ---
    bib_year = entry.get("year", "")
    cr_date = cr_item.get("published-print") or cr_item.get("published-online") or {}
    cr_parts = cr_date.get("date-parts", [[None]])[0]
    cr_year = str(cr_parts[0]) if cr_parts and cr_parts[0] else ""
    year_match = 1.0 if bib_year == cr_year else (0.5 if abs(int(bib_year or 0) - int(cr_year or 0)) <= 1 else 0.0)
    result["details"]["bib_year"] = bib_year
    result["details"]["source_year"] = cr_year
    result["details"]["year_match"] = year_match

    # --- Author overlap (last name + first initial) ---
    cr_authors = []
    for a in cr_item.get("author", []):
        family = a.get("family", "")
        given = a.get("given", "")
        if family and given:
            cr_authors.append(f"{given} {family}")
        elif family:
            cr_authors.append(family)
        elif a.get("name"):
            cr_authors.append(a["name"])
    bib_authors = entry.get("author", "")
    aov = author_overlap(bib_authors, cr_authors)
    result["details"]["author_overlap"] = round(aov, 3)
    result["details"]["source_authors"] = cr_authors[:5]  # truncate for readability

    # --- Venue match ---
    cr_journal = (cr_item.get("container-title") or [""])[0]
    bib_journal = entry.get("journal", "") or entry.get("booktitle", "")
    vsim = title_similarity(bib_journal, cr_journal) if bib_journal and cr_journal else 0.5
    result["details"]["venue_similarity"] = round(vsim, 3)
    result["details"]["source_venue"] = cr_journal

    # --- DOI ---
    result["details"]["doi"] = cr_item.get("DOI", "")

    # --- Composite score ---
    # Weights: title 40%, authors 25%, year 20%, venue 15%
    composite = 0.40 * tsim + 0.25 * aov + 0.20 * year_match + 0.15 * vsim
    result["score"] = round(composite, 3)

    return result


def score_semantic_match(entry: dict, s2_item: dict) -> dict:
    """Score a single Semantic Scholar candidate against a bib entry."""
    result = {"source": "semantic_scholar", "score": 0.0, "details": {}, "raw_item": s2_item}

    # --- Title ---
    s2_title = s2_item.get("title", "")
    bib_title = entry.get("title", "")
    tsim = title_similarity(bib_title, s2_title)
    result["details"]["title_similarity"] = round(tsim, 3)
    result["details"]["matched_title"] = s2_title

    # --- Year ---
    bib_year = entry.get("year", "")
    s2_year_raw = s2_item.get("year")
    s2_year = str(s2_year_raw) if s2_year_raw is not None else ""
    year_match = 1.0 if bib_year == s2_year else (0.5 if abs(int(bib_year or 0) - int(s2_year or 0)) <= 1 else 0.0)
    result["details"]["year_match"] = year_match
    result["details"]["source_year"] = s2_year

    # --- Authors ---
    s2_authors = [a.get("name", "") for a in s2_item.get("authors", [])]
    bib_authors = entry.get("author", "")
    aov = author_overlap(bib_authors, s2_authors)
    result["details"]["author_overlap"] = round(aov, 3)

    # --- Venue ---
    s2_venue = s2_item.get("venue", "")
    bib_journal = entry.get("journal", "") or entry.get("booktitle", "")
    vsim = title_similarity(bib_journal, s2_venue) if bib_journal and s2_venue else 0.5
    result["details"]["venue_similarity"] = round(vsim, 3)

    composite = 0.40 * tsim + 0.25 * aov + 0.20 * year_match + 0.15 * vsim
    result["score"] = round(composite, 3)
    return result


def verify_entry(entry: dict) -> dict:
    """Run full verification pipeline for one bib entry."""
    entry_id = entry.get("ID", "unknown")
    entry_type = entry.get("ENTRYTYPE", "unknown")
    title = entry.get("title", "")

    result = {
        "id": entry_id,
        "type": entry_type,
        "title": title,
        "author": entry.get("author", ""),
        "year": entry.get("year", ""),
        "journal": entry.get("journal", "") or entry.get("booktitle", ""),
        "best_score": 0.0,
        "verdict": "UNKNOWN",
        "matches": [],
        "notes": [],
    }

    # Skip entries that are inherently hard to verify
    if entry_type in ("misc", "techreport", "phdthesis"):
        result["verdict"] = "SKIPPED"
        result["notes"].append(
            f"@{entry_type} entries (software, theses, tech reports) are "
            "hard to verify automatically — check manually."
        )
        return result

    if not title or len(title.strip()) < 10:
        result["verdict"] = "SKIPPED"
        result["notes"].append("Title too short or missing — cannot verify.")
        return result

    # --- Step 1: DOI check (fastest, most reliable) ---
    doi = entry.get("doi", "")
    if doi:
        print(f"  Checking DOI: {doi}")
        cr_exact = query_crossref_by_doi(doi)
        if cr_exact:
            match = score_crossref_match(entry, cr_exact)
            match["details"]["verified_via"] = "DOI_direct"
            result["matches"].append(match)
            result["notes"].append("DOI verified directly via CrossRef.")
        else:
            result["notes"].append(f"DOI '{doi}' NOT FOUND in CrossRef — suspicious.")
        time.sleep(CROSSREF_DELAY)

    # --- Step 2: CrossRef title search ---
    print(f"  Querying CrossRef...")
    cr_items = query_crossref_by_title(title)
    for item in cr_items:
        match = score_crossref_match(entry, item)
        result["matches"].append(match)
    time.sleep(CROSSREF_DELAY)

    # --- Step 3: Semantic Scholar title search ---
    print(f"  Querying Semantic Scholar...")
    s2_items = query_semantic_scholar(title)
    for item in s2_items:
        match = score_semantic_match(entry, item)
        result["matches"].append(match)
    time.sleep(SEMANTIC_DELAY)

    # --- Step 4: Determine verdict ---
    if result["matches"]:
        best = max(result["matches"], key=lambda m: m["score"])
        result["best_score"] = best["score"]
        result["best_match"] = best

        if best["score"] >= CONFIDENCE_VERIFIED:
            result["verdict"] = "VERIFIED"
        elif best["score"] >= CONFIDENCE_SUSPICIOUS:
            result["verdict"] = "PLAUSIBLE"
        elif best["score"] >= CONFIDENCE_LIKELY_FAKE:
            result["verdict"] = "SUSPICIOUS"
        else:
            result["verdict"] = "LIKELY_HALLUCINATED"
    else:
        result["verdict"] = "NOT_FOUND"
        result["notes"].append(
            "No results from either CrossRef or Semantic Scholar."
        )

    return result


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------
def load_cache() -> dict:
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, 'r') as f:
            return json.load(f)
    return {}


def save_cache(cache: dict):
    with open(CACHE_FILE, 'w') as f:
        json.dump(cache, f, indent=2)


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------
def generate_report(results: list[dict], output_path: str = REPORT_FILE):
    """Write a human-readable verification report."""
    # Sort by verdict severity, then by score ascending (worst first)
    verdict_order = {
        "LIKELY_HALLUCINATED": 0, "NOT_FOUND": 1, "SUSPICIOUS": 2,
        "PLAUSIBLE": 3, "VERIFIED": 4, "SKIPPED": 5, "UNKNOWN": 6,
    }
    results_sorted = sorted(results,
                            key=lambda r: (verdict_order.get(r["verdict"], 9),
                                           r["best_score"]))

    counts = defaultdict(int)
    for r in results:
        counts[r["verdict"]] += 1

    lines = []
    lines.append("=" * 78)
    lines.append("  BibTeX Hallucination Detection Report")
    lines.append("=" * 78)
    lines.append("")
    lines.append(f"  Total entries analyzed: {len(results)}")
    lines.append("")
    lines.append("  Verdict summary:")
    for v in ["LIKELY_HALLUCINATED", "NOT_FOUND", "SUSPICIOUS",
              "PLAUSIBLE", "VERIFIED", "SKIPPED"]:
        if counts[v]:
            marker = " <<<" if v in ("LIKELY_HALLUCINATED", "NOT_FOUND") else ""
            lines.append(f"    {v:25s}: {counts[v]:4d}{marker}")
    lines.append("")
    lines.append("  Scoring: title_sim*0.40 + author_overlap*0.25 "
                 "+ year_match*0.20 + venue_sim*0.15")
    lines.append(f"  Thresholds: VERIFIED >= {CONFIDENCE_VERIFIED}, "
                 f"SUSPICIOUS < {CONFIDENCE_SUSPICIOUS}, "
                 f"LIKELY_HALLUCINATED < {CONFIDENCE_LIKELY_FAKE}")
    lines.append("")
    lines.append("-" * 78)
    lines.append("  FLAGGED ENTRIES (review these)")
    lines.append("-" * 78)

    flagged_count = 0
    for r in results_sorted:
        if r["verdict"] in ("LIKELY_HALLUCINATED", "NOT_FOUND", "SUSPICIOUS"):
            flagged_count += 1
            lines.append("")
            lines.append(f"  [{r['verdict']}]  score={r['best_score']:.3f}")
            lines.append(f"  Key:     {r['id']}")
            lines.append(f"  Title:   {r['title'][:90]}")
            lines.append(f"  Author:  {r['author'][:90]}")
            lines.append(f"  Year:    {r['year']}   "
                         f"Journal: {r['journal'][:60]}")
            if r.get("best_match"):
                bm = r["best_match"]["details"]
                lines.append(f"  Best match title: {bm.get('matched_title', 'N/A')[:90]}")
                lines.append(f"    title_sim={bm.get('title_similarity', 'N/A')}  "
                             f"author_overlap={bm.get('author_overlap', 'N/A')}  "
                             f"year_match={bm.get('year_match', 'N/A')}  "
                             f"venue_sim={bm.get('venue_similarity', 'N/A')}")
            for note in r.get("notes", []):
                lines.append(f"  NOTE: {note}")
            lines.append(f"  {'~' * 70}")

    if flagged_count == 0:
        lines.append("\n  No entries flagged — all looked verifiable!")

    lines.append("")
    lines.append("-" * 78)
    lines.append("  ALL RESULTS (sorted by suspicion)")
    lines.append("-" * 78)

    for r in results_sorted:
        flag = "*" if r["verdict"] in ("LIKELY_HALLUCINATED", "NOT_FOUND",
                                        "SUSPICIOUS") else " "
        lines.append(f"  {flag} [{r['verdict']:22s}] "
                     f"score={r['best_score']:.3f}  {r['id']}")

    lines.append("")
    lines.append("=" * 78)
    lines.append("  IMPORTANT CAVEATS")
    lines.append("=" * 78)
    lines.append("""
  1. NOT_FOUND ≠ hallucinated. Very recent papers, niche venues, non-English
     publications, or items not yet indexed may score low despite being real.
  2. VERIFIED ≠ correct metadata. A real paper may have wrong year/volume/pages
     in your .bib file. Inspect the matched metadata for discrepancies.
  3. Books are harder to verify than journal articles (CrossRef coverage varies).
  4. @misc, @phdthesis, @techreport are skipped — verify those manually.
  5. Fuzzy matching can occasionally give false positives for very generic titles.
  6. Always manually confirm any entry flagged as SUSPICIOUS or worse before
     deleting it from your bibliography.
""")

    report_text = "\n".join(lines)
    with open(output_path, 'w') as f:
        f.write(report_text)
    print(f"\nReport written to {output_path}")
    return report_text


# ---------------------------------------------------------------------------
# Corrected BibTeX generation
# ---------------------------------------------------------------------------
def format_cr_authors(cr_authors: list[dict]) -> str:
    """Convert CrossRef author list to BibTeX author string."""
    parts = []
    for a in cr_authors:
        family = a.get("family", "")
        given = a.get("given", "")
        if family and given:
            parts.append(f"{family}, {given}")
        elif family:
            parts.append(family)
        elif a.get("name"):
            parts.append(a["name"])
    return " and ".join(parts)


def format_s2_authors(s2_authors: list[dict]) -> str:
    """Convert Semantic Scholar author list to BibTeX author string."""
    names = [a.get("name", "") for a in s2_authors if a.get("name")]
    # S2 gives "First Last" format; convert to "Last, First"
    parts = []
    for name in names:
        tokens = name.split()
        if len(tokens) >= 2:
            parts.append(f"{tokens[-1]}, {' '.join(tokens[:-1])}")
        else:
            parts.append(name)
    return " and ".join(parts)


CORRECTION_MIN_SCORE = 0.60     # only correct from matches scoring >= this
CORRECTION_MIN_TITLE_SIM = 0.80 # title must be similar enough to trust the match


def extract_corrected_fields(result: dict, entry: dict) -> Optional[dict]:
    """Extract corrected metadata from the best match for an entry.

    Returns a dict of {field: corrected_value} or None if no good match.
    Only corrects when the match is confident enough (score >= 0.60 and
    title similarity >= 0.80) to avoid replacing with wrong-paper metadata.

    Special logic:
    - If entry has a DOI that was directly verified, prefer that DOI match
      over title-search matches.
    - Never overwrite a verified DOI with a different one from title search.
    """
    # Check if there's a DOI-verified match — prefer it
    doi_match = None
    best = result.get("best_match")
    for m in result.get("matches", []):
        if m.get("details", {}).get("verified_via") == "DOI_direct":
            doi_match = m
            break

    # Use DOI-verified match if available and reasonable, otherwise best match.
    # DOI-verified matches are inherently trustworthy (the DOI was confirmed),
    # so we use a lower title-sim threshold for them.
    if doi_match and doi_match["score"] >= CORRECTION_MIN_SCORE:
        match_to_use = doi_match
        min_title_sim = 0.50  # more lenient for DOI-verified
    else:
        match_to_use = best
        min_title_sim = CORRECTION_MIN_TITLE_SIM

    if not match_to_use or match_to_use["score"] < CORRECTION_MIN_SCORE:
        return None

    # Only trust corrections when the title actually matches well
    title_sim = match_to_use.get("details", {}).get("title_similarity", 0)
    if title_sim < min_title_sim:
        return None

    raw = match_to_use.get("raw_item")
    if not raw:
        return None

    # Track whether the entry's original DOI was verified
    original_doi = entry.get("doi", "")
    doi_was_verified = doi_match is not None and original_doi

    corrected = {}

    if match_to_use["source"] == "crossref":
        titles = raw.get("title", [])
        if titles:
            corrected["title"] = titles[0]

        cr_date = raw.get("published-print") or raw.get("published-online") or {}
        cr_parts = cr_date.get("date-parts", [[None]])[0]
        if cr_parts and cr_parts[0]:
            corrected["year"] = str(cr_parts[0])

        cr_auths = raw.get("author", [])
        if cr_auths:
            corrected["author"] = format_cr_authors(cr_auths)

        journal = (raw.get("container-title") or [""])[0]
        if journal:
            corrected["journal"] = journal

        if raw.get("volume"):
            corrected["volume"] = str(raw["volume"])
        if raw.get("page"):
            corrected["pages"] = raw["page"]
        if raw.get("issue"):
            corrected["number"] = str(raw["issue"])
        if raw.get("DOI"):
            # Don't overwrite a verified DOI with a different one
            if doi_was_verified and raw["DOI"].lower() != original_doi.lower():
                pass
            else:
                corrected["doi"] = raw["DOI"]

    elif match_to_use["source"] == "semantic_scholar":
        if raw.get("title"):
            corrected["title"] = raw["title"]
        if raw.get("year"):
            corrected["year"] = str(raw["year"])
        if raw.get("authors"):
            corrected["author"] = format_s2_authors(raw["authors"])
        if raw.get("venue"):
            corrected["journal"] = raw["venue"]
        ext = raw.get("externalIds", {})
        if ext.get("DOI"):
            if doi_was_verified and ext["DOI"].lower() != original_doi.lower():
                pass
            else:
                corrected["doi"] = ext["DOI"]

    return corrected if corrected else None


def build_corrected_entry(entry: dict, corrected_fields: dict) -> dict:
    """Return a new entry dict with corrected fields merged in."""
    new_entry = dict(entry)
    new_entry.update(corrected_fields)
    return new_entry


def detect_corrections(entry: dict, corrected_fields: dict) -> list[str]:
    """Compare original entry with corrected fields, return list of changes."""
    changes = []
    for field, new_val in corrected_fields.items():
        old_val = entry.get(field, "")
        if not old_val:
            changes.append(f"  + {field}: {new_val}")
        elif normalize_text(old_val) != normalize_text(new_val):
            changes.append(f"  ~ {field}:")
            changes.append(f"      was: {old_val}")
            changes.append(f"      now: {new_val}")
    return changes


def write_bib_entry(entry: dict) -> str:
    """Format a single entry as a BibTeX string."""
    entry_type = entry.get("ENTRYTYPE", "article")
    entry_id = entry.get("ID", "unknown")

    # Fields to skip (bibtexparser internal keys)
    skip = {"ENTRYTYPE", "ID"}
    # Field ordering preference
    field_order = ["author", "title", "journal", "booktitle", "volume",
                   "number", "pages", "year", "publisher", "doi",
                   "address", "edition", "series", "isbn", "eprint",
                   "archiveprefix", "primaryclass", "url", "note",
                   "howpublished"]

    lines = [f"@{entry_type}{{{entry_id},"]

    # Write fields in preferred order first, then any remaining
    written = set()
    for field in field_order:
        if field in entry and field not in skip:
            lines.append(f"  {field} = {{{entry[field]}}},")
            written.add(field)

    for field, value in entry.items():
        if field not in skip and field not in written:
            # Skip bibtexparser internal fields
            if field.startswith("bdsk-") or field in ("date-added",
                "date-modified", "file", "urldate", "shorttitle",
                "language", "keywords", "issn", "abstract", "annote",
                "month"):
                lines.append(f"  {field} = {{{value}}},")
                written.add(field)
            elif field not in written:
                lines.append(f"  {field} = {{{value}}},")

    lines.append("}")
    return "\n".join(lines)


def generate_corrected_bib(entries: list[dict], results: list[dict],
                           bib_path: str = CORRECTED_BIB_FILE,
                           log_path: str = CORRECTIONS_LOG_FILE):
    """Generate a corrected .bib file and a log of all corrections made."""
    # Build a lookup from entry ID to result
    result_by_id = {r["id"]: r for r in results}

    bib_lines = []
    log_lines = []
    corrections_count = 0
    entries_corrected = 0

    log_lines.append("=" * 78)
    log_lines.append("  BibTeX Corrections Log")
    log_lines.append("=" * 78)
    log_lines.append("")

    for entry in entries:
        eid = entry.get("ID", "unknown")
        result = result_by_id.get(eid)

        if result and result.get("best_match"):
            corrected_fields = extract_corrected_fields(result, entry)
            if corrected_fields:
                changes = detect_corrections(entry, corrected_fields)
                if changes:
                    corrections_count += len([c for c in changes if c.startswith("  ~") or c.startswith("  +")])
                    entries_corrected += 1
                    log_lines.append(f"[{eid}] ({result['verdict']}, "
                                     f"score={result['best_score']:.3f})")
                    log_lines.extend(changes)
                    log_lines.append("")

                corrected_entry = build_corrected_entry(entry, corrected_fields)
                bib_lines.append(write_bib_entry(corrected_entry))
            else:
                bib_lines.append(write_bib_entry(entry))
        else:
            bib_lines.append(write_bib_entry(entry))

    # Write corrected bib
    with open(bib_path, 'w') as f:
        f.write("\n\n".join(bib_lines) + "\n")
    print(f"Corrected BibTeX: {bib_path}")

    # Write corrections log
    log_lines.insert(3, f"  Entries corrected: {entries_corrected}")
    log_lines.insert(4, f"  Total field corrections: {corrections_count}")
    log_lines.insert(5, "")
    log_lines.insert(6, "  Legend:  ~ = field changed,  + = field added")
    log_lines.insert(7, "-" * 78)

    with open(log_path, 'w') as f:
        f.write("\n".join(log_lines) + "\n")
    print(f"Corrections log: {log_path}")

    return entries_corrected, corrections_count


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Check BibTeX entries against CrossRef & Semantic Scholar "
                    "to detect potential hallucinations."
    )
    parser.add_argument("bibfile", help="Path to the .bib file")
    parser.add_argument("--top", type=int, default=None,
                        help="Only check the first N entries")
    parser.add_argument("--resume", action="store_true",
                        help="Skip entries already in cache")
    parser.add_argument("--report-only", action="store_true",
                        help="Just regenerate report from cached results")
    parser.add_argument("--no-correct", action="store_true",
                        help="Skip generating the corrected .bib file")
    parser.add_argument("--email", type=str, default=CONTACT_EMAIL,
                        help="Contact email for CrossRef polite pool")
    args = parser.parse_args()

    # Update module-level email for CrossRef polite pool
    import verify_bib
    verify_bib.CONTACT_EMAIL = args.email

    # Parse bib file
    print(f"Parsing {args.bibfile}...")
    with open(args.bibfile, 'r') as f:
        bib_db = bibtexparser.load(f)
    entries = bib_db.entries
    print(f"  Found {len(entries)} entries.")

    if args.top:
        entries = entries[:args.top]
        print(f"  Checking first {args.top} entries only.")

    # Load cache
    cache = load_cache()

    if args.report_only:
        # Regenerate from cache
        results = list(cache.values())
        if not results:
            print("No cached results found. Run without --report-only first.")
            sys.exit(1)
        generate_report(results)
        if not args.no_correct:
            generate_corrected_bib(entries, results)
        with open(RESULTS_FILE, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"JSON results: {RESULTS_FILE}")
        return

    # Verify each entry
    results = []
    for i, entry in enumerate(entries):
        eid = entry.get("ID", f"entry_{i}")
        if args.resume and eid in cache:
            print(f"[{i+1}/{len(entries)}] {eid} — cached, skipping.")
            results.append(cache[eid])
            continue

        print(f"[{i+1}/{len(entries)}] Verifying: {eid}")
        result = verify_entry(entry)
        results.append(result)

        # Cache incrementally
        cache[eid] = result
        save_cache(cache)

        verdict = result["verdict"]
        score = result["best_score"]
        marker = " ⚠️" if verdict in ("LIKELY_HALLUCINATED", "NOT_FOUND",
                                        "SUSPICIOUS") else " ✓"
        print(f"  → {verdict} (score={score:.3f}){marker}")

    # Write outputs
    with open(RESULTS_FILE, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nJSON results: {RESULTS_FILE}")

    generate_report(results)

    # Generate corrected bib file
    if not args.no_correct:
        n_entries, n_fields = generate_corrected_bib(entries, results)
        if n_entries:
            print(f"\n  Corrected {n_fields} fields across {n_entries} entries.")
            print(f"  Review corrections.txt before using corrected.bib")

    # Quick summary
    flagged = [r for r in results if r["verdict"] in
               ("LIKELY_HALLUCINATED", "NOT_FOUND", "SUSPICIOUS")]
    if flagged:
        print(f"\n{'='*60}")
        print(f"  {len(flagged)} entries need manual review!")
        print(f"{'='*60}")
    else:
        print("\n  All entries look verifiable.")


if __name__ == "__main__":
    main()
