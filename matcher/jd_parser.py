"""Parse job descriptions into required/preferred skills, experience, and degree rules.

Why: Separating mandatory skills from nice-to-have skills and extracting numeric
experience/degree thresholds enables transparent, rule-based candidate scoring.
"""

from __future__ import annotations

import re
from typing import Any

from spacy.language import Language
from spacy.matcher import PhraseMatcher

from matcher.extract import DEGREE_LEVELS, _DEGREE_PATTERNS
from matcher.skills import extract_skills

_REQUIRED_HEADING_RE = re.compile(
    r"^(?:required(?:\s+skills|\s+qualifications)?|must[\s-]?have(?:\s+skills)?|requirements|minimum\s+qualifications)\s*:?\s*(.*)$",
    re.IGNORECASE,
)
_PREFERRED_HEADING_RE = re.compile(
    r"^(?:nice\s+to\s+have|preferred(?:\s+skills|\s+qualifications)?|bonus(?:\s+skills)?|good\s+to\s+have|desired(?:\s+skills)?)\s*:?\s*(.*)$",
    re.IGNORECASE,
)
_OTHER_HEADING_RE = re.compile(
    r"^(?:about\s+the\s+role|responsibilities|role\s+overview|job\s+description|overview|benefits)\s*:?\s*(.*)$",
    re.IGNORECASE,
)

# Matches "2+ years", "0-1 years", "3 years".
_MIN_YEARS_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(?:[-–—]\s*\d+(?:\.\d+)?)?\s*\+?\s*(?:years?|yrs?)\b",
    re.IGNORECASE,
)


def _split_jd_sections(text: str) -> dict[str, str]:
    """Group JD lines into intro, required, and preferred buckets."""
    buckets: dict[str, list[str]] = {"intro": [], "required": [], "preferred": []}
    current = "intro"

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        req_m = _REQUIRED_HEADING_RE.match(line)
        if req_m and (":" in line or not req_m.group(1)):
            current = "required"
            if req_m.group(1):
                buckets[current].append(req_m.group(1).strip())
            continue

        pref_m = _PREFERRED_HEADING_RE.match(line)
        if pref_m and (":" in line or not pref_m.group(1)):
            current = "preferred"
            if pref_m.group(1):
                buckets[current].append(pref_m.group(1).strip())
            continue

        other_m = _OTHER_HEADING_RE.match(line)
        if other_m and (":" in line or not other_m.group(1)):
            current = "intro"
            if other_m.group(1):
                buckets[current].append(other_m.group(1).strip())
            continue

        buckets[current].append(line)

    return {k: "\n".join(v).strip() for k, v in buckets.items()}


def _extract_jd_sentences(text: str, nlp: Language) -> list[str]:
    """Extract meaningful JD sentences for semantic comparison against resumes."""
    # Strip short metadata lines like "Location: Bengaluru" or section headings alone.
    filtered_lines = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if re.match(r"^(?:job title|location)\s*:", line, re.IGNORECASE):
            continue
        if _REQUIRED_HEADING_RE.match(line) or _PREFERRED_HEADING_RE.match(line) or _OTHER_HEADING_RE.match(line):
            continue
        # Remove leading bullet dash so embeddings compare clean clauses.
        line = re.sub(r"^[-*]\s*", "", line)
        filtered_lines.append(line)

    sentences: list[str] = []
    for line in filtered_lines:
        doc = nlp(line)
        for sent in doc.sents:
            cleaned = sent.text.strip()
            if len(cleaned.split()) >= 4:
                sentences.append(cleaned)
    return sentences


def parse_jd(
    text: str,
    nlp: Language,
    matcher: PhraseMatcher,
    alias_to_canonical: dict[str, str],
) -> dict[str, Any]:
    """Parse a job description into required/preferred skills, min years, and degree."""
    buckets = _split_jd_sections(text)
    has_explicit_sections = bool(buckets["required"] or buckets["preferred"])

    if has_explicit_sections:
        required_skills = extract_skills(buckets["required"], nlp, matcher, alias_to_canonical)
        preferred_skills = extract_skills(buckets["preferred"], nlp, matcher, alias_to_canonical)
        # Ensure required skills are not duplicated in preferred.
        req_set = set(required_skills)
        preferred_skills = [s for s in preferred_skills if s not in req_set]
        if not required_skills and not preferred_skills:
            required_skills = extract_skills(text, nlp, matcher, alias_to_canonical)
    else:
        required_skills = extract_skills(text, nlp, matcher, alias_to_canonical)
        preferred_skills = []

    years_matches = [float(m.group(1)) for m in _MIN_YEARS_RE.finditer(text)]
    min_years = min(years_matches) if years_matches else 0.0

    # Collect all accepted degrees mentioned in JD; minimum level governs requirement.
    degrees_found: list[str] = []
    min_degree_level = 0
    for degree_name, pattern in _DEGREE_PATTERNS:
        if pattern.search(text):
            degrees_found.append(degree_name)
            level = DEGREE_LEVELS[degree_name]
            if min_degree_level == 0 or level < min_degree_level:
                min_degree_level = level

    # Order degrees from lowest accepted to highest for clear display (e.g. B.E. / B.Tech).
    degrees_found.sort(key=lambda d: (DEGREE_LEVELS[d], d))

    return {
        "required_skills": required_skills,
        "preferred_skills": preferred_skills,
        "min_years": float(min_years),
        "required_degrees": degrees_found,
        "min_degree_level": min_degree_level,
        "sentences": _extract_jd_sentences(text, nlp),
        "raw_text": text,
    }
