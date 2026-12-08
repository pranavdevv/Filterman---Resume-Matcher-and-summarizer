"""Extract structured candidate fields from plain resume text.

Why: Converts unstructured resume text into structured fields (contact info,
sections, canonical skills, education, experience duration, and roles) using
deterministic regexes, spaCy NER, and PhraseMatcher.
"""

from __future__ import annotations

import calendar
import datetime
import re
from typing import Any

from spacy.language import Language
from spacy.matcher import PhraseMatcher

from matcher.skills import extract_skills

# Regex for standard email addresses.
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# Regex for Indian and international phone formats (requires >=10 digits after cleanup).
_PHONE_CANDIDATE_RE = re.compile(
    r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,5}\)?[\s.-]?)?\d{3,5}[\s.-]?\d{4,6}"
)

# Case-insensitive heading patterns mapped to normalized section keys.
_SECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "summary",
        re.compile(
            r"^(?:summary|professional summary|profile|objective|career objective|about me)\s*:?\s*(.*)$",
            re.IGNORECASE,
        ),
    ),
    (
        "education",
        re.compile(
            r"^(?:education|academics|academic background|academic qualifications|qualifications)\s*:?\s*(.*)$",
            re.IGNORECASE,
        ),
    ),
    (
        "experience",
        re.compile(
            r"^(?:work experience|professional experience|experience|work history|employment history|employment|internships?)\s*:?\s*(.*)$",
            re.IGNORECASE,
        ),
    ),
    (
        "projects",
        re.compile(
            r"^(?:academic projects|personal projects|key projects|projects)\s*:?\s*(.*)$",
            re.IGNORECASE,
        ),
    ),
    (
        "skills",
        re.compile(
            r"^(?:technical skills|core skills|skills|tech stack(?:\s*&\s*tools(?:\s*i use daily)?)?)\s*:?\s*(.*)$",
            re.IGNORECASE,
        ),
    ),
    (
        "certifications",
        re.compile(
            r"^(?:certifications?|licenses?\s*&\s*certifications?|achievements?)\s*:?\s*(.*)$",
            re.IGNORECASE,
        ),
    ),
]

# Degree patterns ordered from highest to lowest level.
DEGREE_LEVELS: dict[str, int] = {
    "PhD": 4,
    "M.Tech": 3,
    "M.E.": 3,
    "MCA": 3,
    "M.Sc": 3,
    "B.Tech": 2,
    "B.E.": 2,
    "BCA": 2,
    "B.Sc": 2,
}

_DEGREE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("PhD", re.compile(r"(?<!\w)(?:ph\.?\s*d\.?|doctorate)(?!\w)", re.IGNORECASE)),
    ("M.Tech", re.compile(r"(?<!\w)(?:m\.?\s*tech\.?|master of technology)(?!\w)", re.IGNORECASE)),
    ("M.E.", re.compile(r"(?<!\w)(?:m\.e\.|master of engineering)(?!\w)", re.IGNORECASE)),
    ("MCA", re.compile(r"(?<!\w)m\.?\s*c\.?\s*a\.?(?!\w)", re.IGNORECASE)),
    ("M.Sc", re.compile(r"(?<!\w)(?:m\.?\s*sc\.?|master of science)(?!\w)", re.IGNORECASE)),
    ("B.Tech", re.compile(r"(?<!\w)(?:b\.?\s*tech\.?|bachelor of technology)(?!\w)", re.IGNORECASE)),
    ("B.E.", re.compile(r"(?<!\w)(?:b\.e\.|bachelor of engineering)(?!\w)", re.IGNORECASE)),
    ("BCA", re.compile(r"(?<!\w)b\.?\s*c\.?\s*a\.?(?!\w)", re.IGNORECASE)),
    ("B.Sc", re.compile(r"(?<!\w)(?:b\.?\s*sc\.?|bachelor of science)(?!\w)", re.IGNORECASE)),
]

_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")

# Explicit experience phrase regexes, e.g. "3+ years of experience".
_EXPLICIT_EXP_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:[A-Za-z-]+\s+){0,3}?experience\b",
    re.IGNORECASE,
)

_MONTH_MAP: dict[str, int] = {
    name.lower(): idx for idx, name in enumerate(calendar.month_name) if name
}
_MONTH_MAP.update(
    {name.lower(): idx for idx, name in enumerate(calendar.month_abbr) if name}
)
_MONTH_MAP["sept"] = 9

_MONTH_NAMES_RE = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)

# Matches "Jun 2023 - Present", "Jan 2025 - Oct 2025", or "2021 - 2022".
_DATE_RANGE_RE = re.compile(
    rf"(?P<start_month>{_MONTH_NAMES_RE})?\s*(?P<start_year>19\d{{2}}|20\d{{2}})\s*"
    rf"(?:-|–|—|to)\s*"
    rf"(?:(?P<present>present|current|now|till\s*date)|"
    rf"(?:(?P<end_month>{_MONTH_NAMES_RE})?\s*(?P<end_year>19\d{{2}}|20\d{{2}})))",
    re.IGNORECASE,
)

_TITLE_KEYWORDS = (
    "intern",
    "developer",
    "engineer",
    "analyst",
    "scientist",
    "architect",
    "consultant",
    "manager",
    "lead",
)


def extract_email(text: str) -> str:
    """Return the first email address found in text, or empty string."""
    match = _EMAIL_RE.search(text)
    return match.group(0) if match else ""


def extract_phone(text: str) -> str:
    """Return the first valid phone number found in text, or empty string."""
    for match in _PHONE_CANDIDATE_RE.finditer(text):
        candidate = match.group(0).strip()
        # Reject pure year ranges like "2024 - 2025".
        if re.fullmatch(r"\d{4}\s*[-–—]\s*\d{4}", candidate):
            continue
        digits = re.sub(r"\D", "", candidate)
        if 10 <= len(digits) <= 15:
            return candidate
    return ""


def split_sections(text: str) -> dict[str, str]:
    """Split resume text into normalized sections using common heading patterns."""
    sections: dict[str, list[str]] = {
        "header": [],
        "summary": [],
        "education": [],
        "experience": [],
        "projects": [],
        "skills": [],
        "certifications": [],
    }
    current = "header"

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            sections[current].append("")
            continue

        matched_section = None
        inline_remainder = ""
        for sec_name, pattern in _SECTION_PATTERNS:
            m = pattern.match(line)
            if m:
                remainder = (m.group(1) or "").strip()
                # Without a colon, treat as a heading only if the line has no extra prose.
                if ":" in line or not remainder:
                    matched_section = sec_name
                    inline_remainder = remainder
                    break

        if matched_section:
            current = matched_section
            if inline_remainder:
                sections[current].append(inline_remainder)
        else:
            sections[current].append(line)

    return {k: "\n".join(v).strip() for k, v in sections.items()}


def extract_name(text: str, nlp: Language) -> str:
    """Extract candidate name from first PERSON entity in top 5 lines, or line 1 fallback."""
    non_empty_lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not non_empty_lines:
        return "Unknown"

    top_lines = non_empty_lines[:5]
    doc = nlp("\n".join(top_lines))
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            cleaned = ent.text.strip()
            # Avoid accidentally picking up a city/email fragment if NER misbehaves.
            if "@" not in cleaned and len(cleaned.split()) <= 4:
                return cleaned

    first_line = non_empty_lines[0]
    # Strip trailing contact info if name and contact share the first line.
    first_line = first_line.split("|")[0].strip()
    if first_line.isupper():
        return first_line.title()
    return first_line


def extract_education(text: str, sections: dict[str, str]) -> dict[str, Any]:
    """Detect highest recognized degree and graduation year."""
    search_text = sections.get("education") or text
    best_degree = ""
    best_level = 0
    degree_pos = -1

    for degree_name, pattern in _DEGREE_PATTERNS:
        m = pattern.search(search_text)
        if m and DEGREE_LEVELS[degree_name] > best_level:
            best_degree = degree_name
            best_level = DEGREE_LEVELS[degree_name]
            degree_pos = m.start()

    # Fallback: check full text if nothing was found in the education section.
    if not best_degree and search_text != text:
        for degree_name, pattern in _DEGREE_PATTERNS:
            m = pattern.search(text)
            if m and DEGREE_LEVELS[degree_name] > best_level:
                best_degree = degree_name
                best_level = DEGREE_LEVELS[degree_name]
                degree_pos = m.start()
                search_text = text

    grad_year: int | None = None
    if degree_pos >= 0:
        snippet = search_text[max(0, degree_pos - 40) : degree_pos + 160]
        years = [int(y) for y in _YEAR_RE.findall(snippet)]
        if years:
            grad_year = max(years)
    if grad_year is None and sections.get("education"):
        years = [int(y) for y in _YEAR_RE.findall(sections["education"])]
        if years:
            grad_year = max(years)

    return {
        "degree": best_degree or None,
        "degree_level": best_level,
        "graduation_year": grad_year,
    }


def _to_month_index(year: int, month: int) -> int:
    """Convert (year, month) to a linear month index for interval math."""
    return year * 12 + (month - 1)


def extract_experience_years(
    text: str, sections: dict[str, str], today: datetime.date | None = None
) -> tuple[float, str]:
    """Calculate years of experience via explicit phrases or date ranges.

    Returns (years_float, method_used).
    """
    explicit_matches = [float(m.group(1)) for m in _EXPLICIT_EXP_RE.finditer(text)]
    if explicit_matches:
        return round(max(explicit_matches), 1), "explicit_phrase"

    ref_date = today or datetime.date.today()
    exp_text = sections.get("experience") or ""

    # If no Experience section heading was detected, scan text outside Education.
    if not exp_text:
        edu_text = sections.get("education", "")
        exp_text = text.replace(edu_text, "") if edu_text else text

    intervals: list[tuple[int, int]] = []
    for m in _DATE_RANGE_RE.finditer(exp_text):
        start_year = int(m.group("start_year"))
        start_month_str = m.group("start_month")
        start_month = _MONTH_MAP.get(start_month_str.lower(), 1) if start_month_str else 1

        if m.group("present"):
            end_year = ref_date.year
            end_month = ref_date.month
        else:
            end_year = int(m.group("end_year"))
            end_month_str = m.group("end_month")
            end_month = _MONTH_MAP.get(end_month_str.lower(), 12) if end_month_str else 12

        start_idx = _to_month_index(start_year, start_month)
        end_idx = _to_month_index(end_year, end_month)
        if end_idx >= start_idx:
            # Same month across different years (e.g. Jul 2024 - Jul 2025) counts as 12 months.
            if start_month == end_month and end_year > start_year:
                duration = end_idx - start_idx
            else:
                duration = (end_idx - start_idx) + 1
            intervals.append((start_idx, start_idx + duration))

    if not intervals:
        return 0.0, "none"

    # Merge overlapping date intervals so concurrent roles are not double-counted.
    intervals.sort()
    merged: list[list[int]] = [[intervals[0][0], intervals[0][1]]]
    for start, end in intervals[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    total_months = sum(end - start for start, end in merged)
    return round(total_months / 12.0, 1), "date_ranges"


def extract_titles_and_companies(
    sections: dict[str, str], nlp: Language
) -> tuple[list[str], list[str]]:
    """Extract job titles (keyword lines) and companies (ORG entities) from Experience."""
    exp_text = sections.get("experience", "")
    if not exp_text:
        return [], []

    titles: list[str] = []
    seen_titles: set[str] = set()
    for line in exp_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("-"):
            continue
        lower = stripped.lower()
        if any(re.search(rf"\b{kw}\b", lower) for kw in _TITLE_KEYWORDS):
            # Take the title segment before separators like "—" or "@" or "|".
            title_part = re.split(r"\s*[—–|@]\s*", stripped)[0].strip()
            if title_part and title_part not in seen_titles and len(title_part.split()) <= 8:
                seen_titles.add(title_part)
                titles.append(title_part)

    doc = nlp(exp_text)
    companies: list[str] = []
    seen_orgs: set[str] = set()
    for ent in doc.ents:
        if ent.label_ == "ORG":
            org_clean = ent.text.strip()
            if org_clean and org_clean not in seen_orgs:
                seen_orgs.add(org_clean)
                companies.append(org_clean)

    return titles, companies


def extract(
    text: str,
    nlp: Language,
    matcher: PhraseMatcher,
    alias_to_canonical: dict[str, str],
) -> dict[str, Any]:
    """Run full structured information extraction on normalized resume text."""
    sections = split_sections(text)
    email = extract_email(text)
    phone = extract_phone(text)
    name = extract_name(text, nlp)
    skills = extract_skills(text, nlp, matcher, alias_to_canonical)
    education = extract_education(text, sections)
    years_exp, exp_method = extract_experience_years(text, sections)
    titles, companies = extract_titles_and_companies(sections, nlp)

    return {
        "name": name,
        "email": email,
        "phone": phone,
        "sections": sections,
        "skills": skills,
        "education": education,
        "years_experience": years_exp,
        "experience_method": exp_method,
        "titles": titles,
        "companies": companies,
        "raw_text": text,
    }
