"""Load the skill taxonomy and extract canonical skill names via spaCy PhraseMatcher.

Why: Mapping aliases like 'JS', 'ECMAScript', or 'Salesforce Object Query Language'
to canonical names ('JavaScript', 'SOQL') keeps skill matching accurate and explainable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from spacy.language import Language
from spacy.matcher import PhraseMatcher
from spacy.tokens import Doc

DEFAULT_SKILLS_PATH = Path(__file__).resolve().parent.parent / "data" / "skills.json"


def load_skills(skills_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Load the skill taxonomy list from JSON."""
    path = Path(skills_path) if skills_path else DEFAULT_SKILLS_PATH
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_skill_matcher(
    nlp: Language, skills: list[dict[str, Any]] | None = None
) -> tuple[PhraseMatcher, dict[str, str], dict[str, str]]:
    """Build a case-insensitive PhraseMatcher and lookup maps from the skill taxonomy.

    Returns:
        matcher: Configured spaCy PhraseMatcher (attr='LOWER').
        alias_to_canonical: Lowercased alias string -> canonical skill name.
        skill_to_category: Canonical skill name -> category name.
    """
    taxonomy = skills if skills is not None else load_skills()
    matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
    alias_to_canonical: dict[str, str] = {}
    skill_to_category: dict[str, str] = {}

    patterns_by_skill: dict[str, list[Doc]] = {}

    for entry in taxonomy:
        canonical = entry["name"]
        category = entry["category"]
        skill_to_category[canonical] = category

        aliases = set(entry.get("aliases", []))
        aliases.add(canonical)

        docs: list[Doc] = []
        for alias in sorted(aliases):
            alias_clean = alias.strip()
            if not alias_clean:
                continue
            alias_to_canonical[alias_clean.lower()] = canonical
            docs.append(nlp.make_doc(alias_clean))

        if docs:
            patterns_by_skill[canonical] = docs

    for canonical, docs in patterns_by_skill.items():
        matcher.add(canonical, docs)

    return matcher, alias_to_canonical, skill_to_category


def extract_skills(
    text: str,
    nlp: Language,
    matcher: PhraseMatcher,
    alias_to_canonical: dict[str, str],
) -> list[str]:
    """Return deduplicated canonical skills found in text, in order of appearance."""
    if not text or not text.strip():
        return []

    doc = nlp(text)
    matches = matcher(doc)

    # Sort matches by start token, preferring longer spans on ties.
    matches_sorted = sorted(matches, key=lambda item: (item[1], -(item[2] - item[1])))

    seen: set[str] = set()
    found: list[str] = []
    for match_id, start, end in matches_sorted:
        span_text = doc[start:end].text.lower()
        canonical = alias_to_canonical.get(span_text) or nlp.vocab.strings[match_id]
        if canonical not in seen:
            seen.add(canonical)
            found.append(canonical)

    return found
