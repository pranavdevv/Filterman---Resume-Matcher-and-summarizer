"""Generate structured summary cards and extractive highlights for resumes.

Why: Recruiters need an instant, hallucination-free overview of each candidate
built strictly from extracted fields and the resume's most central sentences.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

import numpy as np
from spacy.language import Language

from matcher.embeddings import encode_sentences

_CONTACT_NOISE_RE = re.compile(
    r"(@|linkedin\.com|github\.com|http[s]?://|\+?\d[\d\s().-]{8,})",
    re.IGNORECASE,
)


def _candidate_highlight_sentences(text: str, nlp: Language) -> list[str]:
    """Select clean resume sentences with at least 6 words and no contact info."""
    sentences: list[str] = []
    seen: set[str] = set()

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or _CONTACT_NOISE_RE.search(line):
            continue
        # Strip leading bullet marker for clean display.
        line = re.sub(r"^[-*]\s*", "", line)
        doc = nlp(line)
        for sent in doc.sents:
            cleaned = sent.text.strip()
            if len(cleaned.split()) < 6:
                continue
            if cleaned not in seen:
                seen.add(cleaned)
                sentences.append(cleaned)
    return sentences


def extract_highlights(
    text: str,
    nlp: Language,
    embedding_model: Any | None,
    top_k: int = 3,
) -> list[str]:
    """Pick the top-k most representative sentences using embedding centrality."""
    sentences = _candidate_highlight_sentences(text, nlp)
    if len(sentences) <= top_k:
        return sentences

    vectors = encode_sentences(sentences, embedding_model)
    sim_matrix = np.matmul(vectors, vectors.T)

    n = len(sentences)
    # Mean similarity to all other sentences (exclude self-similarity on diagonal).
    row_sums = sim_matrix.sum(axis=1) - np.diag(sim_matrix)
    centrality_scores = row_sums / max(1, n - 1)

    top_indices = np.argsort(centrality_scores)[::-1][:top_k]
    # Keep selected sentences in their original resume order.
    ordered_indices = sorted(int(idx) for idx in top_indices)
    return [sentences[idx] for idx in ordered_indices]


def summarize_candidate(
    extracted: dict[str, Any],
    skill_to_category: dict[str, str],
    nlp: Language,
    embedding_model: Any | None,
) -> dict[str, Any]:
    """Build a structured summary card, auto headline, and 3 extractive highlights."""
    education = extracted.get("education", {})
    degree = education.get("degree")
    grad_year = education.get("graduation_year")
    if degree and grad_year:
        degree_display = f"{degree} ({grad_year})"
    elif degree:
        degree_display = degree
    else:
        degree_display = "Not specified"

    skills: list[str] = extracted.get("skills", [])
    top_8 = skills[:8]
    grouped_skills: dict[str, list[str]] = defaultdict(list)
    for skill in top_8:
        category = skill_to_category.get(skill, "Other")
        grouped_skills[category].append(skill)

    titles = extracted.get("titles", [])
    companies = extracted.get("companies", [])
    if titles and companies:
        latest_role = f"{titles[0]} @ {companies[0]}"
    elif titles:
        latest_role = titles[0]
    elif companies:
        latest_role = companies[0]
    else:
        latest_role = "Not specified"

    years = extracted.get("years_experience", 0.0)
    years_str = f"{years:g}"
    top_3_skills = ", ".join(skills[:3]) if skills else "software engineering"
    degree_prefix = f"{degree} graduate" if degree else "Candidate"
    headline = f"{degree_prefix} with {years_str} years' experience in {top_3_skills}"

    highlights = extract_highlights(extracted.get("raw_text", ""), nlp, embedding_model, top_k=3)

    return {
        "name": extracted.get("name", "Unknown"),
        "degree_display": degree_display,
        "years_experience": years,
        "top_skills_by_category": dict(grouped_skills),
        "latest_role": latest_role,
        "headline": headline,
        "highlights": highlights,
    }
