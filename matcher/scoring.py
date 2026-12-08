"""Compute transparent, multi-factor candidate match scores and TF-IDF baselines.

Why: Combines exact skill overlap, sentence-level semantic similarity, experience,
and education fit into an explainable 0-100 score alongside a TF-IDF baseline.
"""

# Fairness: Personal identifiers (name, email, phone, gender words, and age) are NEVER used in scoring.

from __future__ import annotations

import re
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from spacy.language import Language

from matcher.embeddings import compute_similarity_matrix

DEFAULT_WEIGHTS: dict[str, float] = {
    "skills": 50.0,
    "semantic": 30.0,
    "experience": 10.0,
    "education": 10.0,
}

_CONTACT_LINE_RE = re.compile(r"(@|linkedin\.com|github\.com|^\+?\d[\d\s().-]{8,}$)", re.IGNORECASE)


def _split_resume_sentences(text: str, nlp: Language) -> list[str]:
    """Split resume text into meaningful sentences for semantic matching."""
    sentences: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or _CONTACT_LINE_RE.search(line):
            continue
        line = re.sub(r"^[-*]\s*", "", line)
        doc = nlp(line)
        for sent in doc.sents:
            cleaned = sent.text.strip()
            if len(cleaned.split()) >= 4:
                sentences.append(cleaned)
    return sentences


def compute_tfidf_baseline(jd_text: str, resume_text: str) -> float:
    """Compute whole-document TF-IDF cosine similarity baseline scaled to 0-100."""
    if not jd_text.strip() or not resume_text.strip():
        return 0.0
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        matrix = vectorizer.fit_transform([jd_text, resume_text])
    except ValueError:
        return 0.0
    sim = float(cosine_similarity(matrix[0:1], matrix[1:2])[0, 0])
    return round(max(0.0, min(1.0, sim)) * 100.0, 1)


def _normalize_weights(weights: dict[str, float] | None) -> dict[str, float]:
    """Normalize scoring weights so they sum to 100."""
    raw = dict(DEFAULT_WEIGHTS if weights is None else weights)
    total = sum(max(0.0, float(raw.get(k, 0.0))) for k in DEFAULT_WEIGHTS)
    if total <= 0:
        return dict(DEFAULT_WEIGHTS)
    return {k: (max(0.0, float(raw.get(k, 0.0))) / total) * 100.0 for k in DEFAULT_WEIGHTS}


def score_candidate(
    extracted: dict[str, Any],
    jd_data: dict[str, Any],
    nlp: Language,
    embedding_model: Any | None,
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Score a parsed resume against a parsed job description (0-100)."""
    norm_weights = _normalize_weights(weights)

    # 1. Skill match
    req_skills: list[str] = jd_data.get("required_skills", [])
    pref_skills: list[str] = jd_data.get("preferred_skills", [])
    cand_skills_set = set(extracted.get("skills", []))

    matched_required = [s for s in req_skills if s in cand_skills_set]
    missing_required = [s for s in req_skills if s not in cand_skills_set]
    matched_preferred = [s for s in pref_skills if s in cand_skills_set]

    total_req = len(req_skills)
    total_pref = len(pref_skills)

    if total_req == 0 and total_pref == 0:
        skill_ratio = 0.0
    elif total_pref == 0:
        skill_ratio = len(matched_required) / total_req
    elif total_req == 0:
        skill_ratio = len(matched_preferred) / total_pref
    else:
        skill_ratio = (len(matched_required) / total_req) * 0.8 + (
            len(matched_preferred) / total_pref
        ) * 0.2

    # 2. Semantic similarity (sentence-level JD requirements vs resume sentences)
    jd_sentences: list[str] = jd_data.get("sentences", [])
    resume_sentences = _split_resume_sentences(extracted.get("raw_text", ""), nlp)

    top_matching_sentences: list[tuple[str, str, float]] = []
    if jd_sentences and resume_sentences:
        sim_matrix = compute_similarity_matrix(jd_sentences, resume_sentences, embedding_model)
        pair_matches: list[tuple[str, str, float]] = []
        max_scores: list[float] = []

        for i, jd_sent in enumerate(jd_sentences):
            row = sim_matrix[i]
            best_idx = int(np.argmax(row))
            best_score = float(row[best_idx])
            max_scores.append(best_score)
            pair_matches.append((jd_sent, resume_sentences[best_idx], round(best_score, 3)))

        mean_max_sim = float(np.mean(max_scores)) if max_scores else 0.0
        # Rescale dense embeddings from [0.2, 0.8] -> [0, 1]; use [0.05, 0.45] for TF-IDF fallback.
        if embedding_model is not None:
            sem_ratio = (mean_max_sim - 0.2) / 0.6
        else:
            sem_ratio = (mean_max_sim - 0.05) / 0.4
        sem_ratio = max(0.0, min(1.0, sem_ratio))

        pair_matches.sort(key=lambda item: item[2], reverse=True)
        top_matching_sentences = pair_matches[:3]
    else:
        sem_ratio = 0.0

    # 3. Experience fit
    req_years = float(jd_data.get("min_years", 0.0))
    cand_years = float(extracted.get("years_experience", 0.0))
    if req_years <= 0:
        exp_ratio = 1.0
    else:
        exp_ratio = min(1.0, cand_years / req_years)

    # 4. Education fit
    req_deg_level = int(jd_data.get("min_degree_level", 0))
    cand_deg_level = int(extracted.get("education", {}).get("degree_level", 0))
    if req_deg_level == 0:
        edu_ratio = 1.0
    elif cand_deg_level == 0:
        edu_ratio = 0.5
    elif cand_deg_level >= req_deg_level:
        edu_ratio = 1.0
    else:
        edu_ratio = 0.0

    weighted_points = {
        "skills": round(skill_ratio * norm_weights["skills"], 2),
        "semantic": round(sem_ratio * norm_weights["semantic"], 2),
        "experience": round(exp_ratio * norm_weights["experience"], 2),
        "education": round(edu_ratio * norm_weights["education"], 2),
    }
    total_score = round(sum(weighted_points.values()), 1)

    baseline_tfidf = compute_tfidf_baseline(
        jd_data.get("raw_text", ""),
        extracted.get("raw_text", ""),
    )

    return {
        "total": total_score,
        "breakdown": {
            "skills": round(skill_ratio * 100.0, 1),
            "semantic": round(sem_ratio * 100.0, 1),
            "experience": round(exp_ratio * 100.0, 1),
            "education": round(edu_ratio * 100.0, 1),
        },
        "weighted_points": weighted_points,
        "matched_required": matched_required,
        "missing_required": missing_required,
        "matched_preferred": matched_preferred,
        "top_matching_sentences": top_matching_sentences,
        "baseline_tfidf": baseline_tfidf,
    }
