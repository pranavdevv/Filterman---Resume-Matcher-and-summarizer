"""Unit and integration tests for the resume matching and extraction pipeline.

Why: Verifies regex extraction, skill alias normalization, date-range experience
calculations, JD parsing, scoring edge cases, and sample ranking sanity.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from matcher.embeddings import load_embedding_model, load_spacy_model
from matcher.extract import extract, extract_email, extract_experience_years, extract_phone, split_sections
from matcher.jd_parser import parse_jd
from matcher.parsing import to_text
from matcher.scoring import score_candidate
from matcher.skills import build_skill_matcher, extract_skills
from matcher.summarize import summarize_candidate

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(scope="module")
def nlp_resources():
    nlp = load_spacy_model()
    matcher, alias_map, skill_to_category = build_skill_matcher(nlp)
    emb_model, _ = load_embedding_model()
    return nlp, matcher, alias_map, skill_to_category, emb_model


def test_email_and_phone_regex() -> None:
    line = "Contact: Priya Nair | priya.nair@example.com | +91 98765 43210 | Bengaluru"
    assert extract_email(line) == "priya.nair@example.com"
    assert extract_phone(line) == "+91 98765 43210"

    intl_line = "Email: john.doe@corp.io, Phone: +1 (415) 555-0192"
    assert extract_email(intl_line) == "john.doe@corp.io"
    assert extract_phone(intl_line) == "+1 (415) 555-0192"


def test_alias_matching(nlp_resources) -> None:
    nlp, matcher, alias_map, _, _ = nlp_resources
    text = (
        "Built interactive components with JS and ECMAScript, "
        "deployed workloads on Amazon Web Services using k8s."
    )
    skills = extract_skills(text, nlp, matcher, alias_map)
    assert "JavaScript" in skills
    assert "AWS" in skills
    assert "Kubernetes" in skills


def test_experience_calculation() -> None:
    text_range = "EXPERIENCE\nSoftware Engineer - Acme Corp\nJun 2023 – Present\n- Built APIs."
    sections_range = split_sections(text_range)
    years_range, method_range = extract_experience_years(text_range, sections_range)
    assert years_range > 2.0
    assert method_range == "date_ranges"

    text_explicit = "SUMMARY\nBackend developer with 3+ years of experience in Java and SQL."
    sections_explicit = split_sections(text_explicit)
    years_explicit, method_explicit = extract_experience_years(text_explicit, sections_explicit)
    assert years_explicit == 3.0
    assert method_explicit == "explicit_phrase"


def test_jd_parser_separates_required_and_preferred(nlp_resources) -> None:
    nlp, matcher, alias_map, _, _ = nlp_resources
    jd_text = (DATA_DIR / "sample_jds" / "aws_cloud_developer.txt").read_text(encoding="utf-8")
    jd_data = parse_jd(jd_text, nlp, matcher, alias_map)

    assert "Python" in jd_data["required_skills"]
    assert "AWS" in jd_data["required_skills"]
    assert "Docker" in jd_data["required_skills"]
    assert "Kubernetes" in jd_data["preferred_skills"]
    assert "Terraform" in jd_data["preferred_skills"]
    assert set(jd_data["required_skills"]).isdisjoint(set(jd_data["preferred_skills"]))


def test_strong_fit_scores_higher_than_weak_fit(nlp_resources) -> None:
    nlp, matcher, alias_map, _, emb_model = nlp_resources
    jd_text = to_text(DATA_DIR / "sample_jds" / "aws_cloud_developer.txt")
    jd_data = parse_jd(jd_text, nlp, matcher, alias_map)

    strong_text = to_text(DATA_DIR / "sample_resumes" / "aarav_sharma.txt")
    weak_text = to_text(DATA_DIR / "sample_resumes" / "rohan_kulkarni.txt")

    strong_ext = extract(strong_text, nlp, matcher, alias_map)
    weak_ext = extract(weak_text, nlp, matcher, alias_map)

    strong_score = score_candidate(strong_ext, jd_data, nlp, emb_model)
    weak_score = score_candidate(weak_ext, jd_data, nlp, emb_model)

    assert strong_score["total"] > weak_score["total"]
    assert strong_score["breakdown"]["skills"] > weak_score["breakdown"]["skills"]


def test_no_matching_skills_gets_zero_and_no_crash(nlp_resources) -> None:
    nlp, matcher, alias_map, skill_to_category, emb_model = nlp_resources
    jd_text = to_text(DATA_DIR / "sample_jds" / "aws_cloud_developer.txt")
    jd_data = parse_jd(jd_text, nlp, matcher, alias_map)

    unrelated_text = (
        "Alex Rivera\nalex@example.com\n\nSUMMARY\n"
        "Experienced pastry chef specializing in artisan bread and croissants.\n\n"
        "EXPERIENCE\nHead Baker - Morning Oven Bakery\nJan 2022 - Jan 2024\n"
        "- Managed daily baking schedules and kitchen inventory."
    )
    ext = extract(unrelated_text, nlp, matcher, alias_map)
    sc = score_candidate(ext, jd_data, nlp, emb_model)
    summ = summarize_candidate(ext, skill_to_category, nlp, emb_model)

    assert sc["breakdown"]["skills"] == 0.0
    assert sc["matched_required"] == []
    assert 0.0 <= sc["total"] <= 100.0
    assert summ["headline"]


def test_pdf_and_docx_parsing() -> None:
    pdf_text = to_text(DATA_DIR / "sample_resumes" / "aarav_sharma.pdf")
    docx_text = to_text(DATA_DIR / "sample_resumes" / "priya_nair.docx")

    assert "Aarav Sharma" in pdf_text
    assert "AWS" in pdf_text
    assert "Priya Nair" in docx_text
    assert "Spring Boot" in docx_text


def test_degree_extraction_be_and_btech(nlp_resources) -> None:
    nlp, matcher, alias_map, _, _ = nlp_resources
    be_text = to_text(DATA_DIR / "sample_resumes" / "aarav_sharma.txt")
    be_ext = extract(be_text, nlp, matcher, alias_map)
    assert be_ext["education"]["degree"] == "B.E."
    assert be_ext["education"]["graduation_year"] == 2025

    btech_text = to_text(DATA_DIR / "sample_resumes" / "priya_nair.txt")
    btech_ext = extract(btech_text, nlp, matcher, alias_map)
    assert btech_ext["education"]["degree"] == "B.Tech"
    assert btech_ext["education"]["graduation_year"] == 2024

