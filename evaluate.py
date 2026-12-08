"""Evaluate the full scoring pipeline and TF-IDF baseline against expected rankings.

Why: Measures how closely the automated ranking matches human expectations on the
six sample resumes using Spearman rank correlation and top-1 accuracy.
"""

from __future__ import annotations

import json
from pathlib import Path

from scipy.stats import spearmanr

from matcher.embeddings import load_embedding_model, load_spacy_model
from matcher.extract import extract
from matcher.jd_parser import parse_jd
from matcher.parsing import to_text
from matcher.scoring import score_candidate
from matcher.skills import build_skill_matcher

DATA_DIR = Path(__file__).resolve().parent / "data"


def main() -> None:
    expected_path = DATA_DIR / "expected_ranking.json"
    with expected_path.open("r", encoding="utf-8") as f:
        expected_cfg = json.load(f)

    jd_path = DATA_DIR / "sample_jds" / expected_cfg["jd_file"]
    expected_order: list[str] = expected_cfg["expected_order"]

    nlp = load_spacy_model()
    matcher, alias_to_canonical, _ = build_skill_matcher(nlp)
    emb_model, warning_msg = load_embedding_model()
    if warning_msg:
        print(f"[WARNING] {warning_msg}")

    jd_text = to_text(jd_path)
    jd_data = parse_jd(jd_text, nlp, matcher, alias_to_canonical)

    print(f"Job Description: {jd_path.name}")
    print(f"Required skills ({len(jd_data['required_skills'])}): {jd_data['required_skills']}")
    print(f"Preferred skills ({len(jd_data['preferred_skills'])}): {jd_data['preferred_skills']}")
    print(f"Min years: {jd_data['min_years']} | Min degree level: {jd_data['min_degree_level']}")
    print("-" * 78)

    results = []
    resumes_dir = DATA_DIR / "sample_resumes"
    for filename in expected_order:
        resume_path = resumes_dir / filename
        resume_text = to_text(resume_path)
        extracted = extract(resume_text, nlp, matcher, alias_to_canonical)
        scored = score_candidate(extracted, jd_data, nlp, emb_model)
        results.append(
            {
                "file": filename,
                "name": extracted["name"],
                "total": scored["total"],
                "breakdown": scored["breakdown"],
                "baseline_tfidf": scored["baseline_tfidf"],
                "matched_required": scored["matched_required"],
                "missing_required": scored["missing_required"],
            }
        )

    full_sorted = sorted(results, key=lambda r: r["total"], reverse=True)
    tfidf_sorted = sorted(results, key=lambda r: r["baseline_tfidf"], reverse=True)

    print("\nFull Method Ranking:")
    for rank, item in enumerate(full_sorted, start=1):
        bd = item["breakdown"]
        print(
            f"  #{rank} {item['file']:20s} | Total: {item['total']:5.1f} | "
            f"Skills: {bd['skills']:5.1f}% | Sem: {bd['semantic']:5.1f}% | "
            f"Exp: {bd['experience']:5.1f}% | Edu: {bd['education']:5.1f}% | "
            f"TF-IDF: {item['baseline_tfidf']:5.1f}"
        )

    print("\nTF-IDF Baseline Ranking:")
    for rank, item in enumerate(tfidf_sorted, start=1):
        print(f"  #{rank} {item['file']:20s} | TF-IDF Score: {item['baseline_tfidf']:5.1f}")

    expected_ranks = list(range(1, len(expected_order) + 1))
    full_rank_map = {item["file"]: rank for rank, item in enumerate(full_sorted, start=1)}
    tfidf_rank_map = {item["file"]: rank for rank, item in enumerate(tfidf_sorted, start=1)}

    full_ranks = [full_rank_map[f] for f in expected_order]
    tfidf_ranks = [tfidf_rank_map[f] for f in expected_order]

    full_spearman = float(spearmanr(expected_ranks, full_ranks).statistic)
    tfidf_spearman = float(spearmanr(expected_ranks, tfidf_ranks).statistic)

    full_top1 = 1.0 if full_sorted[0]["file"] == expected_order[0] else 0.0
    tfidf_top1 = 1.0 if tfidf_sorted[0]["file"] == expected_order[0] else 0.0

    print("\n" + "=" * 78)
    print(f"Expected order: {expected_order}")
    print(f"Full method   -> Spearman: {full_spearman:.3f} | Top-1 accuracy: {full_top1:.0%}")
    print(f"TF-IDF base   -> Spearman: {tfidf_spearman:.3f} | Top-1 accuracy: {tfidf_top1:.0%}")


if __name__ == "__main__":
    main()
