"""Streamlit web UI for the Resume Matcher and Summarizer application.

Why: Lets recruiters upload resumes (or load samples), parse a job description,
adjust scoring weights, toggle blind mode, and inspect candidate rankings and summaries.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from matcher.embeddings import load_embedding_model, load_spacy_model
from matcher.extract import extract
from matcher.jd_parser import parse_jd
from matcher.parsing import to_text
from matcher.scoring import score_candidate
from matcher.skills import build_skill_matcher
from matcher.summarize import summarize_candidate

DATA_DIR = Path(__file__).resolve().parent / "data"
SAMPLE_JDS_DIR = DATA_DIR / "sample_jds"
SAMPLE_RESUMES_DIR = DATA_DIR / "sample_resumes"


@st.cache_resource(show_spinner="Loading NLP and embedding models...")
def get_models():
    """Load spaCy, PhraseMatcher, and SentenceTransformer once across sessions."""
    nlp = load_spacy_model()
    matcher, alias_to_canonical, skill_to_category = build_skill_matcher(nlp)
    emb_model, emb_warning = load_embedding_model()
    return nlp, matcher, alias_to_canonical, skill_to_category, emb_model, emb_warning


@st.cache_data(show_spinner=False)
def extract_cached(file_bytes: bytes, filename: str) -> dict[str, Any]:
    """Parse and extract structured fields from file bytes, cached on content."""

    class _InMemoryFile:
        def __init__(self, content: bytes, name: str) -> None:
            self._content = content
            self.name = name

        def getvalue(self) -> bytes:
            return self._content

    nlp, matcher, alias_to_canonical, _, _, _ = get_models()
    text = to_text(_InMemoryFile(file_bytes, filename))
    return extract(text, nlp, matcher, alias_to_canonical)


def _render_chips(items: list[str], bg: str, fg: str) -> str:
    """Render a list of skill labels as styled HTML pills."""
    if not items:
        return "<span style='color:#6b7280;'>None</span>"
    pills = []
    for item in items:
        safe = html.escape(item)
        pills.append(
            f"<span style='display:inline-block;background:{bg};color:{fg};"
            f"padding:2px 9px;border-radius:12px;font-size:0.84rem;"
            f"margin:2px 4px 2px 0;font-weight:500;'>{safe}</span>"
        )
    return "".join(pills)


def _format_degrees(degrees: list[str]) -> str:
    if not degrees:
        return "Any / Not specified"
    return " / ".join(degrees)


def main() -> None:
    st.set_page_config(
        page_title="Resume Matcher & Summarizer",
        page_icon="📄",
        layout="wide",
    )

    st.title("Resume Matcher & Summarizer")
    st.caption(
        "Classic NLP + sentence-embedding candidate screening with explainable scoring and blind review."
    )

    try:
        nlp, matcher, alias_to_canonical, skill_to_category, emb_model, emb_warning = get_models()
    except RuntimeError as exc:
        st.error(str(exc))
        st.stop()

    if emb_warning:
        st.warning(emb_warning)

    # --- Sidebar controls ---
    with st.sidebar:
        st.header("1. Job Description")
        sample_jd_files = sorted(SAMPLE_JDS_DIR.glob("*.txt"))
        jd_options = {
            "AWS Cloud & AI Developer (Sample)": SAMPLE_JDS_DIR / "aws_cloud_developer.txt",
            "Data Scientist (Sample)": SAMPLE_JDS_DIR / "data_scientist.txt",
        }
        # Include any additional sample JD files dynamically if present.
        for path in sample_jd_files:
            if path not in jd_options.values():
                jd_options[path.stem.replace("_", " ").title()] = path

        jd_choice = st.selectbox(
            "Choose JD source",
            options=[*jd_options.keys(), "Paste custom JD"],
        )

        if jd_choice == "Paste custom JD":
            jd_text = st.text_area(
                "Paste job description",
                height=220,
                placeholder="Paste job title, Required skills, Nice to have skills, years, and degree...",
            )
        else:
            default_jd = jd_options[jd_choice].read_text(encoding="utf-8")
            jd_text = st.text_area("Job Description (editable)", value=default_jd, height=220)

        st.header("2. Resumes")
        uploaded_files = st.file_uploader(
            "Upload resumes (PDF, DOCX, TXT)",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
        )
        if st.button("Load sample resumes", use_container_width=True):
            sample_paths = sorted(SAMPLE_RESUMES_DIR.glob("*.txt"))
            st.session_state["sample_resumes"] = [
                (p.name, p.read_bytes()) for p in sample_paths
            ]
            st.session_state["use_samples"] = True
            st.success(f"Loaded {len(sample_paths)} sample resumes.")

        if uploaded_files:
            st.session_state["use_samples"] = False

        st.header("3. Scoring & Privacy")
        blind_mode = st.toggle("Blind mode (hide name, email, phone)", value=False)

        st.markdown("**Scoring weights** (auto-normalized to 100%)")
        w_skills = st.slider("Skills", min_value=0, max_value=100, value=50, step=5)
        w_semantic = st.slider("Semantic similarity", min_value=0, max_value=100, value=30, step=5)
        w_exp = st.slider("Experience fit", min_value=0, max_value=100, value=10, step=5)
        w_edu = st.slider("Education fit", min_value=0, max_value=100, value=10, step=5)

        raw_sum = w_skills + w_semantic + w_exp + w_edu
        if raw_sum > 0:
            st.caption(
                f"Active weights: Skills {w_skills / raw_sum:.0%} · "
                f"Semantic {w_semantic / raw_sum:.0%} · "
                f"Exp {w_exp / raw_sum:.0%} · "
                f"Edu {w_edu / raw_sum:.0%}"
            )
        else:
            st.caption("All sliders at 0; falling back to default 50/30/10/10.")

        analyse_clicked = st.button("Analyse", type="primary", use_container_width=True)

    # Determine active resume inputs (kept in memory only).
    active_inputs: list[tuple[str, bytes]] = []
    if uploaded_files:
        active_inputs = [(f.name, f.getvalue()) for f in uploaded_files]
    elif st.session_state.get("use_samples") and st.session_state.get("sample_resumes"):
        active_inputs = st.session_state["sample_resumes"]

    if analyse_clicked:
        if not jd_text.strip():
            st.error("Please provide or select a job description before analysing.")
        elif not active_inputs:
            st.error("Please upload at least one resume or click 'Load sample resumes'.")
        else:
            st.session_state["analysed_jd_text"] = jd_text
            st.session_state["analysed_inputs"] = active_inputs
            st.session_state["has_analysed"] = True

    if not st.session_state.get("has_analysed"):
        st.info(
            "Select or paste a job description, upload resumes (or click **Load sample resumes**), "
            "and click **Analyse** to rank candidates."
        )
        return

    run_jd_text: str = st.session_state["analysed_jd_text"]
    run_inputs: list[tuple[str, bytes]] = st.session_state["analysed_inputs"]

    jd_data = parse_jd(run_jd_text, nlp, matcher, alias_to_canonical)
    weights = {
        "skills": float(w_skills),
        "semantic": float(w_semantic),
        "experience": float(w_exp),
        "education": float(w_edu),
    }

    # --- Top section: Parsed JD Card ---
    st.subheader("Parsed Job Description")
    jd_col1, jd_col2, jd_col3 = st.columns([2, 2, 1])
    with jd_col1:
        st.markdown("**Required Skills**")
        st.markdown(
            _render_chips(jd_data["required_skills"], "#dbeafe", "#1e3a8a"),
            unsafe_allow_html=True,
        )
    with jd_col2:
        st.markdown("**Nice-to-have Skills**")
        st.markdown(
            _render_chips(jd_data["preferred_skills"], "#fef3c7", "#92400e"),
            unsafe_allow_html=True,
        )
    with jd_col3:
        min_yrs = jd_data["min_years"]
        st.metric("Min Experience", f"{min_yrs:g} yrs" if min_yrs > 0 else "0+ yrs")
        st.markdown(f"**Degree:** {_format_degrees(jd_data['required_degrees'])}")

    st.divider()

    # --- Parse, extract, score, and summarize each resume ---
    candidates: list[dict[str, Any]] = []
    file_errors: list[str] = []

    for filename, file_bytes in run_inputs:
        try:
            extracted = extract_cached(file_bytes, filename)
            scored = score_candidate(extracted, jd_data, nlp, emb_model, weights=weights)
            summary = summarize_candidate(extracted, skill_to_category, nlp, emb_model)
            candidates.append(
                {
                    "filename": filename,
                    "extracted": extracted,
                    "scored": scored,
                    "summary": summary,
                }
            )
        except Exception as exc:  # noqa: BLE001 - isolate bad files from the batch.
            file_errors.append(f"{filename}: {exc}")

    for err in file_errors:
        st.error(f"Skipped unreadable file — {err}")

    if not candidates:
        st.warning("No readable resumes could be analysed.")
        return

    candidates.sort(key=lambda item: item["scored"]["total"], reverse=True)

    # Assign display names respecting Blind mode.
    for rank, item in enumerate(candidates, start=1):
        item["rank"] = rank
        item["display_name"] = (
            f"Candidate {rank}" if blind_mode else item["extracted"]["name"]
        )

    # --- Middle section: Ranking table + CSV export ---
    st.subheader("Candidate Ranking")

    table_rows = []
    for item in candidates:
        sc = item["scored"]
        bd = sc["breakdown"]
        table_rows.append(
            {
                "Rank": item["rank"],
                "Candidate": item["display_name"],
                "Score": sc["total"],
                "Skills %": bd["skills"],
                "Semantic %": bd["semantic"],
                "Exp %": bd["experience"],
                "Edu %": bd["education"],
                "Matched Required": ", ".join(sc["matched_required"]) or "None",
                "Missing Required Skills": ", ".join(sc["missing_required"]) or "None",
            }
        )

    df = pd.DataFrame(table_rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    # Quick visual chips per ranked candidate for matched (green) & missing (red) skills.
    with st.expander("Skill match overview across ranked candidates", expanded=False):
        for item in candidates:
            sc = item["scored"]
            st.markdown(f"**#{item['rank']} {item['display_name']}** ({sc['total']}/100)")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(
                    "Matched: " + _render_chips(sc["matched_required"], "#dcfce7", "#166534"),
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown(
                    "Missing: " + _render_chips(sc["missing_required"], "#fee2e2", "#991b1b"),
                    unsafe_allow_html=True,
                )

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download CSV",
        data=csv_bytes,
        file_name="resume_ranking.csv",
        mime="text/csv",
    )

    st.divider()

    # --- Bottom section: Candidate Detail View ---
    st.subheader("Candidate Detail View")
    label_to_item = {
        f"#{item['rank']} — {item['display_name']} ({item['scored']['total']}/100)": item
        for item in candidates
    }
    selected_label = st.selectbox("Select a candidate", options=list(label_to_item.keys()))
    selected = label_to_item[selected_label]

    ext = selected["extracted"]
    sc = selected["scored"]
    summ = selected["summary"]

    left_col, right_col = st.columns([1.2, 1])

    with left_col:
        st.markdown(f"### {selected['display_name']}")
        st.info(summ["headline"])

        if blind_mode:
            st.caption("Blind mode enabled: name, email, and phone are hidden.")
        else:
            contact_parts = [p for p in [ext["email"], ext["phone"]] if p]
            if contact_parts:
                st.markdown(" · ".join(contact_parts))

        m1, m2, m3 = st.columns(3)
        m1.metric("Overall Score", f"{sc['total']} / 100")
        m2.metric("Experience", f"{ext['years_experience']:g} yrs")
        m3.metric("Education", summ["degree_display"])

        st.markdown(f"**Latest Role:** {summ['latest_role']}")

        st.markdown("**Top Skills by Category**")
        if summ["top_skills_by_category"]:
            for cat, cat_skills in summ["top_skills_by_category"].items():
                st.markdown(f"- **{cat}:** {', '.join(cat_skills)}")
        else:
            st.markdown("_No taxonomy skills detected._")

        st.markdown("**Key Highlight Sentences (Extractive)**")
        if summ["highlights"]:
            for sent in summ["highlights"]:
                st.markdown(f"- {sent}")
        else:
            st.markdown("_Not enough sentence data to extract highlights._")

    with right_col:
        st.markdown("#### Score Breakdown (%)")
        breakdown_df = pd.DataFrame(
            {"Score (%)": [sc["breakdown"]["skills"], sc["breakdown"]["semantic"], sc["breakdown"]["experience"], sc["breakdown"]["education"]]},
            index=["Skills", "Semantic", "Experience", "Education"],
        )
        st.bar_chart(breakdown_df)

        st.caption(
            f"**Baseline (TF-IDF):** {sc['baseline_tfidf']} / 100  |  "
            f"**Full Score:** {sc['total']} / 100"
        )

        st.markdown("**Matched Required Skills**")
        st.markdown(
            _render_chips(sc["matched_required"], "#dcfce7", "#166534"),
            unsafe_allow_html=True,
        )
        st.markdown("**Missing Required Skills**")
        st.markdown(
            _render_chips(sc["missing_required"], "#fee2e2", "#991b1b"),
            unsafe_allow_html=True,
        )
        st.markdown("**Matched Nice-to-Have Skills**")
        st.markdown(
            _render_chips(sc["matched_preferred"], "#dbeafe", "#1e3a8a"),
            unsafe_allow_html=True,
        )

    st.markdown("#### Top Matching Resume Sentences vs Job Description")
    if sc["top_matching_sentences"]:
        for idx, (jd_sent, res_sent, sim_score) in enumerate(sc["top_matching_sentences"], start=1):
            with st.container(border=True):
                st.markdown(f"**Match #{idx}** — Cosine similarity: `{sim_score:.3f}`")
                st.markdown(f"**JD:** {jd_sent}")
                st.markdown(f"**Resume:** {res_sent}")
    else:
        st.markdown("_No sentence pairs available._")


if __name__ == "__main__":
    main()
