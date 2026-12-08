# Build Spec: Resume Matcher and Summarizer

> **For the coding agent:** Build exactly this. Keep the code simple and readable: this project will be explained in an interview, so prefer clear code with short comments over clever code. Every module needs a top-of-file comment saying what it does and why. **Don't use any LLM API.** All extraction, scoring and summarising use classic NLP and ML techniques listed here.

---

## 1. What the app does (user's view)

1. A recruiter opens the app, **pastes a job description (JD)** or picks one of the sample JDs.
2. They **upload several resumes** (PDF, DOCX or TXT) or click "Load sample resumes".
3. They click **"Analyse"**. For each resume, the app:
   - **extracts** name, email, phone, education, years of experience, skills, and job titles/companies
   - **summarises** the resume in a structured card plus 3 key highlight sentences
   - **scores** it against the JD (0–100) with a breakdown: skills, semantic similarity, experience, education
4. A **ranking table** shows all candidates sorted by score, with matched skills (green) and missing required skills (red).
5. Clicking a candidate opens a **detail view**: full summary, score breakdown chart, matched/missing skills, and the resume sentences that best match the JD.
6. The JD itself is also parsed and shown: **required skills**, **nice-to-have skills**, minimum years of experience, degree requirement.
7. A **"Blind mode"** toggle hides names, emails and phones in the ranking table, to reduce bias.
8. A **"Download CSV"** button exports the ranking.

---

## 2. Tech stack (fixed, don't change)

| Part | Choice |
|---|---|
| UI | **Streamlit** (pure Python, no separate frontend) |
| File parsing | **pdfplumber** (PDF), **python-docx** (DOCX) |
| NLP | **spaCy** `en_core_web_sm` (tokenising, sentence splitting, NER, PhraseMatcher) |
| Embeddings | **sentence-transformers** `all-MiniLM-L6-v2` |
| Baseline / ML | **scikit-learn** (TF-IDF, cosine similarity) |
| Data | **pandas** |
| Charts | Streamlit's built-in `st.bar_chart` |

`requirements.txt`: `streamlit`, `pdfplumber`, `python-docx`, `spacy`, `sentence-transformers`, `scikit-learn`, `pandas`, `numpy`.
Setup also needs: `python -m spacy download en_core_web_sm`.

**Fallback:** if sentence-transformers can't load, semantic similarity falls back to TF-IDF cosine and the UI shows a small warning. The app must still run.

---

## 3. Project structure

```
resume-matcher/
├── app.py                    # Streamlit UI
├── matcher/
│   ├── __init__.py
│   ├── parsing.py            # file -> plain text
│   ├── extract.py            # info extraction from resume text
│   ├── jd_parser.py          # parse the job description
│   ├── skills.py             # skill taxonomy loading + PhraseMatcher
│   ├── scoring.py            # relevance scoring + explanation
│   ├── summarize.py          # structured + extractive summary
│   └── embeddings.py         # model loading (cached) + fallback
├── data/
│   ├── skills.json           # skill taxonomy with aliases (see §4.1)
│   ├── sample_jds/           # 2 JDs as .txt (see §4.2)
│   └── sample_resumes/       # 6 resumes as .txt (see §4.3), plus 2 converted to .pdf/.docx
├── evaluate.py               # compares app ranking to expected ranking (see §8)
├── tests/
│   └── test_matcher.py
├── requirements.txt
└── README.md
```

---

## 4. Data

### 4.1 `data/skills.json`
About **120 skills**, each with a canonical name, category and aliases:
```json
{ "name": "JavaScript", "category": "Programming", "aliases": ["javascript", "js", "es6", "ecmascript"] }
```
Categories: `Programming`, `Web`, `Database`, `AI/ML`, `Cloud`, `CRM/Salesforce`, `Tools`, `Soft Skills`.
Must include: Python, Java, C++, JavaScript, HTML, CSS, React, Node.js, Spring Boot, SQL, SOQL, MySQL, PostgreSQL, MongoDB, Salesforce, Apex, Lightning Web Components, Agentforce, Machine Learning, Deep Learning, NLP, scikit-learn, TensorFlow, PyTorch, Pandas, AWS, Azure, Docker, Git, REST APIs, OOP, Data Structures, Communication, Teamwork.

### 4.2 Sample JDs (`data/sample_jds/`)
1. `salesforce_ai_developer.txt`: a fresher role needing Java, Python, OOP, HTML/CSS/JS, SOQL, plus AI/ML and NLP basics. Clearly separate **"Required"** and **"Nice to have"** sections. Mention 0–1 years of experience and a B.E./B.Tech degree.
2. `data_scientist.txt`: Python, ML, Pandas, scikit-learn, SQL, 2+ years.

### 4.3 Sample resumes (`data/sample_resumes/`)
**Six realistic, fictional** resumes in different formats and styles (some with clear section headings, some messy). Design them so the expected ranking for the Salesforce JD is obvious:
1. Strong fit: Java, Python, SOQL, Salesforce Trailhead, NLP project
2. Good fit: Java, Python, web, ML, no SOQL
3. Medium: MERN full-stack only
4. Medium: data science, Python, ML, no Java
5. Weak: mechanical engineer with AutoCAD
6. Tricky: uses aliases and different wording ("JS", "ECMAScript", "Salesforce Object Query Language", "built predictive models") to test alias and semantic matching

Store the expected ranking in `data/expected_ranking.json`.

---

## 5. Pipeline (the core, so build it carefully)

### 5.1 Parsing (`parsing.py`)
`to_text(uploaded_file) -> str`: PDF via pdfplumber (join pages), DOCX via python-docx (paragraphs + table cells), TXT as UTF-8. Normalise whitespace and bullet characters. If no text is extracted (e.g. a scanned PDF), raise a clear error that the UI shows.

### 5.2 Information extraction (`extract.py`)
`extract(text) -> dict` with:
- **email, phone:** regex (Indian and international phone formats)
- **name:** first `PERSON` entity from spaCy NER in the first 5 lines; fall back to the first non-empty line
- **sections:** split by common headings (Education, Experience, Projects, Skills, Certifications, Summary) using a case-insensitive regex
- **skills:** spaCy **PhraseMatcher** (attr `LOWER`) built from all aliases in `skills.json` → map to canonical names, deduplicate
- **education:** detect degrees (B.E., B.Tech, M.Tech, MCA, B.Sc, M.Sc, PhD) and graduation year
- **years of experience:** (a) explicit phrases like "3+ years"; otherwise (b) sum date ranges in the Experience section ("Jun 2023 – Present", "2021-2022"), treating "Present" as today. Return a float and record which method was used.
- **titles / companies:** `ORG` entities and title keywords (Intern, Developer, Engineer, Analyst) from the Experience section

### 5.3 JD parsing (`jd_parser.py`)
`parse_jd(text) -> dict`: skills via the same PhraseMatcher. Skills in a section headed "Required"/"Must have" are **required**; skills under "Nice to have"/"Preferred"/"Bonus" are **preferred**. With no such headings, treat all skills as required. Also extract minimum years (`(\d+)\+?\s*years`) and the degree requirement.

### 5.4 Scoring (`scoring.py`)
Final score out of 100, with fixed weights, shown in the UI and README:

| Component | Weight | How |
|---|---|---|
| **Skill match** | 50 | `(matched_required / total_required) * 0.8 + (matched_preferred / total_preferred) * 0.2`. If there are no preferred skills, required counts for 100%. |
| **Semantic similarity** | 30 | Embed the JD and each resume **sentence**; for each JD requirement sentence take the best-matching resume sentence; average those max cosine scores. Rescale from [0.2, 0.8] to [0, 1], clamped. |
| **Experience fit** | 10 | 1.0 if years ≥ required; otherwise `years / required` (if required is 0, everyone gets 1.0) |
| **Education fit** | 10 | 1.0 if the degree requirement is met, 0.5 if unknown, 0 if not met |

Return `{ total, breakdown: {skills, semantic, experience, education}, matched_required, missing_required, matched_preferred, top_matching_sentences: [(jd_sentence, resume_sentence, score) x3] }`.

Also compute a **TF-IDF cosine baseline score** (whole JD vs whole resume) and show it in the detail view as "Baseline (TF-IDF)", so the improvement from the full method is visible.

### 5.5 Summary (`summarize.py`)
- **Structured summary:** a card built from the extracted fields: name, degree + year, years of experience, top 8 skills grouped by category, latest role.
- **Extractive highlights:** pick the 3 most representative sentences using **embedding centrality** (a TextRank-style method): embed all sentences, build a cosine-similarity matrix, score each sentence by its mean similarity to the others, take the top 3, and keep them in original order. Skip sentences under 6 words and contact-info lines.
- A one-line **auto headline**, built from a template: "{degree} graduate with {n} years' experience in {top 3 skills}".

### 5.6 Performance
Load spaCy and the embedding model once with `@st.cache_resource`. Cache per-file extraction with `@st.cache_data` keyed on file content.

---

## 6. UI (`app.py`)
- **Sidebar:** JD selector (sample or paste), resume uploader (multi-file), "Load sample resumes" button, Blind mode toggle, weight sliders (default 50/30/10/10, auto-normalised to sum to 100)
- **Main, top:** parsed JD card (required / preferred skills as chips, min years, degree)
- **Main, middle:** ranking table (rank, candidate or "Candidate 1..n" in blind mode, score, skills %, semantic %, missing required skills), plus a CSV download button
- **Main, bottom:** select a candidate → summary card, highlights, score breakdown bar chart, matched/missing skills chips, top 3 matching sentence pairs, baseline TF-IDF score
- Show friendly errors for unreadable files; one bad file shouldn't stop the others

---

## 7. Fairness / privacy
- Blind mode hides name, email and phone in all ranking views.
- Name, email, phone, gender words and age are **never** used in scoring. Add a comment in `scoring.py` saying so.
- Uploaded files stay in memory only and are never written to disk.

---

## 8. Evaluation (`evaluate.py`)
Run the pipeline on the 6 sample resumes against the Salesforce JD, print the ranking and the score breakdown, and compare with `expected_ranking.json` using **Spearman rank correlation** (`scipy.stats.spearmanr`, so add `scipy` to requirements) and **top-1 accuracy**. Do the same for the TF-IDF baseline and print both, so we can say how much better the full method is.

---

## 9. Tests (`tests/test_matcher.py`, pytest)
- Email and phone regex extract correctly from a sample line
- Alias matching: "JS" and "ECMAScript" both map to JavaScript; "Salesforce Object Query Language" maps to SOQL
- Experience: "Jun 2023 – Present" gives > 2 years; "3+ years of experience" gives 3
- The JD parser separates required and preferred skills
- Strong-fit sample resume scores higher than the weak-fit one
- A resume with no matching skills gets skill score 0 and doesn't crash

---

## 10. README must include
1. One-paragraph overview
2. Setup: `python -m venv venv` → activate (Windows: `venv\Scripts\activate`) → `pip install -r requirements.txt` → `python -m spacy download en_core_web_sm` → `streamlit run app.py`
3. Note that the first run downloads the ~90 MB embedding model
4. Pipeline diagram (ASCII): File → Text → Extraction (regex + NER + PhraseMatcher) → JD parsing → Scoring (skills + embeddings + experience + education) → Summary → Ranking
5. The scoring formula table
6. Evaluation results from `evaluate.py` (full method vs TF-IDF baseline)
7. Limitations + future work (see Part 2)

---

## 11. Build order
1. `skills.json`, sample JDs and resumes, expected ranking
2. `parsing.py`, `skills.py`, `extract.py`, and test them on the samples
3. `jd_parser.py`, `embeddings.py`, `scoring.py`
4. `evaluate.py`. **Run it and confirm the strong-fit resume ranks #1** before building the UI.
5. `summarize.py`
6. `app.py`
7. Tests, README

---
---

# Part 2: Study notes (for me, not the agent)

## How it works, in one breath
Resume file → **plain text** → **extract** contact info (regex), name and companies (**NER**), skills (**PhraseMatcher** + alias dictionary), experience (date maths) → parse the **JD** into required/preferred skills → **score**: skill overlap + **semantic similarity** with sentence embeddings + experience + education → **summarise** with a structured card + top 3 central sentences → **rank** everyone.

## 30-second HR pitch
> "It's a tool that helps recruiters screen resumes. You give it a job description and a set of resumes, and it extracts each candidate's skills, education and experience, scores how well they match the job out of 100, and ranks them. It explains every score, so you can see which required skills are matched or missing, and it writes a short summary of each resume. It uses NLP techniques like named-entity recognition and sentence embeddings, so it understands that 'JS' means JavaScript and that 'built predictive models' relates to machine learning. There's also a blind mode that hides names to reduce bias."

**Why it fits LevelShift:** it's an AI layer over business records, the same pattern as Agentforce working over CRM data. A Salesforce org with a recruiting app would store candidates as records, and a tool like this would score them.

## Concepts to know (one-liners)
- **Information extraction:** pulling structured fields (name, skills, dates) out of unstructured text.
- **Regex:** pattern matching, used for emails and phone numbers that have a fixed shape.
- **NER (Named Entity Recognition):** spaCy labels spans as PERSON, ORG, DATE and so on. Used for name and companies.
- **PhraseMatcher:** fast lookup of a list of phrases in text. With an alias dictionary it handles "JS" → JavaScript.
- **Why a skill dictionary rather than ML for skills?** It's precise, explainable and easy to extend. ML extraction needs labelled data we don't have.
- **TF-IDF cosine (baseline):** compares word overlap. It misses synonyms: "ML" vs "machine learning" scores zero.
- **Sentence embeddings:** a model turns each sentence into a 384-number vector where similar meanings sit close together. **Cosine similarity** measures how close.
- **Why sentence-level, not whole-document?** Averaging a whole resume into one vector blurs it. Matching each JD requirement to its best resume sentence is sharper, and you can show *which* sentence matched.
- **Weighted scoring:** a transparent formula instead of a black box, so recruiters can trust and adjust it.
- **Extractive vs abstractive summary:** extractive picks real sentences from the text (safe, no made-up facts); abstractive writes new text (like an LLM, which can hallucinate). We chose extractive.
- **TextRank / centrality:** the sentences most similar to all the others are the most representative.
- **Spearman correlation:** measures how close two rankings are (1 = identical order).
- **Bias:** models can learn unfair patterns from names, gender or colleges. We exclude personal fields from scoring and offer blind mode.

## Backup Q&A
**How accurate is it?**
→ Quote `evaluate.py`: Spearman score and top-1 for the full method vs the TF-IDF baseline. Add: "It's only six test resumes, so it's a sanity check, not a real benchmark."

**Why not just use ChatGPT?**
→ Cost per resume, data privacy (resumes are personal data), and consistency: an LLM can give different scores on different runs, and it's hard to explain. Ours is deterministic and every point is traceable. An LLM could be a later add-on for writing summaries.

**What was hard?**
→ Messy resume formats: PDFs with columns, inconsistent headings, different date formats for experience. Mention a real case you hit.

**How do you handle synonyms?**
→ Two layers: an alias dictionary for exact variants (JS, ECMAScript), and embeddings for meaning ("built predictive models" ≈ machine learning).

**What about bias?**
→ Personal fields never go into the score, and blind mode hides them. The weights are visible and adjustable.

**How would you improve it?**
→ Learn the weights from recruiter decisions, train a custom NER model for skills, support more languages, handle scanned PDFs with OCR, integrate with an ATS or Salesforce.

## Limitations (say these confidently)
- Small, fictional evaluation set
- The skill dictionary needs maintaining as new tech appears
- Experience calculation can misread unusual date formats
- Scanned (image) PDFs aren't supported without OCR
