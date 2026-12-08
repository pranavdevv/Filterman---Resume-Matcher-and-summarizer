# Resume Matcher and Summarizer

A deterministic, explainable resume screening and summarization tool built with classic NLP and sentence embeddings—with zero LLM API calls. Recruiters paste or select a job description, upload resumes (PDF, DOCX, or TXT), and receive a ranked candidate table, matched and missing skill breakdowns, sentence-level semantic evidence, extractive highlight summaries, CSV export, and a bias-reducing Blind Mode.

## Setup

```bash
python -m venv venv

# Windows:
venv\Scripts\activate
# macOS / Linux:
# source venv/bin/activate

pip install -r requirements.txt
python -m spacy download en_core_web_sm
streamlit run app.py
```

> **Note:** On the first run, `sentence-transformers` downloads the `all-MiniLM-L6-v2` embedding model (~90 MB). Subsequent runs load from the local cache. If the embedding model cannot be loaded, the application automatically falls back to TF-IDF cosine similarity and displays a warning banner.

## Pipeline Architecture

```text
+-------------------+     +------------------------------------------+
| Resume File       | --> | Text Extraction (parsing.py)             |
| (PDF/DOCX/TXT)    |     | pdfplumber / python-docx / UTF-8         |
+-------------------+     +------------------------------------------+
                                         |
                                         v
                          +------------------------------------------+
                          | Information Extraction (extract.py)      |
                          | Regex (email/phone/dates) + spaCy NER    |
                          | + PhraseMatcher (skills.json aliases)    |
                          +------------------------------------------+
                                         |
+-------------------+                    v
| Job Description   | --> +------------------------------------------+
| (JD Text)         |     | JD Parsing (jd_parser.py)                |
+-------------------+     | Required vs Preferred skills, yrs, deg   |
                          +------------------------------------------+
                                         |
                                         v
                          +------------------------------------------+
                          | Scoring (scoring.py)                     |
                          | Skills + Embeddings + Experience + Edu   |
                          | (+ whole-doc TF-IDF baseline)            |
                          +------------------------------------------+
                                         |
                                         v
                          +------------------------------------------+
                          | Summary & Ranking (summarize.py, app.py) |
                          | Structured card + TextRank centrality    |
                          | highlights + Blind Mode + CSV export     |
                          +------------------------------------------+
```

## Scoring Formula

Default weights sum to 100 and can be adjusted in the UI sidebar (auto-normalized):

| Component | Default Weight | How it is computed |
|---|---|---|
| **Skill match** | 50 | `(matched_required / total_required) * 0.8 + (matched_preferred / total_preferred) * 0.2`. If no preferred skills are listed, required skills account for 100%. |
| **Semantic similarity** | 30 | Embed each JD requirement sentence and resume sentence with `all-MiniLM-L6-v2`; take the max cosine similarity per JD sentence, average them, and rescale `[0.2, 0.8]` to `[0, 1]` (clamped). |
| **Experience fit** | 10 | `1.0` if candidate years ≥ required years; otherwise `years / required` (`1.0` if required is `0`). |
| **Education fit** | 10 | `1.0` if degree requirement is met, `0.5` if candidate degree is unknown, `0.0` if below requirement. |

Personal identifiers (name, email, phone, gender words, and age) are **never** used in scoring. Uploaded files are processed in memory only and are never written to disk.

## Evaluation Results

Running `python evaluate.py` against `data/sample_jds/aws_cloud_developer.txt` across the 6 fictional sample resumes in `data/sample_resumes/`:

| Method | Spearman Rank Correlation | Top-1 Accuracy |
|---|---|---|
| **Full Method** (Skills + Embeddings + Experience + Education) | **1.000** | **100%** |
| **TF-IDF Baseline** (whole JD vs whole resume) | 0.829 | 100% |

The full pipeline ranks the alias-heavy candidate (`vikram_patel.txt`, using terms like `"JS"`, `"ECMAScript"`, `"Amazon Web Services"`, `"containers"`, `"Ubuntu"`, and `"predictive models"`) at **#2** (`69.8/100`), whereas bag-of-words TF-IDF drops that candidate to **#4** (`13.5/100`).

## Running Tests & Evaluation

```bash
pytest
python evaluate.py
```

## Limitations & Future Work

- **Small evaluation set:** The included benchmark consists of 6 fictional resumes and 2 job descriptions as a sanity check rather than a large-scale recruitment benchmark.
- **Static skill taxonomy:** `data/skills.json` (~120 skills) requires periodic updates as new frameworks and tools emerge.
- **Date format sensitivity:** Unusual or ambiguous employment date formats can cause experience duration estimates to miss edge cases.
- **No OCR for scanned PDFs:** Image-only PDFs without an embedded text layer raise a clear error; OCR support (e.g., Tesseract) is a future enhancement.
- **Future improvements:** Trainable or learned scoring weights from historical hiring feedback, custom skill NER models, multilingual support, and ATS/CRM integrations.
