# AI Resume Analyzer and Job Recommendation System

Upload a PDF or DOCX resume and compare its documented skills against six entry-level role profiles. The dashboard shows the strongest matches, the requirements for a selected target, and a practical exercise for each skill gap.

## Run locally

From this folder with Python 3.12:

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the printed local URL. Turn on **Use sample resume**, or upload a text-based PDF or DOCX up to 10 MB. Use **Skill gaps & plan** for weekly exercises, **Experience** for work or internship details, and **Education & projects** for the other detected sections. **Download analysis** saves the scores, resume details, and plan as Markdown.

The [sample resumes](sample_resumes/) are fictional and contain no personal contact details. The [project report](report.pdf) describes the design and results, and the [demo](demo.mp4) walks through the dashboard.

## Architecture

```mermaid
flowchart LR
    A[PDF or DOCX] --> B[Text extraction and normalization]
    B --> C[Skill aliases and resume sections]
    D[Role requirements CSV] --> E[TF-IDF and cosine similarity]
    C --> E
    E --> F[Ranked roles and required skill gaps]
    F --> G[Streamlit results and downloadable plan]
```

`data/skill_dictionary.csv` holds 38 canonical skills, aliases, and practice exercises. `data/job_roles.csv` holds six manually written role profiles. The parser checks every PDF page or DOCX paragraph and table. Section labels provide context for detected skills, such as Projects or Experience.

Each skill occupies one TF-IDF feature. The matcher fits IDF on the six role profiles, then compares each profile against the skills found for that role with cosine similarity. An unrelated skill cannot lower a role score. The number of skills found is reported separately because IDF gives extra weight to skills listed in fewer roles. Scores estimate documented alignment and are intended for student guidance. Upload bytes stay in app memory. Identifiable fields recognized by the cleaner are dropped, and the scorer only receives canonical skill names.

## Evaluate

```sh
python -X utf8 tests/evaluate.py
```

The test runner checks skill extraction, role ranking, work history from PDF and DOCX, the downloaded report, and input validation. See the [test inputs](tests/test_cases.csv) and [results](tests/results.csv).

Text extraction can lose reading order in heavily formatted PDFs. Scanned PDFs require OCR before upload. An explicit heading such as **Work Experience**, **Employment History**, or **Internships** helps the app find work history. The app shows dates as written. Role scores measure documented skills, and hiring requirements vary by employer.
