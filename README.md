# AI major projects

Two standalone Python and Streamlit projects. Each folder includes sample inputs, a test sheet, a project report, and a short demo.

| Project | What it does | Start here |
| --- | --- | --- |
| Resume Analyzer and Job Recommendation System | Reads skills, work history, education, and projects from PDF and DOCX resumes, then ranks six technical roles and builds a learning plan. | [Resume Analyzer](resume_analyzer/README.md) |
| Domain-Specific RAG Chatbot | Answers questions about a fictional campus library from PDF passages and cites the source page. | [Library PDF Chat](library_rag/README.md) |

## Run both on Windows

From this folder, use two PowerShell tabs. Install the dependencies once in the first tab using Python 3.12 on a 64-bit machine.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\resume_analyzer\requirements.txt -r .\library_rag\requirements.txt
```

Resume Analyzer at `http://localhost:8501`:

```powershell
Set-Location .\resume_analyzer
..\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501
```

Library PDF Chat at `http://localhost:8502` from the second tab:

```powershell
Set-Location .\library_rag
..\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502
```

On macOS or Linux, use `python3 -m venv .venv` and `.venv/bin/python` from this folder or `../.venv/bin/python` from a project folder. Use `/` in paths. The chatbot downloads its two public models on the first run and then uses the local cache. Neither app requires an API key.
