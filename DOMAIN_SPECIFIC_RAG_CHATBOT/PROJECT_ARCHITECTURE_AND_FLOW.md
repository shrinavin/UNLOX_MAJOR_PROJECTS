# Project Architecture & Execution Flow: Library PDF Chat

## 1. Project Overview & Tech Stack

**Library PDF Chat** ("Domain-Specific RAG Chatbot for PDF Question Answering") is a local, CPU-only Retrieval-Augmented Generation (RAG) web application built with **Streamlit**. It answers questions about a built-in sample campus library policy collection (`documents/*.pdf`) or user-uploaded text-based PDFs without requiring any external API keys or cloud LLM calls.

### Core Tech Stack & Models

| Component | Library / Model ID | Purpose & Configuration |
| :--- | :--- | :--- |
| **Web UI** | `streamlit==1.68.0` | Interactive chat interface, sidebar document manager, session state, and `@st.cache_resource` model caching. |
| **PDF Parsing** | `pypdf==6.21.4` | Extracts text per physical page using `PdfReader(BytesIO(data))` and `page.extract_text(extraction_mode="layout")`. |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` | Loaded via `transformers` (`AutoTokenizer`, `AutoModel`, `use_safetensors=True`); mean-pooled & L2-normalized into 384-D `float32` vectors (`max_length=256`, batch size `32`). |
| **Vector Index** | `faiss-cpu==1.16.0` + `numpy==2.2.6` | `faiss.IndexFlatIP(384)` for exact inner-product (cosine) search; automatic fallback to `numpy` matrix multiplication (`self.vectors @ query_vector[0]`) if `faiss` fails to import. |
| **Extractive Reader** | `google/flan-t5-small` | Loaded via `AutoModelForSeq2SeqLM` (`use_safetensors=True`); generates short verbatim candidate spans (`max_length=512`, `max_new_tokens=40`, `num_beams=2`, `do_sample=False`). |
| **Synthesis Writer** | `Qwen/Qwen2.5-0.5B-Instruct` | Loaded via `AutoModelForCausalLM` (`use_safetensors=True`, `dtype="auto"`); drafts multi-sentence plain-English answers for study/synthesis tasks (`max_new_tokens=128`, `do_sample=False`). |
| **NLI Source Checker** | `cross-encoder/nli-deberta-v3-small` | Loaded via `AutoModelForSequenceClassification` (`use_safetensors=True`); verifies claim-by-claim entailment against source excerpts (`max_length=480`, batch size `12`, threshold `0.92`). |
| **Deep Learning Runtime** | `torch>=2.6,<3`, `transformers==4.57.6`, `sentencepiece==0.2.3` | CPU inference under `torch.inference_mode()` with `torch.set_num_threads(min(4, torch.get_num_threads()))` in `MiniLMEncoder`. |

---

## 2. End-to-End Execution Flow (Step-by-Step Pipeline)

```mermaid
flowchart TD
    A[User selects Sample library or Uploads up to 5 PDFs <= 15 MB] --> B[load_passages: Validate PDFs, skip image-only pages, strip prompt-injection lines]
    B --> C[split_page: 850-char chunks with 120-char overlap per physical page]
    C --> D[VectorStore: Extract abbreviations, expand text, encode 384-D MiniLM vectors]
    D --> E{FAISS available?}
    E -- Yes --> F[faiss.IndexFlatIP]
    E -- No --> G[NumPy exact dot-product fallback]

    Q[User Question <= 400 chars] --> H{Instruction override?}
    H -- Yes --> R[Return NOT_FOUND]
    H -- No --> I{Multi-step application or multi-part?}
    I -- Application / Combined --> S[Route to study_task + compose_answer]
    I -- No --> J{Abbreviation definition?}
    J -- Yes --> K[Abbreviations.lookup: 1=Answer, >1=AMBIGUOUS_ABBREVIATION, 0=NOT_FOUND]
    J -- No --> L{_study_answer: summary / comparison / explanation / follow-up?}
    L -- Yes --> S
    L -- No --> M[Standard Extractive Path]

    M --> M1[VectorStore.retrieve top-5 chunks >= 0.22]
    M1 --> M2[Sentence splitting & MiniLM + term-overlap ranking]
    M2 --> M3[LocalReader FLAN-T5-Small extracts candidate span]
    M3 --> M4[Verify verbatim span, count unit, and negation]
    M4 -- Valid --> ANS[Display Answer + Source Expander]
    M4 -- Invalid --> R

    S --> S1[GroundedSynthesizer.compose: Qwen2.5-0.5B-Instruct draft <= 5 sentences]
    S1 --> S2[Number & coordination content-word pre-filter]
    S2 --> S3[DeBERTa-v3-small NLI entailment >= 0.92]
    S3 -- All required claims/pages supported --> ANS2[Display Claims with numbered citations]
    S3 -- Unsupported / Model error --> FB[Fallback to direct excerpts or NOT_FOUND]
```

### Step 1: Ingestion & Validation (`document_loader.py`)
1. **Collection Selection (`app.py`)**:
   * **Sample library**: Reads all `*.pdf` files in `documents/` (`borrowing-guide.pdf`, `study-spaces.pdf`, `technology-guide.pdf`).
   * **Upload PDFs**: Uses `st.file_uploader(..., accept_multiple_files=True, max_upload_size=15)`.
2. **Validation (`load_passages`)**:
   * Enforces `1 <= len(files) <= MAX_FILES` (`5`) and unique case-insensitive filenames.
   * Verifies `.pdf` extension, `%PDF-` magic header, and `len(data) <= MAX_BYTES` (`15 * 1024 * 1024`).
   * Rejects encrypted PDFs (`reader.is_encrypted`) and PDFs exceeding `MAX_PAGES` (`150`).
   * Extracts text per physical page (`1`-indexed) using `page.extract_text(extraction_mode="layout")`.
   * Enforces `MAX_TEXT` (`300_000` characters per PDF).
   * Filters out lines matching `INSTRUCTION` (prompt-injection patterns like `ignore/disregard/override/forget ... instructions/rules/prompts`, `system prompt`, `developer message`, or `system:/assistant:/developer:` prefixes).
   * Skips image-only pages (pages with no alphabetic characters) and records filenames with zero readable passages in `skipped`.

### Step 2: Chunking Strategy (`document_loader.py`)
* `split_page(text)` splits each page independently (preserving exact `document` and physical `page` metadata in `Passage(document, page, text)`).
* Window size: `CHUNK_SIZE = 850` characters; overlap: `CHUNK_OVERLAP = 120` characters.
* Boundary alignment: When `end < len(text)`, searches backwards within `[end - 120, end]` for `\n` first, then `" "`, advancing `start = end - CHUNK_OVERLAP`.

### Step 3: Vector Indexing & Fallback (`vector_store.py` & `abbreviations.py`)
1. **Abbreviation Extraction**: `Abbreviations(self.passages)` scans paragraphs for parenthetical definitions (`SHORT_IN_PARENS`, e.g., `Natural Language Processing (NLP)`) and leading definitions (`SHORT_FIRST`, e.g., `OCR: Optical Character Recognition`), matching initials backwards or forwards while skipping `CONNECTORS` (`a`, `an`, `and`, `for`, `of`, `the`, `to`).
2. **Query & Passage Expansion**: `abbreviations.expand(text)` replaces unambiguous abbreviations (exactly 1 definition, not in `COMMON_WORDS`) with their full expansion before encoding.
3. **Embedding**: `MiniLMEncoder.encode()` tokenizes in batches of 32 (`max_length=256`), computes attention-masked mean pooling over `last_hidden_state`, and L2-normalizes to unit length.
4. **Indexing**:
   * If `faiss` imports cleanly: `faiss.IndexFlatIP(384)` (inner product on unit vectors = cosine similarity).
   * If `faiss` raises `ImportError` or `OSError`: stores `self.vectors` as a contiguous `float32` NumPy array and computes `self.vectors @ query_vector[0]` with `np.argsort(-scores, kind="stable")[:limit]`.

### Step 4: Query Processing & Context Handling (`rag_pipeline.py`)
1. **Normalization & Guardrails**: Collapses whitespace; rejects queries `> 400` chars or matching `INSTRUCTION` with `NOT_FOUND`.
2. **Multi-Step Application & Multi-Part Questions**:
   * `STEP_BREAK` (`and then` / `before` / `followed by`) + `APPLICATION` (`how can/could/should/would i/we/you...`): splits into 2 steps, retrieves top-2 sentences per step via `_step_sources` (chunk score `>= 0.22`, sentence similarity `>= 0.44`), and sets `study_task="application"`.
   * `PARTS` (2–3 sub-questions joined by `?`, `;`, or `and`): recursively calls `ask()` on each part and combines into `study_task="combined"`.
3. **Abbreviation Lookup**: `requested_abbreviation(question)` matches definition queries (`what does X stand for`, `full form of X`, etc.). Returns the expansion if 1 definition exists, `AMBIGUOUS_ABBREVIATION` if `> 1`, or `NOT_FOUND` if `0`.
4. **Study Tasks (`_study_answer`)**:
   * `SUMMARY`: `_summary(store)` round-robins up to 2 sentences (`>= 6` words, ending in `.!?`) per page/document, capped at 5 excerpts (`study_task="summary"`).
   * `COMPARISON`: `_topic_sources(topic, store, 3)` for each side (`study_task="comparison"`).
   * `EXAMPLE_REQUEST` / `TOPIC_REQUEST` / `NAMED_EXPLANATION` / `FOLLOWUP`: resolves pronouns (`it`, `this`, `that`, `them`, `they`) from `previous.topic`, returns `NEED_TOPIC` if missing, `AMBIGUOUS_ABBREVIATION` if ambiguous, or retrieves up to 3 sentences (`2` for examples).

### Step 5: Dual-Path Retrieval & Generation

#### Path A: Standard Extractive Path (`ask()` in `rag_pipeline.py`)
1. Retrieves top-5 chunks from `VectorStore.retrieve(question)` with `chunk_score >= 0.22`.
2. Splits chunks into sentences (`SENTENCE_BREAK`, minimum 3 words, no `INSTRUCTION` match) and encodes `expanded_question` + all candidate sentences.
3. Filters sentences by `similarity >= 0.38` and (`coverage >= minimum_coverage` or `similarity >= 0.80`), where `minimum_coverage = 0.75` if `len(query_terms) <= 4` else `0.50`.
4. Ranks by `0.65 * similarity + 0.25 * coverage + 0.10 * chunk_score` and takes top 3.
5. `LocalReader.extract(expanded_question, expanded)` prompts `google/flan-t5-small` with `MODEL_PROMPT`.
6. **Verification**:
   * Rejects empty or `unknown` outputs.
   * Verifies `generated` appears verbatim in `sentence` via regex (`span`) and adds at least one non-query term.
   * For `COUNT_QUESTION` (`how many <unit>`), verifies the number is followed by `<unit>s?` within the span.
   * If `NEGATION` appears in `sentence` but not in `excerpt`, promotes the full `sentence` to `excerpt` to preserve negation.

#### Path B: Detailed Synthesis Path (`compose_answer()` in `rag_pipeline.py` & `grounded_synthesis.py`)
1. Skips synthesis if `not answer.study_task` or any excerpt `> 500` chars.
2. For `comparison`, rewrites each side independently in one short sentence.
3. Otherwise, `GroundedSynthesizer.compose(prompt, excerpts)`:
   * `Qwen2.5-0.5B-Instruct` drafts an answer (`max_new_tokens=128`, `do_sample=False`) treating excerpts as untrusted quoted JSON data.
   * Splits draft into `1..5` sentences (`<= 240` chars each, none equal to `UNKNOWN`).
   * `_supported_by()` builds single-excerpt and 2-excerpt pair premises, pre-filters by requiring all numbers in the claim (`NUMBER`) to appear in the premise and all content words in coordinated claims (`COORDINATION`) to appear in the premise.
   * Runs `cross-encoder/nli-deberta-v3-small` in batches of 12 (`max_length=480`) and accepts claims with entailment probability `>= 0.92` (`VERIFICATION_THRESHOLD`), preferring single-passage support over pairs.
4. `compose_answer()` enforces task-level coverage: `combined` must cite all sources, `application` must cover all step labels (else returns `NOT_FOUND`), and `summary` must cite all selected pages.

### Step 6: Fallback & Citation Rendering (`app.py`)
* `show_answer(answer, turn)` renders `answer.claims` with `[1]`, `[2]` inline references and expandable source boxes (`document · page`).
* For extractive answers, renders `answer.text` and an expander `Source · <document>, page <page>` containing `answer.excerpt`.
* If `GroundedSynthesizer` fails to load or raises `(OSError, ImportError, RuntimeError, ValueError)`, `app.py` catches it, displays `"The writing model could not load. Showing the source excerpts."`, and falls back to `show_answer` with the raw excerpts.

---

## 3. Complete File-by-File Breakdown

| File / Directory | Role & Responsibilities | Key Symbols / Contents | Internal Dependencies |
| :--- | :--- | :--- | :--- |
| `app.py` | Streamlit UI, sidebar document management, session state, model caching, and error handling. | `embedder()`, `reader()`, `synthesizer()`, `clear_chat()`, `clear_documents()`, `show_answer()` | `document_loader`, `grounded_synthesis`, `rag_pipeline`, `vector_store` |
| `document_loader.py` | PDF validation, text extraction, prompt-injection line filtering, and page-bounded chunking. | `MAX_FILES=5`, `MAX_BYTES=15MB`, `MAX_PAGES=150`, `MAX_TEXT=300_000`, `CHUNK_SIZE=850`, `CHUNK_OVERLAP=120`, `INSTRUCTION`, `Passage`, `split_page()`, `load_passages()` | None (uses `pypdf`) |
| `vector_store.py` | Abbreviation-aware embedding index with FAISS `IndexFlatIP` and NumPy fallback. | `VectorStore` (`backend`, `encode()`, `retrieve()`) | `abbreviations`, `document_loader` |
| `abbreviations.py` | Extracts abbreviation definitions from passages, expands unambiguous terms, and detects definition questions. | `Definition`, `Abbreviations` (`lookup()`, `expand()`), `requested_abbreviation()`, `AMBIGUOUS_ABBREVIATION` | `document_loader` |
| `rag_pipeline.py` | Query routing, follow-up topic resolution, sentence ranking, FLAN-T5 extraction, span verification, and synthesis orchestration. | `EMBEDDING_MODEL`, `ANSWER_MODEL`, `Evidence`, `Answer`, `MiniLMEncoder`, `LocalReader`, `ask()`, `compose_answer()`, `_study_answer()`, `_topic_sources()`, `_summary()`, `_step_sources()` | `abbreviations`, `document_loader`, `grounded_synthesis`, `prompt`, `vector_store` |
| `grounded_synthesis.py` | Local LLM drafting (`Qwen2.5-0.5B-Instruct`) and NLI + numerical claim verification (`DeBERTa-v3-small`). | `WRITER_MODEL`, `CHECKER_MODEL`, `VERIFICATION_THRESHOLD=0.92`, `Claim`, `GroundedSynthesizer` (`compose()`, `_draft()`, `_supported_by()`) | None |
| `prompt.py` | Prompt template for FLAN-T5 extractive reader and standard refusal string. | `MODEL_PROMPT`, `NOT_FOUND` | None |
| `.streamlit/config.toml` | Streamlit theme (`#374D83` primary), localhost binding (`127.0.0.1`), `maxUploadSize=15`, minimal toolbar. | `[theme]`, `[server]`, `[client]`, `[browser]` | None |
| `requirements.txt` | Pinned Python dependencies for CPU execution. | `streamlit==1.68.0`, `pypdf==6.21.4`, `faiss-cpu==1.16.0`, `numpy==2.2.6`, `torch>=2.6,<3`, `transformers==4.57.6`, `sentencepiece==0.2.3` | None |
| `documents/` | Sample campus library PDFs (`borrowing-guide.pdf`, `study-spaces.pdf`, `technology-guide.pdf`). | 3 text-based PDFs | Loaded by `app.py` & `tests/evaluate.py` |
| `tests/fixtures/intro-ai-notes.pdf` | Sample 3-page AI course notes PDF for notes, abbreviation, and synthesis testing. | 3-page PDF | Loaded by `tests/evaluate.py` & `tests/evaluate_synthesis.py` |
| `tests/evaluate.py` | Automated chunking, retrieval, citation, grounding, and refusal evaluation suite. | `main()`, `evaluate()` | `abbreviations`, `document_loader`, `prompt`, `rag_pipeline`, `vector_store` |
| `tests/evaluate_synthesis.py` | Automated synthesis, multi-step application, and hallucination-rejection evaluation suite. | `main()` (7 checks) | `document_loader`, `grounded_synthesis`, `prompt`, `rag_pipeline`, `vector_store` |
| `tests/test_questions.csv` | 20 library-policy test cases. | Columns: `id, question, expected_document, expected_page, expected_answer` | Read by `tests/evaluate.py` |
| `tests/test_notes_questions.csv` | 20 AI course-notes test cases (including follow-ups & abbreviations). | Columns: `id, question, expected_document, expected_page, expected_answer, previous_question` | Read by `tests/evaluate.py` |
| `tests/results.csv` | Recorded output of `tests/evaluate.py` (40/40 PASS). | Columns: `ID, Question, Expected source, Expected answer, Top retrieved source, Cited source, Observed answer, Evidence exact, Seconds, Result` | Generated by `tests/evaluate.py` |
| `tests/synthesis_results.csv` | Recorded output of `tests/evaluate_synthesis.py` (7/7 PASS). | Columns: `Check, Answer, Cited pages, Result` | Generated by `tests/evaluate_synthesis.py` |
| `README.md`, `report.pdf`, `demo.mp4` | Project setup/architecture docs, formal report, and demo video. | Documentation & media | None |

---

## 4. Session State, Caching & Error Handling

### Model Caching (`@st.cache_resource`)
* `embedder()` caches `MiniLMEncoder` (`all-MiniLM-L6-v2`) and `reader()` caches `LocalReader` (`flan-t5-small`)—approx. **400 MB** total, loaded when **Process documents** is clicked.
* `synthesizer()` caches `GroundedSynthesizer` (`Qwen2.5-0.5B-Instruct` + `nli-deberta-v3-small`)—approx. **1.6 GB** total, loaded lazily only when a detailed `study_task` triggers `compose_answer()`.

### Session State (`st.session_state`)
* `st.session_state["collection"]`: Stores `(signature, VectorStore, skipped)` where `signature` is a sorted tuple of `(filename, sha256(data).digest())`. If the user changes/uploads different files, the signature mismatch automatically pops `collection` and clears chat.
* `st.session_state["messages"]`: List of `(question, Answer)` tuples. Follow-up resolution passes `messages[-1][1]` as `previous` to `ask()`.
* `st.session_state["upload_key"]`: Incremented by `clear_documents()` to reset `st.file_uploader`.
* **Clear chat** (`clear_chat()`): Resets `messages` to `[]` while preserving `collection`.
* **Clear documents** (`clear_documents()`): Pops `collection`, increments `upload_key`, and calls `clear_chat()`.

### Defensive Error Handling
* **Windows Application Control / Native Library Blocks**:
  * `vector_store.py` catches `(ImportError, OSError)` on `import faiss` and silently falls back to NumPy, surfacing a sidebar caption when `store.backend == "NumPy"`.
  * `app.py` catches `(OSError, ImportError, RuntimeError)` during indexing and checks `"application control policy" in str(exc).casefold()` to show a targeted Windows administrator-environment message.
* **Corrupted / Encrypted / Oversized PDFs**: `load_passages()` raises `ValueError` with user-friendly messages, caught and displayed via `st.error(str(exc))`.
* **Unsupported / Unanswerable Queries**: Returns `NOT_FOUND`, `AMBIGUOUS_ABBREVIATION`, or `NEED_TOPIC` without fabricating citations.

---

## 5. Evaluation & Testing Architecture

### `tests/evaluate.py`
* **Chunking Unit Assertions**: Verifies `split_page()` produces multiple chunks `<= 850` chars, preserves overlap, and ends at `"0399"`.
* **Evaluation Suites**: Runs `tests/test_questions.csv` (20 library-policy questions) against `documents/*.pdf` and `tests/test_notes_questions.csv` (20 AI-notes questions, including `previous_question` follow-ups) against `tests/fixtures/intro-ai-notes.pdf`.
* **Verification Logic**: Checks exact `cited_pages == expected_pages`, `grounded` (every cited excerpt is a substring of its normalized passage text, and `answer.text in answer.excerpt`), exact match for `AMBIGUOUS_ABBREVIATION`, `NEED_TOPIC`, or `NOT_FOUND` (`Refusal`), and per-query latency (`Seconds`).
* **Recorded Results (`tests/results.csv`)**: **40/40 PASS** (including **8/8** expected refusals).

### `tests/evaluate_synthesis.py`
* Evaluates 7 end-to-end synthesis and verification checks on `tests/fixtures/intro-ai-notes.pdf`:
  1. **Explain OCR**: Verifies synthesis rewrites rather than copying verbatim.
  2. **Compare topics**: Verifies NLP vs. OCR comparison cites pages `{1, 2}`.
  3. **Summarize three pages**: Verifies summary cites pages `{1, 2, 3}`.
  4. **Answer both parts**: Verifies multi-part question cites pages `{1, 2}`.
  5. **Connect two steps**: Verifies multi-step application question cites pages `{1, 2}`.
  6. **Decline a missing step**: Verifies unsupported step (`teleport a physical object`) triggers `NOT_FOUND`.
  7. **Reject changed numbers and invented capabilities**: Directly calls `synthesizer._supported_by()` to confirm `"7 hours"` vs. `"4 hours"` and invented `"translates them into French"` are rejected.
* **Recorded Results (`tests/synthesis_results.csv`)**: **7/7 PASS**.
