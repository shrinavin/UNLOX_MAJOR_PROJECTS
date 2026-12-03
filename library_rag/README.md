# Domain-Specific RAG Chatbot for PDF Question Answering

Library PDF Chat helps students look up borrowing, study spaces, and technology policies in a fictional campus library. It also accepts other text-based PDFs for the same question-and-answer workflow.

## Run locally

From this folder with Python 3.12:

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The first time you process documents, the app downloads MiniLM and FLAN-T5 Small (about 400 MB). The first detailed answer also downloads a local writing model and a source checker (about 1.6 GB). The models use your CPU and are cached for later use. Documents and questions stay on the machine running the app. No API key is required.

On a managed Windows computer, the local models require permission to load their native Python libraries. If Windows blocks PyTorch or another model dependency, run the app in a Python environment approved by your administrator.

1. Leave **Sample library** selected and click **Process documents**, or select **Upload PDFs** and choose up to five text-based PDFs of up to 15 MB each.
2. Ask `How long can undergraduate students borrow books?`
3. Open the citation to see the supporting sentence and page. Try an unrelated question to see the fallback.
4. Use **Clear chat** to keep the index and reset the conversation, or **Clear documents** to discard both.

The [project report](report.pdf) describes the data and evaluation. The [demo](demo.mp4) shows an answer with its citation and a question the chatbot declines.

For course notes, try asking one direct question at a time. The chat can link an abbreviation to its full form when the PDF defines it, for example `Natural Language Processing (NLP)` or `OCR: Optical Character Recognition`. If the notes use an abbreviation without defining it, ask using the full term. To try it, upload the [sample AI notes](tests/fixtures/intro-ai-notes.pdf) and ask `Name one common application of NLP.`

The same sample supports `Explain NLP`, `Compare NLP and OCR`, and `Summarize these notes`. You can also ask `How can I make a scanned page searchable and then analyze its sentiment?` The chat looks up both steps, writes a short explanation, and links each supported claim to the relevant page. After `NLP full form?`, you can ask `Can you give me an example?` The follow-up uses the previous topic to look for an example in the PDFs.

## Architecture

```mermaid
flowchart LR
    A[PDF pages and page numbers] --> B[850-character chunks with 120-character overlap]
    B --> C[MiniLM embeddings and FAISS index]
    Q[User question] --> C
    C --> D[Retrieve five chunks and rank evidence sentences]
    D --> E[FLAN-T5 extractive generation]
    E --> F[Verify copied span]
    F --> G[Answer and source, or fallback]
```

pypdf extracts page text. A Python splitter makes overlapping chunks within each page. Normalized MiniLM vectors make FAISS inner-product scores equivalent to cosine similarity. If the native FAISS library cannot load, the app uses NumPy for the same exact similarity search and shows the change in the sidebar. The app ranks sentences from the retrieved chunks and asks a local instruction-tuned model for a short answer. The model sees a candidate sentence as data and the user's question. The app only shows a verified excerpt from that sentence, or the fallback when support is insufficient. Filename and physical PDF page number come from the loader. The index and chat live in session memory.

For detailed questions, the app sends selected excerpts to Qwen2.5-0.5B-Instruct to draft an explanation. A separate DeBERTa natural-language inference model checks which excerpts support each sentence, and a number check rejects values absent from the evidence. The app can fall back to direct excerpts for source-based study prompts. It declines a multi-step application question if the excerpts fail to support every step. [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [DeBERTa source checker model card](https://huggingface.co/cross-encoder/nli-deberta-v3-small)

## Evaluate

```sh
python -X utf8 tests/evaluate.py
python -X utf8 tests/evaluate_synthesis.py
```

The [library questions](tests/test_questions.csv) and [course-notes questions](tests/test_notes_questions.csv) cover page citations, abbreviations, unavailable facts, and an instruction override attempt. The [retrieval results](tests/results.csv) record citations, evidence, and outcomes. The [detailed-answer results](tests/synthesis_results.csv) cover generated explanations, multi-step questions, and rejection of unsupported claims.

The app works best when the notes contain both the topic names and the facts needed for an answer. Detailed answers can take longer on CPU. The automated source check can miss mistakes, so read the cited excerpts before relying on an interpretation. The app skips image-only pages and does not perform OCR.

[MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [FLAN-T5 model card](https://huggingface.co/google/flan-t5-small) · [FAISS distance documentation](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances)
