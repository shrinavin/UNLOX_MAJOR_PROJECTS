import csv
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from abbreviations import AMBIGUOUS_ABBREVIATION
from document_loader import CHUNK_SIZE, load_passages, split_page
from prompt import NOT_FOUND
from rag_pipeline import NEED_TOPIC, Evidence, LocalReader, ask, load_embedder
from vector_store import VectorStore


def main():
    chunks = list(split_page(" ".join(f"{number:04}" for number in range(400))))
    assert len(chunks) > 1 and all(len(chunk) <= CHUNK_SIZE for chunk in chunks)
    assert all(previous[-40:] in current for previous, current in zip(chunks, chunks[1:]))
    assert chunks[-1].endswith("0399")
    embedder = load_embedder()
    reader = LocalReader()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["ID", "Question", "Expected source", "Expected answer", "Top retrieved source",
                     "Cited source", "Observed answer", "Evidence exact", "Seconds", "Result"])
    passed = []
    for folder, sheet in (("documents", "test_questions.csv"), ("tests/fixtures", "test_notes_questions.csv")):
        files = [(path.name, path.read_bytes()) for path in sorted((ROOT / folder).glob("*.pdf"))]
        passages, skipped = load_passages(files)
        assert not skipped and passages
        store = VectorStore(passages, embedder)
        passed.extend(evaluate(ROOT / "tests" / sheet, store, reader, writer))
    return 0 if all(passed) else 1


def evaluate(sheet, store, reader, writer):
    with sheet.open(encoding="utf-8", newline="") as source:
        for case in csv.DictReader(source):
            query = case["question"]
            previous = ask(case["previous_question"], store, reader) if case.get("previous_question") else None
            start = perf_counter()
            answer = ask(query, store, reader, previous)
            seconds = perf_counter() - start
            first = store.retrieve(query)[0][0]
            sources = (Evidence(answer.passage, answer.excerpt),) if answer.passage else answer.sources
            cited_pages = {(source.passage.document, source.passage.page) for source in sources}
            expected_pages = {(case["expected_document"], int(number)) for number in case["expected_page"].split("|")
                              if number}
            expected_citations = " | ".join(f"{name}, p. {page}" for name, page in sorted(expected_pages)) or "—"
            cited = " | ".join(f"{name}, p. {page}" for name, page in sorted(cited_pages)) or "—"
            grounded = bool(sources) and all(
                source.excerpt in " ".join(source.passage.text.split()) for source in sources
            ) and (answer.passage is None or answer.text in answer.excerpt)
            observed = " | ".join(part for part in (answer.text, *(source.excerpt for source in answer.sources)) if part)
            expected_answer = case["expected_answer"]
            if expected_answer == "Ask for clarification":
                correct = answer.text == AMBIGUOUS_ABBREVIATION and not sources
            elif expected_answer == "Ask for topic":
                correct = answer.text == NEED_TOPIC and not sources
            elif expected_answer:
                correct = expected_pages == cited_pages and grounded and all(any(
                    part.strip().casefold() in observed.casefold() for part in alternatives.split("|")
                ) for alternatives in expected_answer.split("&&"))
            else:
                correct = answer.text == NOT_FOUND and not sources
            writer.writerow([case["id"], query, expected_citations, expected_answer or "Refusal",
                             f"{first.document}, p. {first.page}", cited, observed,
                             "Yes" if grounded else "—", f"{seconds:.2f}", "PASS" if correct else "FAIL"])
            yield correct


if __name__ == "__main__":
    sys.exit(main())
