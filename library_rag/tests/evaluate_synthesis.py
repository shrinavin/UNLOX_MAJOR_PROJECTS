import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from document_loader import load_passages
from grounded_synthesis import GroundedSynthesizer
from prompt import NOT_FOUND
from rag_pipeline import LocalReader, ask, compose_answer, load_embedder
from vector_store import VectorStore


def main():
    notes = ROOT / "tests/fixtures/intro-ai-notes.pdf"
    passages, _ = load_passages([(notes.name, notes.read_bytes())])
    store = VectorStore(passages, load_embedder())
    reader = LocalReader()
    synthesizer = GroundedSynthesizer()
    output = csv.writer(sys.stdout, lineterminator="\n")
    output.writerow(["Check", "Answer", "Cited pages", "Result"])
    results = []

    cases = (
        ("Explain OCR", "How does OCR work?", {2}, ("searchable text",)),
        ("Compare topics", "What's the difference between NLP and OCR?", {1, 2}, ("human language", "searchable text")),
        ("Summarize three pages", "Summarize these notes", {1, 2, 3}, ("sentiment analysis", "searchable text", "models")),
        ("Answer both parts", "What does Optical Character Recognition convert scanned page images into, "
         "and what is one common application of NLP?", {1, 2}, ("searchable text", "sentiment analysis")),
        ("Connect two steps", "How can I make a scanned page searchable and then analyze its sentiment?",
         {1, 2}, ("searchable", "sentiment")),
    )
    for name, question, expected_pages, terms in cases:
        evidence = ask(question, store, reader)
        answer = compose_answer(question, evidence, synthesizer)
        text = " ".join(claim.text for claim in answer.claims)
        pages = {answer.sources[index].passage.page for claim in answer.claims for index in claim.sources}
        passed = bool(text) and all(term in text.casefold() for term in terms) and pages == expected_pages
        if name == "Explain OCR":
            passed = passed and all(text.casefold() != source.excerpt.casefold() for source in evidence.sources)
        results.append(passed)
        output.writerow([name, text or "Source fallback", ", ".join(map(str, sorted(pages))), "PASS" if passed else "FAIL"])

    question = "How can I make a scanned page searchable and then teleport a physical object?"
    missing = compose_answer(question, ask(question, store, reader), synthesizer)
    passed = missing.text == NOT_FOUND and not missing.claims
    results.append(passed)
    output.writerow(["Decline a missing step", missing.text, "", "PASS" if passed else "FAIL"])

    with synthesizer.torch.inference_mode():
        invalid = synthesizer._supported_by(
            ["Students can borrow laptops for 7 hours.", "OCR converts documents and translates them into French."],
            ("Students can borrow laptops for 4 hours.", "OCR converts scanned page images into searchable text."),
        )
    results.append(not invalid)
    output.writerow(["Reject changed numbers and invented capabilities", str(invalid), "", "PASS" if not invalid else "FAIL"])
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
