import re
from dataclasses import dataclass, replace
from itertools import islice, zip_longest
from threading import Lock

from abbreviations import AMBIGUOUS_ABBREVIATION, requested_abbreviation
from document_loader import INSTRUCTION, Passage
from grounded_synthesis import Claim, GroundedSynthesizer
from prompt import MODEL_PROMPT, NOT_FOUND
from vector_store import VectorStore


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
ANSWER_MODEL = "google/flan-t5-small"
STOP_WORDS = set("a an and are as at be been by can could did do does for from had has have how i if in is it me of on or our please should tell than that the their them there these they this to us was were what when where which who why will with would you your many much long often about any times".split())
WORD = re.compile(r"[a-z0-9]+", re.I)
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])|\n{2,}")
COUNT_QUESTION = re.compile(r"^how many ([a-z]+)", re.I)
NEGATION = re.compile(r"\b(?:no|not|never|without)\b|n['’]t\b", re.I)
COMPARISON = re.compile(
    r"compare (.+?) (?:and|with|to) (.+)|(?:(?:what is|what['’]s|explain) )?"
    r"(?:the )?difference between (.+?) and (.+)|(.+?)\s+vs\.?\s+(.+)", re.I,
)
SUMMARY = re.compile(r"(?:summari[sz]e|give (?:me )?(?:a )?summary of) (?:these |the |my |this |all )?(?:notes|pdfs?|documents?)", re.I)
TOPIC_REQUEST = re.compile(r"(?:explain|describe|summari[sz]e) (.+?)(?: in (?:simple|plain) (?:words|language))?", re.I)
NAMED_EXPLANATION = re.compile(r"how (?:does|do) (.+?) work|what (?:is|are) (.+?) used for", re.I)
EXAMPLE_REQUEST = re.compile(r"(?:give|show) (?:me )?(?:an |some )?examples?(?: (?:of|for) (.+))?", re.I)
EXAMPLE_CUE = re.compile(r"\b(?:examples?|such as|for instance|(?:common |practical )?applications?)\b", re.I)
FOLLOWUP = re.compile(r"(?:how (?:does|do) (?:it|that|they) work|what (?:is|are) (?:it|that|they) used for|tell me more(?: about it)?)", re.I)
PARTS = re.compile(r"(?:[?;]\s*(?:and\s+)?|,?\s+and\s+)(?=(?:how|what|when|where|why|which|who)\b)", re.I)
APPLICATION = re.compile(r"^(?:how (?:can|could|should|would) (?:i|we|you)|what should (?:i|we) use)", re.I)
STEP_BREAK = re.compile(r"\s+(?:and then|before|followed by)\s+", re.I)
NEED_TOPIC = "Which topic in the PDFs would you like me to explain?"


@dataclass(frozen=True)
class Evidence:
    passage: Passage
    excerpt: str
    label: str = ""


@dataclass(frozen=True)
class Answer:
    text: str
    passage: Passage | None = None
    excerpt: str = ""
    sources: tuple[Evidence, ...] = ()
    topic: str = ""
    study_task: str = ""
    claims: tuple[Claim, ...] = ()


def load_embedder():
    return MiniLMEncoder()


class MiniLMEncoder:
    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL, trust_remote_code=False)
        self.model = AutoModel.from_pretrained(EMBEDDING_MODEL, use_safetensors=True,
                                               trust_remote_code=False).eval()
        self.lock = Lock()

    def encode(self, texts: list[str]):
        batches = []
        with self.lock, self.torch.inference_mode():
            for start in range(0, len(texts), 32):
                inputs = self.tokenizer(texts[start:start + 32], padding=True, truncation=True,
                                        max_length=256, return_tensors="pt")
                tokens = self.model(**inputs).last_hidden_state
                mask = inputs.attention_mask.unsqueeze(-1)
                pooled = (tokens * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                batches.append(self.torch.nn.functional.normalize(pooled, dim=1))
        return self.torch.cat(batches).numpy()


class LocalReader:
    def __init__(self):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(ANSWER_MODEL, trust_remote_code=False)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(ANSWER_MODEL, use_safetensors=True,
                                                          trust_remote_code=False).eval()
        self.lock = Lock()

    def extract(self, question: str, context: str) -> str:
        prompt = MODEL_PROMPT.format(question=question, context=context)
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        with self.lock, self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=40, num_beams=2, do_sample=False)
        return self.tokenizer.decode(output[0], skip_special_tokens=True).strip()


def _terms(text: str) -> set[str]:
    return {word.removesuffix("s") for word in WORD.findall(text.casefold()) if word not in STOP_WORDS}


def _sentences(passage: Passage):
    for raw in SENTENCE_BREAK.split(passage.text):
        sentence = " ".join(raw.split())
        if len(WORD.findall(sentence)) >= 3 and not INSTRUCTION.search(sentence):
            yield sentence


def _topic_sources(topic: str, store: VectorStore, limit: int, *, examples: bool = False) -> tuple[Evidence, ...]:
    terms = _terms(store.abbreviations.expand(topic))
    if not terms:
        return ()
    sources = []
    seen = set()
    for passage, score in store.retrieve(topic):
        if score < 0.22:
            continue
        for sentence in _sentences(passage):
            if sentence in seen or (examples and not EXAMPLE_CUE.search(sentence)):
                continue
            expanded = store.abbreviations.expand(sentence)
            if terms <= _terms(expanded):
                seen.add(sentence)
                sources.append(Evidence(passage, sentence))
                if len(sources) == limit:
                    return tuple(sources)
    return tuple(sources)


def _summary(store: VectorStore) -> tuple[Evidence, ...]:
    documents: dict[str, dict[int, list[Evidence]]] = {}
    for passage in store.passages:
        pages = documents.setdefault(passage.document, {})
        sources = pages.setdefault(passage.page, [])
        if len(sources) < 2:
            for sentence in _sentences(passage):
                if sentence.endswith((".", "!", "?")) and len(WORD.findall(sentence)) >= 6:
                    if sentence not in {source.excerpt for source in sources}:
                        sources.append(Evidence(passage, sentence))
                    if len(sources) == 2:
                        break
    # Give each document and page a chance before adding a second point from a page.
    by_document = [[item for group in zip_longest(*pages.values()) for item in group if item is not None]
                   for pages in documents.values()]
    excerpts = (source for group in zip_longest(*by_document)
                for source in group if source is not None)
    return tuple(islice(excerpts, 5))


def _step_sources(step: str, store: VectorStore) -> tuple[Evidence, ...]:
    expanded_step = store.abbreviations.expand(step)
    terms = _terms(expanded_step)
    candidates = {}
    for passage, score in store.retrieve(step, 4):
        if score >= 0.22:
            for sentence in _sentences(passage):
                expanded = store.abbreviations.expand(sentence)
                if terms & _terms(expanded):
                    candidates.setdefault(expanded, Evidence(passage, sentence, step))
    if not candidates:
        return ()
    vectors = store.encode([expanded_step, *candidates])
    scores = vectors[1:] @ vectors[0]
    ranked = sorted(zip(scores, candidates.values()), key=lambda item: item[0], reverse=True)
    return tuple(source for score, source in ranked[:2] if score >= 0.44)


def _study_answer(question: str, store: VectorStore, previous: Answer | None) -> Answer | None:
    request = re.sub(r"^(?:(?:can|could|would) you |please )", "", question.rstrip("?.! "), flags=re.I)
    previous_topic = previous.topic if previous else ""
    if SUMMARY.fullmatch(request):
        sources = _summary(store)
        return Answer("Key points from the PDFs", sources=sources, study_task="summary") if sources else Answer(NOT_FOUND)
    if comparison := COMPARISON.fullmatch(request):
        topics = [topic.strip() for topic in comparison.groups() if topic is not None]
        if any(len(store.abbreviations.lookup(topic)) > 1 for topic in topics):
            return Answer(AMBIGUOUS_ABBREVIATION)
        sides = []
        for topic in topics:
            candidates = _topic_sources(topic, store, 3)
            if not candidates:
                return Answer(NOT_FOUND)
            expanded_topic = store.abbreviations.expand(topic)
            terms = _terms(expanded_topic)
            used = {side.excerpt for side in sides}
            best = max(candidates, key=lambda source: (
                source.excerpt not in used,
                len(_terms(store.abbreviations.expand(source.excerpt)) - terms) >= 2,
            ))
            sides.append(Evidence(best.passage, best.excerpt, expanded_topic))
        return Answer("", sources=tuple(sides), study_task="comparison")

    examples = EXAMPLE_REQUEST.fullmatch(request)
    overview = TOPIC_REQUEST.fullmatch(request)
    named = NAMED_EXPLANATION.fullmatch(request)
    if not examples and not overview and not named and not FOLLOWUP.fullmatch(request):
        return None
    topic = previous_topic
    if examples and examples[1]:
        topic = examples[1]
    elif overview:
        topic = overview[1]
    elif named:
        topic = next(part for part in named.groups() if part is not None)
    if topic.casefold() in {"it", "this", "that", "them", "they"}:
        topic = previous_topic
    if not topic:
        return Answer(NEED_TOPIC)
    if len(store.abbreviations.lookup(topic)) > 1:
        return Answer(AMBIGUOUS_ABBREVIATION)
    sources = _topic_sources(topic, store, 2 if examples else 3, examples=bool(examples))
    task = "" if examples else "explanation"
    return Answer("", sources=sources, topic=topic, study_task=task) if sources else Answer(NOT_FOUND)


def compose_answer(question: str, answer: Answer, synthesizer: GroundedSynthesizer) -> Answer:
    if not answer.study_task or any(len(source.excerpt) > 500 for source in answer.sources):
        return answer
    if answer.study_task == "comparison":
        claims = []
        for index, source in enumerate(answer.sources):
            rewrite = synthesizer.compose("Restate the excerpt in one short sentence. Keep the same subject.",
                                          (source.excerpt,))
            text = rewrite[0].text if len(rewrite) == 1 else source.excerpt
            claims.append(Claim(text, (index,)))
        return replace(answer, claims=tuple(claims))
    prompt = f"{question} Discuss {answer.topic}." if answer.topic else question
    claims = synthesizer.compose(prompt, tuple(source.excerpt for source in answer.sources))
    cited = {index for claim in claims for index in claim.sources}
    if answer.study_task == "combined" and len(cited) != len(answer.sources):
        return answer
    if answer.study_task == "application":
        covered = {answer.sources[index].label for index in cited}
        if covered != {source.label for source in answer.sources}:
            return Answer(NOT_FOUND)
    pages = {(source.passage.document, source.passage.page) for source in answer.sources}
    cited_pages = {(answer.sources[index].passage.document, answer.sources[index].passage.page) for index in cited}
    if answer.study_task == "summary" and cited_pages != pages:
        return answer
    return replace(answer, claims=claims) if claims else answer


def ask(question: str, store: VectorStore, reader: LocalReader, previous: Answer | None = None) -> Answer:
    question = " ".join(question.split())
    if len(question) > 400 or INSTRUCTION.search(question):
        return Answer(NOT_FOUND)
    steps = STEP_BREAK.split(question)
    if len(steps) == 2 and APPLICATION.match(question):
        by_step = [_step_sources(step, store) for step in steps]
        if all(by_step):
            return Answer(NOT_FOUND, sources=tuple(source for step in by_step for source in step), study_task="application")
        return Answer(NOT_FOUND)
    parts = PARTS.split(question)
    if 2 <= len(parts) <= 3:
        sources = []
        for part in parts:
            response = ask(part, store, reader, previous)
            if response.passage is None:
                return Answer(NOT_FOUND)
            sources.append(Evidence(response.passage, response.excerpt, part.rstrip("?")))
        return Answer("", sources=tuple(sources), study_task="combined")
    abbreviations = store.abbreviations
    if abbreviation := requested_abbreviation(question):
        definitions = abbreviations.lookup(abbreviation)
        if len(definitions) == 1:
            definition = definitions[0]
            return Answer(definition.expansion, definition.passage, definition.excerpt, topic=definition.expansion)
        if definitions:
            return Answer(AMBIGUOUS_ABBREVIATION)
        return Answer(NOT_FOUND)

    if study_answer := _study_answer(question, store, previous):
        return study_answer

    expanded_question = abbreviations.expand(question)
    query_terms = _terms(expanded_question)
    if not query_terms:
        return Answer(NOT_FOUND)

    candidates = []
    seen = set()
    for passage, chunk_score in store.retrieve(question):
        if chunk_score < 0.22:
            continue
        for sentence in _sentences(passage):
            key = (passage.document, passage.page, sentence)
            if key not in seen:
                seen.add(key)
                candidates.append((passage, sentence, abbreviations.expand(sentence), chunk_score))
    if not candidates:
        return Answer(NOT_FOUND)

    vectors = store.encode([expanded_question, *(expanded for _, _, expanded, _ in candidates)])
    similarities = vectors[1:] @ vectors[0]
    ranked = []
    minimum_coverage = 0.75 if len(query_terms) <= 4 else 0.50
    for (passage, sentence, expanded, chunk_score), similarity in zip(candidates, similarities):
        shared = len(query_terms & _terms(expanded))
        coverage = shared / len(query_terms)
        if similarity >= 0.38 and (coverage >= minimum_coverage or similarity >= 0.80):
            rank = 0.65 * float(similarity) + 0.25 * coverage + 0.10 * chunk_score
            ranked.append((rank, passage, sentence, expanded))

    count = COUNT_QUESTION.match(question)
    unit = count[1].casefold().removesuffix("s") if count else None
    for _, passage, sentence, expanded in sorted(ranked, key=lambda item: item[0], reverse=True)[:3]:
        generated = reader.extract(expanded_question, expanded).strip(" \"'“”")
        if not generated or generated.casefold().rstrip(".") == "unknown":
            continue
        # Return the actual text from the source, preserving spelling and punctuation.
        span = re.search(rf"(?<!\w){re.escape(generated.rstrip('.'))}(?!\w)", sentence, re.I)
        if not span or not (_terms(span.group()) - query_terms):
            continue
        excerpt = span.group()
        if unit and unit != "time" and re.search(r"\d", excerpt):
            # The number must refer to the requested unit, such as books or days.
            amount = re.search(rf"\b\d+\s+{re.escape(unit)}s?\b", sentence, re.I)
            if not amount or not (span.start() <= amount.start() < span.end()):
                continue
            if excerpt.isdecimal():
                excerpt = amount.group()
        if NEGATION.search(sentence) and not NEGATION.search(excerpt):
            excerpt = sentence
        topics = {definition.expansion for choices in abbreviations.definitions.values() for definition in choices.values()
                  if re.search(rf"(?<!\w){re.escape(definition.expansion)}(?!\w)", expanded_question, re.I)}
        return Answer(excerpt, passage, sentence, topic=topics.pop() if len(topics) == 1 else "")
    return Answer(NOT_FOUND)
