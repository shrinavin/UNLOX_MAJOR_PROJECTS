import re
from dataclasses import dataclass

from document_loader import Passage


SHORT = r"(?:[A-Z]{2,8}s?|(?:[A-Z]\.){1,7}[A-Z]\.?)"
SHORT_IN_PARENS = re.compile(rf"\(\s*({SHORT})\s*\)")
SHORT_FIRST = re.compile(rf"\b({SHORT})\s*(?:\(\s*|[:=]\s*|\s+[-–—]\s+|\s+(?i:stands for)\s+)")
TERM = re.compile(r"(?<!\w)(?:(?:[a-z]\.){1,7}[a-z]\.?|[a-z]{2,9})(?!\w)", re.I)
WORDS = re.compile(r"[^\W_]+")
CONNECTORS = {"a", "an", "and", "for", "of", "the", "to"}
COMMON_WORDS = set("am an as at be by do go he if in is it me my no of on or so to up us we".split())
AMBIGUOUS_ABBREVIATION = "The PDFs use that abbreviation for more than one term. Ask using the topic or full term."
DEFINITION_QUESTION = re.compile(
    r"(?:what does (.+?) stand for|(?:what is )?(?:the )?(?:full form|expansion) of (.+?)|"
    r"expand (.+?)|(.+?) (?:full form|expansion|meaning))[?!.\s]*",
    re.I,
)


@dataclass(frozen=True)
class Definition:
    expansion: str
    passage: Passage
    excerpt: str


def _key(word: str) -> str:
    compact = word.replace(".", "")
    if compact.endswith("s") and compact[:-1].isupper():
        compact = compact[:-1]
    return compact.casefold()


def _match_phrase(text: str, short: str, *, from_end: bool = False) -> str | None:
    words = list(WORDS.finditer(text))
    initials = iter(reversed(short) if from_end else short)
    expected = next(initials)
    edge = words[-1].end() if words and from_end else 0
    for word in reversed(words) if from_end else words:
        value = word.group().casefold()
        if value[0] == expected:
            expected = next(initials, None)
            if expected is None:
                return text[word.start():edge] if from_end else text[:word.end()].strip()
        elif value not in CONNECTORS:
            break
    return None


class Abbreviations:
    def __init__(self, passages: tuple[Passage, ...]):
        self.definitions: dict[str, dict[str, Definition]] = {}
        for passage in passages:
            for paragraph in re.split(r"\n{2,}", passage.text):
                excerpt = " ".join(paragraph.split())
                for match in SHORT_IN_PARENS.finditer(excerpt):
                    key = _key(match[1])
                    phrase = _match_phrase(excerpt[:match.start()], key, from_end=True)
                    self._add(key, phrase, passage, excerpt)
                for match in SHORT_FIRST.finditer(excerpt):
                    key = _key(match[1])
                    phrase = _match_phrase(excerpt[match.end():], key)
                    self._add(key, phrase, passage, excerpt)

    def _add(self, key: str, phrase: str | None, passage: Passage, excerpt: str):
        if phrase:
            self.definitions.setdefault(key, {}).setdefault(phrase.casefold(), Definition(phrase, passage, excerpt))

    def lookup(self, term: str) -> tuple[Definition, ...]:
        key = _key(term)
        entries = self.definitions.get(key) or self.definitions.get(key.removesuffix("s"), {})
        return tuple(entries.values())

    def expand(self, text: str) -> str:
        def replace(term: re.Match) -> str:
            if term[0] in COMMON_WORDS:
                return term[0]
            entries = self.lookup(term[0])
            return entries[0].expansion if len(entries) == 1 else term[0]

        return TERM.sub(replace, text) if self.definitions else text


def requested_abbreviation(question: str) -> str | None:
    if match := DEFINITION_QUESTION.fullmatch(question):
        term = next(part for part in match.groups() if part is not None).strip()
        if TERM.fullmatch(term):
            return term
    return None
