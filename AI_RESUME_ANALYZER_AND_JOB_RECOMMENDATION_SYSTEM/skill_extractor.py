import csv
import re
from dataclasses import dataclass
from pathlib import Path

from text_cleaner import normalize


DATA = Path(__file__).resolve().parent / "data"


@dataclass(frozen=True)
class Skill:
    name: str
    category: str
    pattern: re.Pattern
    practice: str


def load_skills() -> dict[str, Skill]:
    with (DATA / "skill_dictionary.csv").open(encoding="utf-8", newline="") as source:
        result = {}
        for row in csv.DictReader(source):
            aliases = sorted((normalize(alias) for alias in row["aliases"].split("|")), key=len, reverse=True)
            alternatives = "|".join(re.escape(alias) for alias in aliases)
            pattern = re.compile(rf"(?<![\w.+#])(?:{alternatives})(?![\w+#]|\.[\w])")
            skill = Skill(row["skill"], row["category"], pattern, row["practice"])
            result[skill.name] = skill
        return result


def find_skills(sections: dict[str, list[str]], skills: dict[str, Skill]) -> dict[str, tuple[str, ...]]:
    normalized = {group: [normalize(line) for line in lines] for group, lines in sections.items()}
    evidence = {}
    for skill in skills.values():
        groups = tuple(
            group for group, lines in normalized.items()
            if any(skill.pattern.search(line) for line in lines)
        )
        if groups:
            evidence[skill.name] = groups
    return evidence
