import csv
from collections import Counter
from dataclasses import dataclass
from math import log, sqrt

from skill_extractor import DATA


@dataclass(frozen=True)
class Role:
    title: str
    summary: str
    required: tuple[str, ...]


@dataclass(frozen=True)
class Match:
    role: Role
    score: float
    found: tuple[str, ...]
    missing: tuple[str, ...]


def load_roles() -> list[Role]:
    with (DATA / "job_roles.csv").open(encoding="utf-8", newline="") as source:
        return [Role(row["title"], row["summary"], tuple(row["required_skills"].split("|")))
                for row in csv.DictReader(source)]


def rank_roles(detected: set[str], roles: list[Role]) -> list[Match]:
    if not roles:
        return []
    # Binary TF and smoothed IDF give one feature to each canonical skill.
    frequency = Counter(skill for role in roles for skill in set(role.required))
    idf = {skill: 1 + log((1 + len(roles)) / (1 + count)) for skill, count in frequency.items()}
    matches = []
    for role in roles:
        found = tuple(name for name in role.required if name in detected)
        missing = tuple(name for name in role.required if name not in detected)
        # The restricted resume vector is a subset of the role vector, so their
        # dot product equals the squared norm of the restricted resume vector.
        dot_product = sum(idf[skill] ** 2 for skill in found)
        role_norm = sqrt(sum(idf[skill] ** 2 for skill in role.required))
        candidate_norm = sqrt(dot_product)
        score = (candidate_norm / role_norm) * 100 if role_norm else 0.0
        matches.append(Match(role, score, found, missing))
    return sorted(matches, key=lambda match: (-match.score, match.role.title))
