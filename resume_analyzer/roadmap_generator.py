from job_matcher import Match
from skill_extractor import Skill
from text_cleaner import DETAIL_SECTIONS


def roadmap(match: Match, catalog: dict[str, Skill]) -> list[tuple[str, str]]:
    return [(name, catalog[name].practice) for name in match.missing]


def analysis_report(match: Match, matches: list[Match], catalog: dict[str, Skill],
                    details: dict[str, tuple[str, ...]]) -> str:
    recommendations = [item for item in matches if item.found][:3]
    lines = [
        "# Resume analysis", "", f"Target role: {match.role.title}",
        f"Estimated match: {match.score:.0f}% ({len(match.found)}/{len(match.role.required)} required skills detected)", "",
        "## Role recommendations", *([f"- {item.role.title}: {item.score:.0f}%" for item in recommendations]
                                    or ["No role recommendations."]), "",
        "## Skills detected for this role", ", ".join(match.found) or "None", "",
        "## Skills to review", ", ".join(match.missing) or "All listed skills were detected.", "",
    ]
    for section in DETAIL_SECTIONS:
        entries = details.get(section, ())
        lines += [f"## {section}", "", *([f"    {line}" for line in entries]
                                       or [f"No {section.lower()} section detected."]), ""]
    lines += [
        "## Learning plan",
        *[f"- Week {week} — {name}: {task}" for week, (name, task) in enumerate(roadmap(match, catalog), 1)],
        "", "Scores estimate how closely documented skills match the role profile. Verify gaps against your work and use the result for career guidance.", "",
    ]
    return "\n".join(lines)
