import re
import unicodedata


HEADINGS = {
    "Skills": ("skills", "technical skills", "core skills", "technical proficiencies", "tools and technologies"),
    "Projects": ("projects", "academic projects", "personal projects", "selected projects", "project experience"),
    "Education": ("education", "qualifications", "academic background", "certifications", "coursework",
                  "education and certifications", "educational background", "educational qualifications"),
    "Experience": (
        "experience", "work experience", "professional experience", "relevant experience", "work history",
        "employment", "employment history", "internship", "internships", "internship experience",
        "professional history", "career history", "volunteer experience", "industrial training",
        "career experience", "relevant work experience", "work experience and internships",
        "experience and internships", "work and internship experience", "work experience internships",
    ),
    "Profile": ("summary", "profile", "objective", "professional summary"),
    "Other": ("awards", "achievements", "publications", "activities", "interests", "languages"),
    "Excluded": ("personal details", "personal information", "references", "contact details", "contact", "declaration"),
}
DETAIL_SECTIONS = ("Experience", "Education", "Projects")
HEADING_MAP = {heading: group for group, names in HEADINGS.items() for heading in names}
HEADING_SEPARATOR = re.compile(r"\s*:\s*|\s+[–—|\-](?:\s+|$)")
HEADING_NUMBER = re.compile(r"^(?:\d{1,2}[.)]|\(\d{1,2}\))\s*")
CONTACT = re.compile(r"(?:https?://|www\.)\S+|[\w.+-]+@[\w.-]+\.[a-z]{2,}", re.I)
PERSONAL = re.compile(
    r"^\s*(?:name|age|dob|date of birth|gender|sex|religion|nationality|citizenship|"
    r"ethnicity|race|marital status|disability|address|phone|email|photo(?:graph)?|pronouns)\s*[:=–-]", re.I
)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = CONTACT.sub(" ", text)
    text = re.sub(r"[^\w\s.+#/-]", " ", text)
    return " ".join(text.split())


def resume_sections(text: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    group = "Unlabelled"
    for raw_line in text.splitlines():
        line = raw_line.strip(" \t•▪*")
        if PERSONAL.match(line):
            continue
        heading, *body = HEADING_SEPARATOR.split(line, maxsplit=1)
        heading = HEADING_NUMBER.sub("", heading).replace("/", " and ").replace("&", " and ")
        recognised = HEADING_MAP.get(normalize(heading).removesuffix(" continued"))
        if recognised:
            group = recognised
            line = body[0] if body else ""
        if group != "Excluded" and line and not PERSONAL.match(line):
            clean = CONTACT.sub(" ", line).strip()
            if clean:
                sections.setdefault(group, []).append(clean)
    return sections
