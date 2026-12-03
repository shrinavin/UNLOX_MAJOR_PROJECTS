import csv
import sys
from io import BytesIO
from pathlib import Path

from docx import Document

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from job_matcher import load_roles, rank_roles
from resume_parser import extract_resume
from roadmap_generator import analysis_report, roadmap
from skill_extractor import find_skills, load_skills
from text_cleaner import resume_sections


def main():
    catalog, roles = load_skills(), load_roles()
    assert len(catalog) >= 30 and len(roles) >= 5
    assert all(name in catalog for role in roles for name in role.required)
    with (ROOT / "tests/test_cases.csv").open(encoding="utf-8", newline="") as source:
        cases = list(csv.DictReader(source))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["Case", "Check", "Expected", "Observed", "Result"])
    results = []

    def record(case, check, expected, actual):
        passed = expected == actual
        results.append(passed)
        writer.writerow([case, check, expected, actual, "PASS" if passed else "FAIL"])

    for case in cases:
        path = ROOT / "sample_resumes" / case["file"]
        evidence = set(find_skills(resume_sections(extract_resume(path.name, path.read_bytes())), catalog))
        scores = rank_roles(evidence, roles)
        record(case["case"], "Top role", case["expected_top_role"], scores[0].role.title)
        record(case["case"], "Exact skill set", " | ".join(sorted(case["expected_skills"].split("|"))),
               " | ".join(sorted(evidence)))

    def make_evidence(text):
        return sorted(find_skills(resume_sections(text), catalog))

    clean = make_evidence("Skills: Python\nProjects: Built ETL jobs.")
    sensitive = make_evidence("Skills: Python\nProjects: Built ETL jobs.\nReligion: Docker\n"
                              "Personal details\nNationality: SQL\nMarital status: Excel")
    record("R04", "Protected fields do not affect skills", clean, sensitive)
    record("R05", "Preserve technical punctuation and exclude lookalikes", [".NET", "C#", "C++"],
           make_evidence("Skills: C++17, C#, .NET. JavaScripted and pythonista."))
    role = next(role for role in roles if role.title == "Data Analyst")
    base = next(match for match in rank_roles({"Python"}, roles) if match.role == role)
    improved = next(match for match in rank_roles({"Python", "SQL"}, roles) if match.role == role)
    record("R06", "Adding a required skill raises the score", True, improved.score > base.score)
    record("R07", "Each missing skill has practice work", sorted(improved.missing),
           sorted(name for name, practice in roadmap(improved, catalog) if practice))
    record("R08", "No detected skills gives a zero score", True,
           all(match.score == 0 for match in rank_roles(set(), roles)))
    try:
        extract_resume("bad.pdf", b"not a PDF")
    except ValueError:
        rejected = True
    else:
        rejected = False
    record("R09", "Reject a file with a fake PDF extension", True, rejected)

    path = ROOT / "sample_resumes/data-analyst.pdf"
    sections = resume_sections(extract_resume(path.name, path.read_bytes()))
    experience = tuple(sections.get("Experience", ()))
    role_line = "Inventory Reporting Intern | Jan 2025 - Apr 2025"
    record("R10", "Read experience and original dates from PDF", role_line, experience[0] if experience else "")
    report = analysis_report(improved, [improved], catalog,
                             {name: tuple(sections[name]) for name in ("Experience", "Education", "Projects")})
    record("R11", "Report includes resume sections and omits PDF page footers", True,
           all(fragment in report for fragment in (f"## Experience\n\n    {role_line}",
               "## Education\n\n    Undergraduate coursework", "## Projects\n\n    Built an inventory dashboard"))
           and "    1 / 1" not in report)

    document = Document()
    document.add_paragraph("Internships — Data Intern | May 2025 - Jul 2025")
    document.add_paragraph("Built a weekly inventory tracker in Excel.")
    document.add_paragraph("Email: person@example.com")
    document.add_paragraph("Education: BSc Statistics")
    content = BytesIO()
    document.save(content)
    sections = resume_sections(extract_resume("internships.docx", content.getvalue()))
    record("R12", "Read DOCX internship without capturing contact or education",
           ["Data Intern | May 2025 - Jul 2025", "Built a weekly inventory tracker in Excel."],
           sections.get("Experience", []))
    record("R13", "Avoid inferring experience from projects or education", False,
           "Experience" in resume_sections("Projects: Inventory dashboard\nEducation: Bachelor of Science"))
    record("R14", "Accept numbered and compound experience headings", ["Data Intern", "Tutor"],
           resume_sections("01. PROFESSIONAL EXPERIENCE\nData Intern\n"
                           "WORK EXPERIENCE / INTERNSHIPS\nTutor\nPROJECT EXPERIENCE\nDashboard").get("Experience"))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
