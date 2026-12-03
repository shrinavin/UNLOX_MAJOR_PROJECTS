from hashlib import sha256
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from job_matcher import load_roles, rank_roles
from resume_parser import extract_resume
from roadmap_generator import analysis_report, roadmap
from skill_extractor import find_skills, load_skills
from text_cleaner import DETAIL_SECTIONS, resume_sections


ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Resume Analyzer", page_icon="📄", layout="wide")


@st.cache_resource
def catalog():
    return load_skills(), load_roles()


def score_chart(matches):
    ordered = list(reversed(matches))
    figure = go.Figure(go.Bar(
        x=[match.score for match in ordered], y=[match.role.title for match in ordered],
        orientation="h", marker_color="#347665",
        text=[f"{match.score:.0f}%" for match in ordered], textposition="outside",
        hovertemplate="%{y} · %{x:.1f}%<extra></extra>",
    ))
    figure.update_layout(height=300, margin=dict(l=8, r=30, t=0, b=12),
                         xaxis=dict(range=[0, 112], tickvals=[0, 25, 50, 75, 100], ticksuffix="%"),
                         yaxis=dict(automargin=True), showlegend=False)
    return figure


skills, roles = catalog()
st.title("Resume Analyzer")
st.write("Compare your resume with six technical roles and build a learning plan for the skills you want to add.")

with st.sidebar:
    st.header("Resume")
    uploaded = st.file_uploader("Upload a resume", type=["pdf", "docx"], max_upload_size=10,
                                help="Choose a text-based PDF or DOCX up to 10 MB.")
    use_sample = st.toggle("Use sample resume", disabled=uploaded is not None)
    target = st.selectbox("Target role", [role.title for role in roles])
    st.caption("Resume files are processed in memory. The download includes skills and detected resume details.")

if uploaded is not None:
    name, content = uploaded.name, uploaded.getvalue()
elif use_sample:
    sample = ROOT / "sample_resumes" / "data-analyst.pdf"
    name, content = sample.name, sample.read_bytes()
else:
    st.session_state.pop("analysis", None)
    st.info("Upload a resume or turn on the sample in the sidebar to see your role matches.")
    st.stop()

st.caption(f"Resume · {name}")
fingerprint = (name, sha256(content).digest())
cached = st.session_state.get("analysis", ())
if len(cached) != 4 or cached[0] != fingerprint or not isinstance(cached[3], dict):
    st.session_state.pop("analysis", None)
    try:
        sections = resume_sections(extract_resume(name, content))
        evidence = find_skills(sections, skills)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    details = {section: tuple(sections[section]) for section in DETAIL_SECTIONS if section in sections}
    st.session_state["analysis"] = (fingerprint, evidence, rank_roles(set(evidence), roles), details)

_, evidence, matches, details = st.session_state["analysis"]
selected = next(match for match in matches if match.role.title == target)
if not evidence:
    st.warning("The skill dictionary found no matches. Check that your resume uses recognizable skill names.")

st.subheader(target)
st.caption(selected.role.summary)
score, coverage, count = st.columns(3)
score.metric("Estimated match", f"{selected.score:.0f}%", border=True)
coverage.metric("Required skills detected", f"{len(selected.found)} / {len(selected.role.required)}", border=True)
count.metric("Skills detected overall", len(evidence), border=True)

overview, plan, extracted, history, background = st.tabs([
    "Role matches", "Skill gaps & plan", "Extracted skills", "Experience", "Education & projects",
])
with overview:
    chart, recommendations = st.columns([3, 2], gap="large")
    with chart:
        st.markdown("#### Match by role")
        st.plotly_chart(score_chart(matches), width="stretch", config={"displayModeBar": False})
    with recommendations:
        st.markdown("#### Top recommendations")
        if not matches[0].found:
            st.caption("Add a resume with relevant skill terms to get recommendations.")
        for match in [item for item in matches if item.found][:3]:
            with st.container(border=True):
                st.markdown(f"**{match.role.title} · {match.score:.0f}%**")
                st.caption(f"{len(match.found)} of {len(match.role.required)} required skills detected")
    st.caption("Scores use TF-IDF and cosine similarity over documented skills. Use them for career guidance and confirm gaps against your own experience.")
with plan:
    detected, gaps = st.columns(2, gap="large")
    detected.markdown("#### Detected for this role")
    detected.write(", ".join(selected.found) or "No required skills detected.")
    gaps.markdown("#### Skills to review")
    gaps.write(", ".join(selected.missing) or "All listed skills were detected.")
    if selected.missing:
        st.markdown("#### Learning plan")
        for week, (name, task) in enumerate(roadmap(selected, skills), 1):
            st.markdown(f"**Week {week} · {name}**  \n{task}")
with extracted:
    if evidence:
        for category in sorted({skills[name].category for name in evidence}):
            st.markdown(f"#### {category}")
            for name, groups in evidence.items():
                if skills[name].category == category:
                    st.write(f"**{name}** · {', '.join(groups)}")
    else:
        st.caption("No skills were detected.")
with history:
    if experience := details.get("Experience"):
        st.caption("Work and internship details as written in the resume.")
        with st.container(border=True):
            st.text("\n".join(experience))
    else:
        st.info("No experience section detected. Use a heading such as Work Experience or Internships.")
with background:
    for section in ("Education", "Projects"):
        st.markdown(f"#### {section}")
        if entries := details.get(section):
            with st.container(border=True):
                st.text("\n".join(entries))
        else:
            st.caption(f"No {section.lower()} section detected.")

st.download_button("Download analysis", analysis_report(selected, matches, skills, details),
                   file_name="resume-analysis.md", mime="text/markdown", on_click="ignore")
