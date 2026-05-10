import streamlit as st
import pdfplumber
import pandas as pd
import language_tool_python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Title
st.title("AI Resume Analyzer 🚀")

# Upload Resume
uploaded_file = st.file_uploader(
    "Upload Your Resume",
    type=["pdf"]
)

# Extract Text Function
def extract_text(pdf_file):

    text = ""

    with pdfplumber.open(pdf_file) as pdf:

        for page in pdf.pages:

            extracted = page.extract_text()

            if extracted:
                text += extracted

    return text

# When Resume Uploaded
if uploaded_file:

    st.success("Resume Uploaded Successfully ✅")

    # Extract Resume Text
    resume_text = extract_text(uploaded_file)

    # Show Resume Content
    st.subheader("Resume Content")

    st.write(resume_text)

    # Read Skills CSV
    skills_df = pd.read_csv(
        "skills.csv",
        header=None
    )

    skills = skills_df[0].tolist()

    # Detect Skills
    found_skills = []

    for skill in skills:

        if skill.lower() in resume_text.lower():

            found_skills.append(skill)

    # Show Skills
    st.subheader("Detected Skills 🎯")

    if found_skills:

        for skill in found_skills:

            st.success(skill)

    else:

        st.warning("No Skills Detected")

    # ATS Score
    total_skills = len(skills)

    found_count = len(found_skills)

    ats_score = (found_count / total_skills) * 100

    st.subheader("ATS Score 📈")

    st.progress(int(ats_score))

    st.success(f"ATS Score: {ats_score:.0f}%")

    # Missing Skills
    missing_skills = []

    for skill in skills:

        if skill not in found_skills:

            missing_skills.append(skill)

    # Show Missing Skills
    st.subheader("Missing Skills ❌")

    if missing_skills:

        for skill in missing_skills:

            st.error(skill)

    else:

        st.success("Excellent Resume!")
            # Job Role Matching
    st.subheader("Job Role Match 💼")

    roles = {

        "Data Analyst":
        "Python SQL Excel Power BI Data Analysis Pandas",

        "Web Developer":
        "HTML CSS JavaScript React",

        "Machine Learning Engineer":
        "Python Machine Learning TensorFlow NumPy Pandas",

        "Java Developer":
        "Java SQL Spring Boot"
    }

    # Compare Resume with Roles
    for role, role_skills in roles.items():

        documents = [
            resume_text,
            role_skills
        ]

        vectorizer = TfidfVectorizer()

        tfidf = vectorizer.fit_transform(documents)

        similarity = cosine_similarity(
            tfidf[0:1],
            tfidf[1:2]
        )

        match_percentage = similarity[0][0] * 100

        st.write(
            f"{role} Match: {match_percentage:.0f}%"
        )
            # Grammar Checker
    st.subheader("Grammar Analysis ✍️")

    tool = language_tool_python.LanguageTool(
        'en-US'
    )

    matches = tool.check(resume_text)
    st.write(matches)

    issue_count = len(matches)

    st.write(
        f"Grammar Issues Found: {issue_count}"
    )

    # Show Some Corrections
    if issue_count > 0:

        st.subheader("Sample Corrections")

        for match in matches[:5]:

            st.warning(match.message)