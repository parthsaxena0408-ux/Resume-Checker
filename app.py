import streamlit as st
import pickle
import os
import matplotlib.pyplot as plt

from parser import extract_text_from_pdf
from preprocess import preprocess
from skills import extract_skills, skill_gap
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Resume Analyzer", layout="wide")

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    model_path = os.path.join(BASE_DIR, "models", "model.pkl")
    vectorizer_path = os.path.join(BASE_DIR, "models", "vectorizer.pkl")

    model = pickle.load(open(model_path, "rb"))
    vectorizer = pickle.load(open(vectorizer_path, "rb"))

    return model, vectorizer

model, vectorizer = load_model()

# ---------------- HEADER ----------------
st.title("📄 Resume Analyzer")
st.write("AI-powered Resume Screening & Ranking System")

# ---------------- INPUT ----------------
uploaded_files = st.file_uploader(
    "Upload Resumes (PDF)",
    type=["pdf"],
    accept_multiple_files=True
)

jd = st.text_area("Paste Job Description")

# ---------------- PROCESS ----------------
if uploaded_files and jd:

    with st.spinner("Analyzing resumes..."):

        results = []
        clean_jd = preprocess(jd)

        for file in uploaded_files:

            with open("temp.pdf", "wb") as f:
                f.write(file.read())

            resume_text = extract_text_from_pdf("temp.pdf")

            if resume_text.strip() == "":
                continue

            clean_resume = preprocess(resume_text)

            # CATEGORY
            X = vectorizer.transform([clean_resume])
            category = model.predict(X)[0]

            # SIMILARITY
            vectors = vectorizer.transform([clean_resume, clean_jd])
            score = cosine_similarity(vectors[0:1], vectors[1:2])[0][0] * 100

            # SKILLS
            resume_skills = extract_skills(resume_text)
            jd_skills = extract_skills(jd)

            gap = skill_gap(resume_skills.keys(), jd_skills.keys())

            results.append({
                "name": file.name,
                "score": round(score, 2),
                "category": category,
                "skill_match": gap["match_score"],
                "matched": gap["matched"],
                "missing": gap["missing"],
                "text": resume_text
            })

        results = sorted(results, key=lambda x: x["score"], reverse=True)

        # ---------------- RANKING ----------------
        st.subheader("🏆 Resume Ranking")

        for i, r in enumerate(results):
            st.markdown(f"""
            **{i+1}. {r['name']}**
            - Score: {r['score']}%
            - Category: {r['category']}
            - Skill Match: {r['skill_match']}%
            """)

        # ---------------- CHARTS ----------------
        names = [r["name"] for r in results]
        scores = [r["score"] for r in results]
        skill_scores = [r["skill_match"] for r in results]

        fig, ax = plt.subplots()
        ax.barh(names, scores)
        ax.set_title("Similarity Score")
        st.pyplot(fig)

        fig2, ax2 = plt.subplots()
        ax2.barh(names, skill_scores)
        ax2.set_title("Skill Match %")
        st.pyplot(fig2)

        # ---------------- DETAILS ----------------
        st.subheader("📊 Detailed Analysis")

        for r in results:
            with st.expander(f"🔍 {r['name']} Details"):

                # 🔥 SCORE BREAKDOWN
                st.markdown(f"""
                ### 📊 Score Breakdown
                - Overall Score: {r['score']}%
                - Skill Match: {r['skill_match']}%
                - Text Similarity: {r['score']}%
                """)

                st.progress(int(r['score']))

                st.write(f"**Category:** {r['category']}")

                # SKILLS
                st.write("✅ Matched Skills:")
                st.write(r["matched"])

                st.write("❌ Missing Skills:")
                st.write(r["missing"])

                # 🔥 SMART SUGGESTIONS
                st.subheader("💡 Suggestions")

                suggestions_map = {
                    "python": "Build projects using Python (data analysis, ML)",
                    "sql": "Practice SQL queries and database projects",
                    "aws": "Deploy a project using AWS EC2 or S3",
                    "docker": "Create a containerized app using Docker",
                    "machine learning": "Work on ML models using sklearn",
                    "pandas": "Perform data analysis using Pandas",
                    "numpy": "Use NumPy for numerical computing"
                }

                for skill in r["missing"]:
                    suggestion = suggestions_map.get(
                        skill, f"Add experience related to {skill}"
                    )
                    st.write(f"- {suggestion}")

                # 🔥 RESUME PREVIEW
                with st.expander("📄 View Resume Text"):
                    st.write(r["text"][:1500])

                # 🔥 DOWNLOAD REPORT
                report = f"""
Resume Report

Name: {r['name']}
Score: {r['score']}%
Category: {r['category']}
Skill Match: {r['skill_match']}%

Matched Skills:
{", ".join(r["matched"])}

Missing Skills:
{", ".join(r["missing"])}
"""

                st.download_button(
                    label="📥 Download Report",
                    data=report,
                    file_name=f"{r['name']}_report.txt",
                    mime="text/plain"
                )