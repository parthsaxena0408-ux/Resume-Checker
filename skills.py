import re
from collections import Counter

skills_db = {
    "python": ["python"],
    "java": ["java"],
    "c++": ["c++"],
    "javascript": ["javascript", "js"],
    "react": ["react", "reactjs"],
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning"],
    "nlp": ["nlp"],
    "sql": ["sql"],
    "mysql": ["mysql"],
    "mongodb": ["mongodb"],
    "aws": ["aws"],
    "docker": ["docker"],
    "tensorflow": ["tensorflow"],
    "pytorch": ["pytorch"]
}

def extract_skills(text):
    text = text.lower()
    found = []

    for skill, variations in skills_db.items():
        for v in variations:
            pattern = r"\b" + re.escape(v) + r"\b"
            matches = re.findall(pattern, text)
            if matches:
                found.extend([skill]*len(matches))

    return dict(Counter(found))


def skill_gap(resume_skills, jd_skills):
    resume_set = set(resume_skills)
    jd_set = set(jd_skills)

    matched = list(resume_set & jd_set)
    missing = list(jd_set - resume_set)

    score = (len(matched)/len(jd_set))*100 if jd_set else 0

    return {
        "matched": matched,
        "missing": missing,
        "match_score": round(score,2)
    }